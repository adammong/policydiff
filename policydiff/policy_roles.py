"""Sort a model's parameters by job: vision, language, world prediction, action, or unlabelled.

A job is given only on evidence in the file:

- A module whose name says it, on whole words: vision_tower, language_model, action_head, world_model.
- A first convolution over 3 colour channels, so the network it starts looks at images.
- A predictor that is laid out as a JEPA's is predicts the world.

The most specific module that says something wins. A name that holds two jobs (vision_language),
or joins things (attention, connector, cond), says nothing. A layer named for what it takes in
(proj, embed, in, out) doesn't change the job of the network around it, and a vision or language
layer of that kind beside action layers says nothing. A file whose only vision or language layers
are of that kind has no such network. A network with an image VAE, patches of pictures, text of its
own or a world model inside does more than make actions, so an action name doesn't cover it. Neither
does one that also makes pictures. An action module in each block of a network is what steers it.
Everything else stays unlabelled.
"""

from __future__ import annotations

import re
from typing import Any

ROLES = ("vision", "language", "world", "action", "unlabelled")
NAMES = {"vision": "Vision", "language": "Language", "world": "World prediction", "action": "Action",
         "unlabelled": "Not labelled in the file"}
_MOST_PARTS = 64  # a real name has a dozen at most
_LONGEST = 200  # characters in one part of a name; a longer one says nothing

_VISION = re.compile(r"vision|visual|vit|siglip\d?|dino(v\d)?")
_IMAGE = {"image", "images", "img", "rgb"}  # only beside a word for a network that reads them: not to_rgb or img_mlp
# In such a model "text" is what it finds in a picture, and "action" what it sees someone do.
_RECOGNIZES = {"det", "detector", "detection", "recognizer", "recognition", "classifier", "classifiers"}
_READER = {"encoder", "encoders", "tower", "backbone", "tokenizer", "tokenizers", "adaptor", "adapter", "feat", "features"}
_LANGUAGE = {"language", "lang", "llm", "lm", "text"}
_ACTION = {"action", "actions", "actor", "actors"}
_EXPERT_OF = {"action", "act", "gemma", "lm", "flow", "robot", "motor", "policy"}  # MoE models have experts too
_JOINS = {"attn", "attention", "cross", "fusion", "fuser", "connector", "merger", "cond", "condition", "conditioning",
          "conditioned", "conditional", "free"}  # action_free: made without actions
_AHEAD = {"future", "next", "pred", "predicted"}  # pictures that are predicted, not seen
_WORD_TABLE = {"wte", "embed_tokens", "word_embeddings", "tok_embeddings"}  # Phi-3-V keeps a copy inside its image part
_BLOCKS = {"blocks", "block", "layers", "layer"}
_SOUND = {"audio", "speech", "mic", "mics", "microphone", "sound", "acoustic"}
_NOT_A_JOB = _SOUND | {"critic", "tactile", "pointcloud", "cloud", "lidar", "radar"}  # ends an outer job
_WHO = {"policy", "student", "teacher", "agent", "controller"}  # a whole that sees: visual_policy
# Words that may sit beside "dynamics" in a world model. Others, as in motor_dynamics, model something else.
_DYNAMICS = {"dynamics", "model", "models", "net", "network", "latent", "forward", "world", "transition", "predictor", "mlp", "head"}
_NOT_VISION = {"state", "proprio", "proprioception"}  # robot state, inside an image network
_INPUT = {"proj", "projector", "projection", "embed", "embedding", "embeddings", "embedder", "in", "out", "input",
          "output", "norm", "ln", "ff", "ffn", "adapter", "adaptor"}
_ATTENTION = {"attn", "attention", "attentions", "qkv", "mha"}
# A network that a first convolution can start.
_NETWORK = {"backbone", "encoder", "encoders", "tower", "trunk", "cnn", "featurizer", "extractor", "resnet", "vision",
            "visual", "rgb"}
_STEM = {"patch", "stem", "embeddings", "embed", "embedding", "embedder", "proj", "projection", "conv", "conv1",
         "convolution", "nets"}
# What a plain image model keeps beside its input layer. Anything else, and only names can label it.
_PLAIN = re.compile(
    r"embeddings|patch_embed(ding|dings)?|stem|conv_stem|conv1|bn1|encoder|layer[1-4]?|layers|blocks|stages|norms?|"
    r"layernorm|post_layernorm|ln_(pre|post)|norm_pre|fc_norm|pos_embed|position_embedding|cls_token|mask_token|"
    r"pooler|classifier|head|fc|neck|downsample_layers"
)
_NO_IMAGES = _SOUND | {"decoder", "decode", "deconv", "up", "upsample", "generator", "depth", "tactile", "touch", "point",
                       "points", "pointcloud", "pcd", "cloud", "xyz", "spectrogram", "mel", "force",
                       "normal", "normals", "mask", "heatmap", "lidar", "radar"}


def _words(part: str) -> set[str]:
    """The words in one part of a name: rgb_encoder and rgbEncoder are both rgb and encoder."""
    if len(part) > _LONGEST:
        return set()
    part = re.sub(r"(?<=[a-z])(?=[A-Z][a-z])", "_", part)
    return {w for w in re.split(r"[_\-\s\[\]]+", part.lower()) if w}


def _says(words: set[str], around: set[str]) -> tuple[str | None, str]:
    """(job, kind) for one part of a name. kind: "" a network, "input" a layer in or out of it, "weak"."""
    if words & _NOT_A_JOB:
        return None, "end"
    if words & _JOINS:
        return None, ""
    jobs = set()
    if (any(_VISION.fullmatch(w) for w in words) or (words & _IMAGE and (words | around) & _READER)) and not words & (_WHO | _AHEAD):
        jobs.add("vision")
    if words & _LANGUAGE - {"lm"} and not words & ({"time", "timestep"} | _RECOGNIZES) \
            or "lm" in words and words <= {"lm", "head", "model"}:
        jobs.add("language")
    if ("dynamics" in words and all(w in _DYNAMICS or w.isdigit() for w in words)) \
            or ("world" in words and (words & {"model", "models"} or words == {"world"})) \
            or words & {"worldmodel", "rssm"} or words == {"wm"}:
        jobs.add("world")
    if words & _ACTION and not (words | around) & _RECOGNIZES or words in ({"policy", "net"}, {"policy", "head"}):
        jobs.add("action")
    if "expert" in words and words & _EXPERT_OF:
        jobs = (jobs - {"language"}) | {"action"}
    if "wm" in words:  # dino_wm is a world model, whatever it is built on
        jobs.discard("vision")
    if "to" in words:  # text_to_video
        jobs -= {"vision", "language"}
    if len(jobs) != 1:
        return None, ""
    job = jobs.pop()
    if words == {"lm", "head"}:  # VQ-BeT's predicts action codes, so it needs other language
        return job, "weak"
    taken = {w.rstrip("0123456789") for w in words} & _INPUT or job == "action" and words & {"encoder", "token", "tokens", "tokenizer"}
    return job, "input" if taken else ""


def _split(name: str) -> list[str]:
    """The modules a tensor sits in, then its own name. ONNX puts the file's name in front, which isn't evidence."""
    name = name.split(":", 1)[-1] if ".onnx:" in name else name
    parts = [p for p in re.split(r"[./]|::", name, maxsplit=_MOST_PARTS) if p and p != "module"]
    return parts or [""]


def _order(path: tuple[str, ...]) -> list[tuple[int, str]]:
    return [(int(p), "") if p.isdigit() and len(p) < 10 else (-1, p) for p in path]


def _image_networks(tensors: list[Any], paths: list[tuple[str, ...]], words: dict, children: dict) -> set[tuple[str, ...]]:
    """Where a network starts that looks at images, going by its first convolution over 3 colour channels."""
    convs: list[tuple[tuple[str, ...], bool]] = []  # (module, takes 3 colour channels)
    for t, path in zip(tensors, paths):
        shape, leaf = t.shape, t.name.rsplit(".", 1)[-1]
        if len(shape) not in (4, 5) or not (leaf.startswith("weight") or leaf == "kernel"):
            continue
        if leaf == "kernel":  # Flax: height, width, in, out
            colour = len(shape) == 4 and shape[2] == 3 and shape[0] == shape[1] >= 3
        else:  # PyTorch: out, in, then the kernel. A cubic 3D one may be over voxels, or stored the other way.
            colour = shape[1] == 3 and shape[-1] == shape[-2] >= 3 and (len(shape) == 4 or shape[2] != shape[3])
        convs.append((path, colour and not any(words[p] & _NO_IMAGES for p in path)))
    if not any(colour for _, colour in convs) or len(convs) > 20_000:  # no real model has that many
        return set()
    common: tuple[str, ...] = ()  # wrappers around the whole file, such as model
    while len(children.get(common, ())) == 1 and children.get(common + tuple(children[common])):
        common += tuple(children[common])
    candidates: list[tuple[tuple[str, ...], tuple[str, ...]]] = []  # (network, its conv over colour)
    for path, colour in convs:
        if not colour:
            continue
        root = next((path[: i + 1] for i in range(len(path) - 1, -1, -1) if words[path[i]] & _NETWORK), None)
        if root is None:
            end = len(path)
            while end > len(common) and (path[end - 1].isdigit() or words[path[end - 1]] & _STEM):
                end -= 1
            root = path[:end]
            if end == len(path) or not all(
                _PLAIN.fullmatch(c) or _says(words[c], set())[0] for c in children.get(root, ())
            ):
                continue
        candidates.append((root, path))
    roots = {root for root, _ in candidates}
    depths = sorted({len(root) for root in roots})
    first: dict[tuple[str, ...], tuple] = {}  # {network: (order, path) of its earliest convolution}
    for path, _ in convs:
        key = _order(path)
        for depth in depths:
            root = path[:depth]
            if root in roots and (root not in first or key < first[root][0]):
                first[root] = (key, path)
    return {root for root, path in candidates if first[root][1] == path or any("patch" in words[p] for p in path)}


def _does_more(tensors: list[Any], paths: list[tuple[str, ...]], words: dict) -> set[tuple[str, ...]]:
    """Networks with something inside that a network for actions alone doesn't have."""
    pictures = {p[:i] for t, p in zip(tensors, paths) if len(t.shape) >= 4 for i in range(1, len(p) + 1)}
    found: set[tuple[str, ...]] = set()
    seen: set[tuple[str, ...]] = set()
    for path in set(paths):
        for i in range(len(path), 0, -1):
            child = path[:i]
            if child in seen:
                break
            seen.add(child)
            mine = words[child[-1]]
            if (
                mine & {"vae", "autoencoder"} and child in pictures  # not a VAE over actions
                or "patch" in mine and mine & {"embed", "embedding", "embedder", "emb", "proj"} and child in pictures
                or mine & {"text", "language"} and mine & {"encoder", "embed", "embedding", "embeddings", "embedder"}
                or "video" in mine and mine & {"model", "dit", "encoder", "decoder", "tokenizer"}
                or mine & (_IMAGE | {"vision", "visual"}) and mine & ({"dit", "decoder", "generator"} | _AHEAD)
                or _says(mine, set())[0] == "world"
            ):
                found.add(child[:-1])
    return found


def _class_heads(tensors: list[Any], paths: list[tuple[str, ...]], words: dict) -> set[tuple[str, ...]]:
    """An action_head or fc_action that is one layer with 100 or more outputs: more likely a list of classes, as in
    action recognition, than what drives a robot."""
    weights: dict[tuple[str, ...], list[int]] = {}
    for t, path in zip(tensors, paths):
        for i, part in enumerate(path):
            if words[part] & {"head", "fc"} and words[part] & _ACTION and len(t.shape) >= 2:
                weights.setdefault(path[: i + 1], []).append(t.shape[0] if len(t.shape) == 2 else 0)
    return {module for module, outputs in weights.items() if len(outputs) == 1 and outputs[0] >= 100}


def _jobs(tensors: list[Any]) -> list[str | None]:
    """Each tensor's job, or None where the file doesn't say."""
    split = [_split(t.name) for t in tensors]
    paths = [tuple(p[:-1]) for p in split]
    modules = set(paths)
    words = {part: _words(part) for part in set().union(*modules)}
    siblings: dict[tuple[str, ...], set[str]] = {}  # {module: the modules directly inside it}
    for path in modules:
        for i in range(len(path) - 1, -1, -1):
            kids = siblings.setdefault(path[:i], set())
            if path[i] in kids:  # then everything above is listed already
                break
            kids.add(path[i])
    images = _image_networks(tensors, paths, words, siblings)
    seeing = {root[:i] for root in images for i in range(1, len(root) + 1)}  # modules with an image network in them
    attends = {part for part, found in words.items() if found & _ATTENTION}
    attending: set[tuple[str, ...]] = set()  # modules with attention inside
    for p in modules:
        deepest = next((i for i in range(len(p) - 1, -1, -1) if p[i] in attends), -1)
        attending.update(p[:i] for i in range(deepest + 1))
    more = _does_more(tensors, paths, words)
    classes = _class_heads(tensors, paths, words) if images else set()
    said: dict[tuple[str, str], tuple[str | None, str]] = {}
    for path in modules:
        for i, part in enumerate(path):
            around = path[i - 1] if i else ""
            if (part, around) not in said:
                said[part, around] = _says(words[part], words.get(around, set()))

    def steers(path: tuple[str, ...], i: int) -> bool:
        """An action module in each block of a network, as in Matrix-Game: actions go in there, not out."""
        return i > 1 and path[i - 1].isdigit() and bool(words[path[i - 2]] & _BLOCKS) \
            and said[path[i], path[i - 1]] == ("action", "")

    # Something that makes actions: a network for them, or a layer that gives them out.
    makers = {(p, a) for (p, a), (job, kind) in said.items() if job == "action" and (kind == "" or words[p] & {"out", "output"})}
    acts = bool(makers) and any(
        (part, path[i - 1] if i else "") in makers and not steers(path, i) for path in modules for i, part in enumerate(path)
    )
    speaks = any(job == "language" and kind != "weak" for job, kind in said.values())

    # Modules that hold action layers, so a projection beside them is theirs: X-VLA's aux_visual_proj.
    acting = {path[:i] for path in modules for i, part in enumerate(path) if said[part, path[i - 1] if i else ""][0] == "action"}

    def jepa(module: tuple[str, ...]) -> bool:
        """Whether a predictor is one that predicts the world, as a JEPA's does. Speech and control
        models have modules of that name too."""
        if {"predictor_blocks", "predictor_embed"} <= siblings.get(module, set()):  # as V-JEPA's code names it
            return True
        kids = siblings[module[:-1]]
        sees = any(words[k] & {"encoder", "encoders"} and (*module[:-1], k) in seeing for k in kids)
        return module in attending and (sees or {"action_encoder", "proprio_encoder"} <= kids)  # or DINO-WM's

    # {module: (job, whether only layers into or out of a network say so)}
    memo: dict[tuple[str, ...], tuple[str | None, bool]] = {(): ("vision" if () in images else None, False)}

    def job_of(path: tuple[str, ...]) -> tuple[str | None, bool]:
        start = len(path)
        while path[:start] not in memo:
            start -= 1
        job, thin = memo[path[:start]]
        for i in range(start, len(path)):
            part = path[i]
            mine = words[part]
            new, kind = said[part, path[i - 1] if i else ""]
            # A JEPA calls its world predictor just that. Detectors and speech models add a word: box_predictor.
            if "predictor" in mine and mine <= {"predictor", "vit"}:
                new, kind = ("world", "") if jepa(path[: i + 1]) else (None, "")
            elif part == "_pi":  # TD-MPC's policy
                new = "action"
            if kind == "end" or job == "vision" and mine & _NOT_VISION or part in ("value", "critic"):
                job = None if part != "value" else job  # value is also a layer inside attention
            beside = kind == "input" and new in ("vision", "language") and path[:i] in acting
            if beside or new == "action" and (kind == "input" and not acts or job is None and steers(path, i)) or kind == "weak" and not speaks:
                new = None
            if new and (job is None or kind == ""):
                job, thin = new, kind != ""
            if job == "action" and (path[: i + 1] in more or path[: i + 1] in classes):
                job = None
            if path[: i + 1] in images:
                job, thin = "vision", False
            if job == "vision" and part in _WORD_TABLE:
                job = None
            memo[path[: i + 1]] = job, thin
        return job, thin

    found = [job_of(path) for path in paths]
    # A job takes a network. Layers that only take something in, such as a text_embedding, aren't one.
    real = {job for job, thin in found if not thin}
    return [None if job in ("vision", "language") and job not in real else job for job, _ in found]


def _count(tensors: list[Any], labels: dict[str, str]) -> list[dict[str, Any]]:
    """Add up the parameters of each job. Shared weights count once, as in the parameters fact."""
    jobs = _jobs(tensors)
    given = _given(tensors, labels) if labels else [None] * len(tensors)
    groups: dict[Any, list] = {}  # {one stored tensor: [size, jobs from the file, jobs from a person]}
    for t, job, you in zip(tensors, jobs, given):
        group = groups.setdefault(t.shared if t.shared is not None else (t.name,), [t.size, set(), set()])
        if job:
            group[1].add(job)
        if you:
            group[2].add(you)
    totals: dict[tuple[str, str], int] = {}
    for size, found, typed in groups.values():
        if len(typed) > 1:
            raise ValueError("two labels name the same shared weights: " + " and ".join(sorted(typed)))
        key = (min(typed), "you") if typed else (found.pop() if len(found) == 1 else "unlabelled", "file")
        totals[key] = totals.get(key, 0) + size
    return [
        {"role": role, "parameters": totals[role, source], "from": source}
        for role in ROLES for source in ("file", "you") if totals.get((role, source))
    ]


def _given(tensors: list[Any], labels: dict[str, str]) -> list[str | None]:
    """The job a person gave each tensor, by the part or module name. The longest name wins."""
    split = [_split(t.name) for t in tensors]
    # Part names are shown without the wrappers that every name starts with.
    common = 0
    while split and all(len(p) > common + 1 and p[common] == split[0][common] for p in split):
        common += 1
    wanted = {name: tuple(_split(name)) for name in labels}
    longest = max((len(w) for w in wanted.values()), default=0)
    lookup = {w: name for name, w in wanted.items()}
    used: set[str] = set()
    out = []
    for t, parts in zip(tensors, split):
        best: tuple[int, str] | None = None
        for start in {0, common}:
            for end in range(start + 1, min(len(parts), start + longest) + 1):
                name = lookup.get(tuple(parts[start:end]))
                if name is not None:
                    used.add(name)
                    best = max(best or (0, name), (end - start, name))
        if ".onnx:" in t.name:  # with several ONNX files, each file is a part
            stem = t.name.split(".onnx:", 1)[0]
            if stem in labels:
                used.add(stem)
                best = best or (0, stem)
        for name, part in (("network", True), ("other", len(parts) == common + 1)):
            if best is None and part and name in labels:
                used.add(name)
                best = (0, name)
        out.append(labels[best[1]] if best else None)
    unknown = sorted(set(labels) - used)
    if unknown:
        raise ValueError(f"the model has no part or module named {unknown[0][:200]!r}")
    return out


class _Described(dict):
    """A model's description that also remembers its tensors, so a person's labels can be counted."""

    tensors: list[Any] = []


def add(policy: dict[str, Any], tensors: list[Any]) -> dict[str, Any]:
    """Add ``roles`` to a description, where the parameters are counted and the file isn't an adapter."""
    if "parameters" not in policy["facts"] or "adapter" in policy["facts"]:
        return policy
    out = _Described(policy)
    out.tensors = tensors
    roles = _count(tensors, {})
    # Nothing to say when no name helps, or when all that is known is that a control policy acts.
    if {r["role"] for r in roles} - {"unlabelled"} - {"action"}:
        out["roles"] = roles
    return out


def apply_labels(policy: dict[str, Any], info: dict[str, Any], file: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Take ``labels`` out of an info file, and return the model relabelled and the rest of the file."""
    if "labels" not in info:
        return policy, info
    rest = {k: v for k, v in info.items() if k != "labels"}
    labels = info["labels"]
    if not isinstance(labels, dict):
        raise ValueError(f"{file}: give labels as name: job, such as  model.transformer: action")
    if not labels:
        return policy, rest
    if not isinstance(policy, _Described):
        raise ValueError(f"{file}: this model can't be labelled, because it is an adapter or its parameters aren't counted")
    typed = {}
    for name, job in labels.items():
        job = str(job).strip().lower()
        job = "world" if job == "world prediction" else job
        if job not in ROLES:
            raise ValueError(f"{file}: {str(job)[:100]!r} isn't a job; use one of {', '.join(ROLES)}")
        typed[str(name)] = job
    try:
        roles = _count(policy.tensors, typed)
    except ValueError as exc:
        raise ValueError(f"{file}: {exc}") from exc
    out = _Described({**policy, "roles": roles})
    out.tensors = policy.tensors
    return out, rest


def roles_problem(policy: dict[str, Any]) -> str | None:
    """What is wrong with a description's ``roles``, or None."""
    if "roles" not in policy:
        return None
    roles, total = policy["roles"], policy["facts"].get("parameters", {}).get("value")
    good = isinstance(roles, list) and "adapter" not in policy["facts"] and all(
        isinstance(r, dict) and r.get("role") in ROLES and r.get("from") in ("file", "you")
        and isinstance(r.get("parameters"), int) and not isinstance(r["parameters"], bool) and r["parameters"] > 0
        for r in roles
    )
    if not good or len({(r["role"], r["from"]) for r in roles}) != len(roles) or sum(r["parameters"] for r in roles) != total:
        return "its roles are not valid"
    return None
