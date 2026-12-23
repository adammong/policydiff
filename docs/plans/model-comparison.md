# Plan: compare the models behind two policies

Status: planned. Starts after [#148](https://github.com/adammong/policydiff/pull/148) merges.

PolicyDiff shows how two policies behave. This adds what they are: size, inputs, training and structure. It has two parts:

1. **Stats**: a short side-by-side summary on every comparison that has model info.
2. **Structure**: a Model tab that lines up the parts of the two networks and marks what is the same, changed, or only in one.

## What it should look like

Real values for the bundled Go2 example, read from the two public files without running them:

| | HIMLoco | RobotLab | |
|---|---|---|---|
| Parameters | 243,231 | 189,324 | +28% in HIMLoco |
| Precision | float32 | float32 | same |
| Input | 270 values | 45 values | changed |
| Estimator | 270 → 128 → 64 → 19 | none | only in HIMLoco |
| Main network | 64 → 512 → 256 → 128 → 12 | 45 → 512 → 256 → 128 → 12 | first layer changed |
| Activation | ELU | ELU | same |
| Output | 12 values | 12 values | same |
| Training steps | Not provided | Not provided | |

HIMLoco's code also shows how its parts join: the estimator's 19 outputs and the first 45 inputs feed the main network.

On the page, one line sits under the score: "243K vs 189K parameters · 270 vs 45 inputs · **Compare models**". The link opens the Model tab, next to the replay and Signals tabs. Clicking a part shows its layers. Recordings without model info look exactly as they do now.

## What we found in the code

- `artifacts.weights()` reads PyTorch, safetensors, ONNX, Orbax, msgpack and npz, but it loads every value and turns PyTorch weights into float64. That loses the real precision and would need far too much memory for a 3.6-billion-parameter model. We need a reader that only looks at names, shapes and types.
- safetensors files start with a small index. For `lerobot/smolvla_base` it is 73 KB of a 907 MB file, so we never have to read the weights.
- TorchScript files contain readable source for each layer. Reading that text gives sizes, activations and connections without running anything, so the summary needs neither PyTorch nor `--allow-torchscript`.
- `onnx_interface()` already returns ONNX inputs, outputs and metadata. The graph's nodes give the structure.
- `_unwrap_state_dict()` drops everything except weights, including any saved training step.
- In a recording, `model` already means the robot's 3D shape, so the new field needs another name.
- `check` ignores unknown fields on a run, so older versions can still open files with the new field. `docs/format.schema.json` rejects unknown fields and must be updated.
- Import steps such as mapping and resampling rebuild runs from a list of known fields. The new field must be added there or it will silently disappear.

## Design

### Recording format

An optional `policy` object on each run. It holds the summary only, never weights:

```json
"policy": {
  "file": "himloco.pt",
  "format": "torchscript",
  "facts": {
    "parameters": {"value": 243231, "from": "file"},
    "precision": {"value": {"float32": 243231}, "from": "file"},
    "training_steps": {"value": 1500, "unit": "iterations", "from": "you"}
  },
  "parts": [
    {"id": "estimator", "inputs": ["input"], "layers": [
      {"op": "Linear", "in": 270, "out": 128, "parameters": 34688}, {"op": "ELU"}]}
  ]
}
```

(`training_steps` above only shows the shape of the field. It isn't a real value.)

- `from` is `file`, `config` or `you`, and the page shows it.
- Missing facts are left out, and the page says "Not provided". Nothing is guessed.
- Repeated layers are stored once with a count, so large models stay small.
- Only the file name is stored, never its folder path.

### Commands

```bash
policydiff policies a.pt b.onnx                              # print the comparison
policydiff policies a.pt b.onnx --add-to pair.json.gz -o out.json.gz
policydiff import a.mcap b.csv --policies a.pt b.onnx -o pair.json.gz
```

`--info a.yaml b.yaml` adds what files can't tell us, such as training time, hardware or dataset. `--json` prints the raw result.

### Reading models

A new `policydiff/policy_info.py` with one small reader per format. No reader runs model code or unpickles arbitrary objects.

| Format | Size and types | Structure |
|---|---|---|
| ONNX | yes | layers, activations and connections |
| TorchScript | yes | layers and activations; connections for common patterns |
| PyTorch checkpoint, safetensors | yes | layer names and sizes only |
| Orbax, msgpack, npz | yes | layer names and sizes only |

When the connections aren't known, the page says so and lists the parts without arrows.

### Matching two models

1. Group layers into parts, using the file's own names.
2. Pair parts by name, then by role (takes the input, gives the output), then by similar layer sizes.
3. Within a pair, line up layers in order by type and size.
4. Mark each one same, changed, only in A or only in B. Leave weak matches unpaired.

"Same" means the same shape, not the same weights. If every layer matches, the page can link to the existing weight comparison.

## Steps

Each step works on its own.

1. **Read and print.** The readers, `policydiff policies A B` and tests.
   Done when it prints the Go2 table above and handles a multi-GB safetensors file from its index alone.
2. **Save it.** The `policy` field, schema, `--add-to`, `--policies` and `--info`.
   Done when the field survives every import path, and old recordings give identical output.
3. **Stats on the page.** The summary line, the Model tab with the stats table, and exported reports.
   Done when Go2 works at desktop and phone width, by keyboard, and with info for only one policy.
4. **Structure on the page.** Part-by-part view, click to see layers, differences marked by text as well as colour.
   Done when Go2 (extra estimator) and G1 (one network against an encoder and decoder) both read clearly.
5. **Large vision-language models.** Group layers into vision, language and action parts, starting with SmolVLA, π0.5 and GR00T.
   This could be its own PR. Models we don't recognise fall back to the plain layer list.

## Tests

- Tiny models built in the tests for every format, with known counts. No downloads.
- Shared, quantized and mixed-precision weights, and ONNX constants, which are easy to miscount.
- Damaged, hostile and very large file headers give a clear error.
- A TorchScript file and a pickle that would do something if run, to prove they aren't.
- Matching: identical, one extra part, renamed layers, different sizes, nothing in common.
- The page: no info, one side only, long names, hundreds of layers, phone width, exported report.

## Risks

- **Reading too much into it.** A design difference next to a behaviour difference looks like a cause. The page won't say or imply that.
- **Training steps that don't compare.** Iterations, environment steps and gradient steps are different things. Always show the unit, and only show a difference when the units match.
- **An export isn't the whole training model.** It often leaves out the critic, so parameter counts are for the file given.
- **Private details.** Structure and training facts end up in shared reports. Export needs a clear way to leave them out.

## Not in this PR

Measuring speed or memory use, comparing training curves, reading models inside the browser, or explaining why behaviour differs.

## Decisions needed

1. **Where the page work goes.** Recommended: the new page from #148 only, not the current React viewer. It avoids building this twice, but `policydiff compare` won't show it until the new page replaces the old one.
2. **What the first PR covers.** Recommended: steps 1 to 4, with step 5 separate.
3. **Exported reports.** Recommended: include model info, with a checkbox to leave it out.

## Before starting

- [ ] #148 merged, and this branch rebased onto `main`
- [ ] The three decisions above
- [ ] Check which example policies we can summarise. Go2 is confirmed, and the summary doesn't include weights
