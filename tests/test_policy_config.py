import contextlib
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from policydiff import policy_config
from policydiff.policy_info import policy_problem, with_info

SMOL = {
    "type": "smolvla",
    "n_obs_steps": 1,
    "chunk_size": 50,
    "n_action_steps": 10,
    "max_action_dim": 32,
    "input_features": {
        "observation.state": {"type": "STATE", "shape": [8]},
        "observation.images.camera2": {"type": "VISUAL", "shape": [3, 256, 256]},
        "observation.images.camera1": {"type": "VISUAL", "shape": [3, 256, 256]},
        "observation.images.empty_camera_0": {"type": "VISUAL", "shape": [3, 224, 224]},
    },
    "output_features": {"action": {"type": "ACTION", "shape": [7]}},
}


class ConfigTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, name, data):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data if isinstance(data, str) else json.dumps(data))
        return path

    def facts(self, path=None):
        note = io.StringIO()
        with contextlib.redirect_stderr(note):
            facts = policy_config.read(path or self.root)
        self.note = note.getvalue()
        return {k: v["value"] for k, v in facts.items()}

    def test_lerobot(self):
        self.write("config.json", SMOL)
        self.write("train_config.json", {"steps": 25000, "batch_size": 32, "dataset": {"repo_id": "lerobot/libero", "root": None},
                                         "output_dir": "/home/me/out", "wandb": {"entity": "me"}})
        self.assertEqual(self.facts(), {
            "policy_type": "smolvla", "cameras": "camera1 (3 x 256 x 256), camera2 (3 x 256 x 256)", "state_size": 8,
            "action_size": 7, "action_chunk": 50, "action_steps": 10, "observation_steps": 1,
            "planned_training_steps": 25000, "batch_size": 32,
        })

    def test_padded_widths_are_not_sizes(self):
        self.write("config.json", {"type": "pi0", "max_action_dim": 32, "max_state_dim": 32,
                                   "input_features": {"observation.state": {"type": "STATE", "shape": [32]}},
                                   "output_features": {"action": {"type": "ACTION", "shape": [32]}}})
        self.assertEqual(self.facts(), {"policy_type": "pi0"})

    def test_older_lerobot(self):
        self.write("config.json", {"input_shapes": {"observation.images.top": [3, 480, 640], "observation.state": [14]},
                                   "output_shapes": {"action": [14]}, "horizon": 16})
        self.assertEqual(self.facts(), {"cameras": "top (3 x 480 x 640)", "state_size": 14, "action_size": 14, "action_chunk": 16})

    def test_step_reached(self):
        self.write("checkpoints/000500/pretrained_model/config.json", SMOL)
        self.write("checkpoints/000500/training_state/training_step.json", {"step": 500})
        self.assertEqual(self.facts(self.root / "checkpoints/000500/pretrained_model")["training_steps"], 500)

    def test_cameras_left_over_from_a_base_model(self):
        camera = {"type": "VISUAL", "shape": [3, 256, 256]}
        inputs = {f"observation.images.{n}": camera for n in ("camera1", "camera2", "camera3")}
        self.write("config.json", {**SMOL, "input_features": inputs})
        self.assertIn("camera3", self.facts()["cameras"])
        self.write("config.json", {**SMOL, "input_features": {**inputs, "observation.images.left wrist": camera}})
        self.assertNotIn("cameras", self.facts())
        self.write("config.json", {**SMOL, "input_features": {"observation.images.left wrist": camera}})
        self.assertEqual(self.facts()["cameras"], "left wrist (3 x 256 x 256)")

    def test_an_action_size_that_is_not_the_whole_action(self):
        self.write("config.json", {**SMOL, "num_discrete_actions": 3})
        self.assertNotIn("action_size", self.facts())
        self.write("config.json", {**SMOL, "type": "reward_classifier"})
        self.assertNotIn("action_size", self.facts())

    def test_dataset_names_are_left_out(self):
        self.write("config.json", SMOL)
        self.write("train_config.json", {"steps": 5, "dataset": {"repo_id": "me/secret-project", "root": None}})
        self.assertNotIn("secret", str(self.facts()))

    def test_bad_values_give_no_fact(self):
        self.write("config.json", {
            "type": "/home/me/model", "chunk_size": True, "n_obs_steps": -1, "n_action_steps": "5",
            "input_features": {"observation.state": {"type": "STATE", "shape": [10**30]},
                               "observation.images.a": {"type": "VISUAL", "shape": [3, 2, 2]},
                               "observation.images./etc": {"type": "VISUAL", "shape": [3, 2, 2]}},
            "output_features": [1],
        })
        self.assertEqual(self.facts(), {})

    def test_damaged_config(self):
        for text in ("{", "[1]", "[" * 100_000, " " * (policy_config.MAX_CONFIG + 1), '{"type": NaN, "x": ' + "9" * 10_000 + "}"):
            self.write("config.json", text)
            self.assertEqual(self.facts(), {})
            self.assertTrue(not self.note or self.note.count("\n") == 1)
            self.assertNotIn(str(self.root), self.note)

    def test_hub(self):
        self.write("config.json", {"model_type": "qwen3", "chunk_size": 9, "action_dim": 4})
        self.assertEqual(self.facts(), {"policy_type": "qwen3"})
        self.write("config.json", {"model_type": "Gr00tN1d6", "action_horizon": 50, "max_action_dim": 128})
        self.assertEqual(self.facts(), {"policy_type": "Gr00tN1d6"})
        self.write("config.json", {"model_type": "gr00t_n1_5", "action_horizon": 16, "action_dim": 32})
        self.assertEqual(self.facts(), {"policy_type": "gr00t_n1_5", "action_chunk": 16})
        stats = {name: {"action": {"mean": [0] * 7}} for name in ("a", "b")}
        self.write("config.json", {"model_type": "openvla", "norm_stats": stats})
        self.assertEqual(self.facts()["action_size"], 7)

    def test_only_the_usual_file_names(self):
        self.write("config.json", SMOL)
        self.assertEqual(self.facts(self.write("other.pt", "")), {})
        self.assertTrue(self.facts(self.write("model-00001-of-00002.safetensors", "")))
        (self.root / "below").mkdir()
        self.assertEqual(self.facts(self.root / "below"), {})

    def test_sb3(self):
        with zipfile.ZipFile(self.root / "a.zip", "w") as archive:
            archive.writestr("data", json.dumps({"num_timesteps": 100, "batch_size": 64,
                                                 "observation_space": {"_shape": [8]}, "action_space": {"_shape": []}}))
            archive.writestr("policy.pth", "")
        self.assertEqual(self.facts(self.root / "a.zip"), {"state_size": 8, "training_steps": 100, "batch_size": 64})

    def test_rsl_rl(self):
        try:
            import yaml  # noqa: F401
        except ImportError:
            self.skipTest("needs pyyaml")
        self.write("params/agent.yaml", "max_iterations: 1500\nrun_name: me\nalgorithm: {class_name: PPO}\n")
        model = self.write("model_100.pt", "")
        self.assertEqual(self.facts(model), {"policy_type": "PPO", "planned_training_steps": 1500})
        for bad in ("a: &a [1]\nb: [*a]\n", "!!python/object/apply:os.system [echo]\n"):
            self.write("params/agent.yaml", bad)
            self.assertEqual(self.facts(model), {})

    def test_recordings_and_typed_facts(self):
        policy = {"file": "a", "format": "safetensors", "parts": [], "facts": {"batch_size": {"value": 8, "from": "config"}}}
        self.assertIsNone(policy_problem(policy))
        typed = with_info(policy, self.write("info.json", {"batch_size": 16}))
        self.assertEqual(typed["facts"]["batch_size"], {"value": 16, "from": "you"})


if __name__ == "__main__":
    unittest.main()
