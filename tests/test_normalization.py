"""Normalisation statistics kept beside a model, or inside older checkpoints."""

import json
import struct
import unittest

from policydiff import normalization, policy_info
from policydiff.policy_info import describe, policy_problem

from tests.test_policy_info import Temp
from tests.test_policy_info_files import value, write


def floats(values):
    return ("F32", [len(values)], struct.pack(f"<{len(values)}f", *values))


def stats(**features):
    """{"action": {"mean": [...]}} as the tensors of a processor's state file."""
    return {f"{key.replace('__', '.')}.{name}": floats(v) for key, by in features.items() for name, v in by.items()}


class Normalisation(Temp):
    def model(self, name, action=(1, 2), state=(0, 0, 0), mode="MEAN_STD", extra=None, names=None):
        """A folder laid out as LeRobot saves one."""
        folder = self.dir / name
        write(folder / "model.safetensors", {"model.w": ("BF16", [4, 4])})
        config = {"type": "smolvla", **({"action_feature_names": names} if names else {})}
        (folder / "config.json").write_text(json.dumps(config))
        norm_map = {"STATE": mode, "ACTION": mode, "VISUAL": "IDENTITY"}
        held = {"action": {"mean": list(action), "std": [1] * len(action), **(extra or {})},
                "observation__state": {"mean": list(state), "std": [1] * len(state)},
                "episode_index": {"mean": [len(name)]}}
        for stage, registry, types in (("preprocessor", "normalizer_processor", ("STATE", "ACTION")),
                                       ("postprocessor", "unnormalizer_processor", ("ACTION",))):
            features = {"action" if t == "ACTION" else "observation.state": {"type": t} for t in types}
            file = f"policy_{stage}_step_0_{registry}.safetensors"
            write(folder / file, stats(**held))
            (folder / f"policy_{stage}.json").write_text(json.dumps({"steps": [
                {"registry_name": registry, "config": {"features": features, "norm_map": norm_map}, "state_file": file}]}))
        return folder

    def compare(self, a, b):
        a, b = describe(a), describe(b)
        return policy_info.compare(a, b), policy_info.as_text(a, b)

    def test_different_action_statistics_are_reported_per_dimension(self):
        a = self.model("a", names=["x", "gripper"])
        b = self.model("b", action=(10, 2), names=["x", "gripper"])
        result, text = self.compare(a, b)
        found = result["normalization"]
        self.assertEqual(found["status"], "differs")
        self.assertTrue(text.startswith("NORMALISATION DIFFERS"))
        self.assertIn("action: mode MEAN_STD; mean differ in 1 of 2 dimensions", text)
        self.assertIn("[0] x", text)
        self.assertIn("1 → 10", text)
        action = next(r for r in found["features"] if r["feature"] == "action")
        self.assertEqual(action["statistics"][0]["differing"], [{"dimension": 0, "name": "x", "a": 1.0, "b": 10.0}])
        self.assertEqual({r["feature"]: r["status"] for r in found["features"]}, {"action": "differs", "observation.state": "same"})
        json.dumps(result)

    def test_sizes_describe_the_model_alone(self):
        got = describe(self.model("a"))
        self.assertEqual(value(got, "parameters"), 16)
        self.assertEqual(value(got, "file_size"), (self.dir / "a" / "model.safetensors").stat().st_size)
        self.assertIsNone(policy_problem(got))
        self.assertIsNotNone(policy_problem({**got, "normalization": {"features": {"action": 1}}}))

    def test_a_model_file_finds_the_statistics_beside_it(self):
        a, b = self.model("a"), self.model("b", state=(5, 0, 0))
        result, _ = self.compare(a / "model.safetensors", b / "model.safetensors")
        self.assertEqual(result["normalization"]["status"], "differs")

    def test_same_statistics(self):
        result, text = self.compare(self.model("a"), self.model("bb"))
        self.assertEqual(result["normalization"]["status"], "same")
        self.assertTrue(text.startswith("Normalisation: the same for state and action."))

    def test_statistics_the_mode_does_not_read_do_not_count(self):
        result, text = self.compare(self.model("a", extra={"q99": [1, 1]}), self.model("b", extra={"q99": [9, 1]}))
        self.assertEqual(result["normalization"]["status"], "same")
        self.assertIn("only q99 differ, which mode MEAN_STD doesn't read", text)

    def test_different_modes(self):
        result, text = self.compare(self.model("a"), self.model("b", mode="MIN_MAX"))
        self.assertEqual(result["normalization"]["status"], "differs")
        self.assertIn("mode MEAN_STD vs MIN_MAX", text)

    def test_statistics_in_one_model_only(self):
        bare = write(self.dir / "bare" / "model.safetensors", {"model.w": ("BF16", [4, 4])}).parent
        result, text = self.compare(self.model("a"), bare)
        self.assertEqual(result["normalization"]["status"], "only in A")
        self.assertIn("only a normalises action and observation.state", text)

    def test_a_long_difference_is_cut_short(self):
        a = self.model("a", action=[0] * 30)
        b = self.model("b", action=[1] * 30)
        result, text = self.compare(a, b)
        self.assertIn("and 22 more dimensions", text)
        action = result["normalization"]["features"][0]
        self.assertEqual(len(action["statistics"][0]["differing"]), 30)

    def test_statistics_without_a_processor_json(self):
        folders = []
        for name, mean in (("a", 1), ("b", 10)):
            folder = write(self.dir / name / "model.safetensors", {"model.w": ("BF16", [4, 4])}).parent
            write(folder / "policy_postprocessor_step_0_unnormalizer_processor.safetensors", stats(action={"mean": [mean]}))
            folders.append(folder)
        result, _ = self.compare(*folders)
        self.assertEqual(result["normalization"]["status"], "differs")

    def test_a_missing_statistics_file_is_said(self):
        a, b = self.model("a"), self.model("b")
        (b / "policy_postprocessor_step_0_unnormalizer_processor.safetensors").unlink()
        _, text = self.compare(a, b)
        self.assertIn("is missing", text)

    def test_neither_model_has_statistics(self):
        a = write(self.dir / "a" / "model.safetensors", {"model.w": ("BF16", [4, 4])})
        b = write(self.dir / "b" / "model.safetensors", {"model.w": ("BF16", [4, 4])})
        result, text = self.compare(a, b)
        self.assertNotIn("normalization", result)
        self.assertNotIn("ormalis", text)

    def test_older_checkpoints_keep_them_in_the_weights(self):
        def old(name, mean):
            path = write(self.dir / name / "model.safetensors", {
                "model.w": ("F32", [4, 4]),
                "normalize_inputs.buffer_observation_state.mean": floats([0, 0, 0]),
                "normalize_inputs.buffer_observation_state.std": floats([1, 1, 1]),
                "normalize_targets.buffer_action.mean": floats([mean, 2]),
                "normalize_targets.buffer_action.std": floats([1, 1]),
                "unnormalize_outputs.buffer_action.mean": floats([mean, 2]),
                "unnormalize_outputs.buffer_action.std": floats([1, 1]),
            })
            (path.parent / "config.json").write_text(json.dumps({"normalization_mapping": {"ACTION": "MEAN_STD", "STATE": "MEAN_STD"}}))
            return path.parent

        a, b = old("a", 1), old("b", 10)
        self.assertEqual(value(describe(a), "parameters"), 16)
        result, _ = self.compare(a, b)
        self.assertEqual(result["normalization"]["status"], "differs")
        # The same statistics in the newer layout are the same.
        result, _ = self.compare(a, self.model("new"))
        self.assertEqual(result["normalization"]["status"], "same")

    def test_molmoact2_norm_stats(self):
        folders = []
        for name, top in (("a", 1.0), ("b", 2.0)):
            folder = write(self.dir / name / "model.safetensors", {"model.w": ("F32", [4, 4])}).parent
            (folder / "norm_stats.json").write_text(json.dumps({"norm_mode": "q01_q99", "metadata_by_tag": {"libero": {
                "action_stats": {"q01": [-1.0], "q99": [top], "names": ["x"]}}}}))
            folders.append(folder)
        result, text = self.compare(*folders)
        self.assertEqual(result["normalization"]["status"], "differs")
        self.assertIn("mode QUANTILES", text)
        self.assertIn("[0] x", text)

    def test_neither_value_nor_name_can_break_the_report(self):
        self.assertIsNone(normalization.compare(None, None))
        result, _ = self.compare(self.model("a", action=(float("nan"), 2)), self.model("b", action=(float("nan"), 2)))
        self.assertEqual(result["normalization"]["status"], "same")
        json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
