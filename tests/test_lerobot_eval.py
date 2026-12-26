"""LeRobot evaluation recordings: the dataset's own joint names and success labels."""

import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

from policydiff import save_run
from policydiff.adapters import EpisodeRef, FieldMapping, lerobot
from policydiff.importer import _extract_raw_lerobot, import_recordings
from policydiff.rank import rank
from policydiff.recorder import Run

REGULAR = [i / 10 for i in range(9)]


@unittest.skipUnless(importlib.util.find_spec("pyarrow"), "needs pyarrow")
class LeRobotEvalTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def dataset(self, name="ds", times=REGULAR, success=None, **columns):
        import pyarrow as pa
        import pyarrow.parquet as pq

        root = self.root / name
        (root / "meta").mkdir(parents=True)
        (root / "data" / "chunk-000").mkdir(parents=True)
        named = {"names": ["hip", "knee"]}
        (root / "meta" / "info.json").write_text(json.dumps({
            "codebase_version": "v2.1", "fps": 10, "features": {"joint_state": named, "joint_action": named},
        }))
        n = len(times)
        table = {
            "episode_index": [0] * n, "frame_index": list(range(n)), "timestamp": times,
            "observation.state": [[float(i)] for i in range(n)], "action": [[0.0]] * n,
            "joint_state": [[1.0, 2.0]] * n, "joint_action": [[3.0, 4.0]] * n, **columns,
        }
        if success is not None:
            table["next.success"] = success
        pq.write_table(pa.table(table), root / "data" / "chunk-000" / "episode_000000.parquet")
        return root

    def test_mapped_columns_keep_the_dataset_names(self):
        root = self.dataset()
        run, _ = lerobot(root, 0, "a", mapping=FieldMapping(state=["joint_state"], action=["joint_action"]))
        self.assertEqual(run.schema, [["hip", "knee"], ["hip", "knee"]])
        both, _ = lerobot(root, 0, "a", mapping=FieldMapping(state=["joint_state", "joint_action"]))
        self.assertEqual(both.schema[0], ["joint_state.hip", "joint_state.knee", "joint_action.hip", "joint_action.knee"])

    def test_a_mapping_written_for_numbered_names_still_works(self):
        mapping = FieldMapping(state=["joint_state"], renames={"joint_state 0": "Hip"})
        run, _ = lerobot(self.dataset(), 0, "a", mapping=mapping)
        self.assertEqual(run.schema[0], ["Hip", "joint_state 1"])

    def test_next_success_becomes_the_outcome(self):
        won, _ = lerobot(self.dataset("won", success=[False] * 6 + [True] * 3), 0, "a")
        lost, _ = lerobot(self.dataset("lost", success=[False] * 9), 0, "a")
        unknown, _ = lerobot(self.dataset("unknown"), 0, "a")
        self.assertEqual((won.outcome, lost.outcome), ("Success at step 7", "Failure"))
        self.assertFalse(hasattr(unknown, "outcome"))

    def test_resampling_moves_the_success_step(self):
        run, dt = lerobot(self.dataset(success=[False] * 6 + [True] * 3), 0, "a", dt=0.2)
        self.assertEqual((run.outcome, dt), ("Success at step 4", 0.2))  # both are 0.6 s in

    def test_datasets_rank_by_their_success_labels(self):
        for name, success in (("good", [False] * 8 + [True]), ("bad", [False] * 9)):
            run, dt = lerobot(self.dataset(name, success=success), 0, name)
            (self.root / "runs" / name).mkdir(parents=True)
            save_run(self.root / "runs" / name / "0.json", run, dt=dt)
        summary = rank([self.root / "runs"])
        self.assertEqual([(p["policy"], p["value"]) for p in summary["policies"]], [("good", 1.0), ("bad", 0.0)])

    def test_a_folder_with_uneven_timestamps_can_be_imported(self):
        root = self.dataset(times=[0, 0.1, 0.2, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8], success=[False] * 8 + [True])
        run, times = _extract_raw_lerobot(root, EpisodeRef(id=0, name="a"), None)
        self.assertEqual((len(run.frames), len(times), run.outcome), (9, 9, "Success at step 9"))
        out = self.root / "out.json"
        import_recordings([root], out, dt=0.2, yes=True, non_interactive=True, stream=io.StringIO())
        self.assertEqual(json.loads(out.read_text())[0]["runs"][0]["outcome"], "Success at step 5")

    def test_a_policy_that_outputs_nan_is_named(self):
        run = Run("broken")
        run.log({"x": 0.0}, {"dx": 0.0})
        run.log({"x": 0.0}, {"dx": float("nan")})
        with self.assertRaisesRegex(ValueError, "broken: action 'dx' is nan at frame 1"):
            save_run(self.root / "x.json", run, dt=0.1)
