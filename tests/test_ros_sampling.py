"""How `policydiff import` turns bag messages into samples. Runs without the extras."""

import unittest
from types import SimpleNamespace
from unittest import mock

from policydiff.ros_commands import ARRAYS, JOINT_STATE, TRAJECTORY, read_run

ARRAY = ARRAYS[0]
START = 10**12  # log time of the first message, in ns


def ns(seconds):
    return START + round(seconds * 1e9)


def state(**joints):
    return SimpleNamespace(name=list(joints), position=list(joints.values()), velocity=[], effort=[])


def duration(seconds):
    whole = int(seconds)
    return SimpleNamespace(sec=whole, nanosec=round((seconds - whole) * 1e9))


def trajectory(points, times=None, joints=("a",), stamp=0.0):
    """``points`` is one list of positions per point, ``times`` their time_from_start."""
    made = [SimpleNamespace(positions=list(p), velocities=[], accelerations=[], effort=[]) for p in points]
    if times is not None:
        for point, t in zip(made, times):
            point.time_from_start = duration(t)
    return SimpleNamespace(header=SimpleNamespace(stamp=duration(stamp)), joint_names=list(joints), points=made)


def array(*data):
    return SimpleNamespace(data=list(data))


def states(seconds, hz=100, skip=(), offset=0.0, **joints):
    """Joint states for ``seconds``; each joint is a function of time or a constant."""
    out = []
    for k in range(round(seconds * hz)):
        t = k / hz + offset
        if skip and skip[0] <= t < skip[1]:
            continue
        out.append((ns(t), state(**{n: v(t) if callable(v) else v for n, v in joints.items()})))
    return JOINT_STATE, out


def commands(kind, make, seconds, hz=50, begin=0.0):
    """``make(t)`` sent at ``hz`` from ``begin``, each 1 ms before the tick."""
    first = round(begin * hz)
    return kind, [(ns(k / hz - 0.001), make(k / hz)) for k in range(first, round(seconds * hz))]


def read(streams, actions=None, state_topic="/joint_states", **options):
    topics = {name: (kind, len(sent)) for name, (kind, sent) in streams.items()}

    def messages(names):
        sent = [(stamp, name, msg) for name in names for stamp, msg in streams[name][1]]
        yield from sorted(sent, key=lambda m: m[0])

    info = {}
    with mock.patch("policydiff.ros_commands._open_topics", return_value=(topics, messages)):
        run, times, notes = read_run(
            "run.mcap", "ros2_mcap", state_topic, "run", "Hardware", actions, info, **options
        )
    measured, commanded = run.schema
    rows = [
        (dict(zip(measured, f[1 : 1 + len(measured)])), dict(zip(commanded, f[1 + len(measured) : -1])))
        for f in run.frames
    ]
    return SimpleNamespace(
        times=times,
        dt=times[1] - times[0],
        state={n: [r[0][n] for r in rows] for n in measured},
        action={n: [r[1][n] for r in rows] for n in commanded},
        notes="; ".join(notes),
        info=info,
    )


class Grid(unittest.TestCase):
    def test_a_joint_state_dropout_keeps_the_commands(self):
        ramp = lambda t: t
        found = read({
            "/joint_states": states(3, skip=(1.0, 2.4), a=ramp),
            "/cmd": commands(TRAJECTORY, lambda t: trajectory([[t]]), 3),
        })
        self.assertEqual(found.dt, 0.01)
        for t, command, measured in zip(found.times, found.action["a"], found.state["a"]):
            self.assertAlmostEqual(command, t, delta=0.021)  # commands arrive at 50 Hz
            self.assertAlmostEqual(measured, t, delta=1e-6)  # interpolated across the gap

    def test_commands_faster_than_joint_states_set_the_interval(self):
        spike = lambda t: trajectory([[1.0 if 1.5 <= t < 1.54 else 0.0]])
        streams = {"/joint_states": states(3, hz=20, a=0.0), "/cmd": commands(TRAJECTORY, spike, 3, hz=200)}
        found = read(streams)
        self.assertEqual(found.dt, 0.005)
        self.assertEqual(sum(v == 1.0 for v in found.action["a"]), 8)
        self.assertEqual(found.info["lost"], {"/cmd": 0})
        coarse = read(streams, dt=0.05)
        self.assertEqual(coarse.dt, 0.05)
        self.assertEqual(max(coarse.action["a"]), 1.0)  # a grid point happens to fall on it
        shifted = lambda t: trajectory([[1.0 if 1.51 <= t < 1.54 else 0.0]])
        streams["/cmd"] = commands(TRAJECTORY, shifted, 3, hz=200)
        missed = read(streams, dt=0.05)
        self.assertEqual(max(missed.action["a"]), 0.0)
        self.assertEqual(missed.info["lost"], {"/cmd": 6})

    def test_regular_logs_are_sampled_at_their_joint_states(self):
        found = read({
            "/joint_states": states(2, a=lambda t: t),
            "/cmd": commands(TRAJECTORY, lambda t: trajectory([[t]]), 2),
        })
        self.assertEqual((found.dt, len(found.times)), (0.01, 200))
        self.assertEqual(found.action["a"][:4], [0.0, 0.0, 0.02, 0.02])

    def test_a_long_log_does_not_grow_without_limit(self):
        with mock.patch("policydiff.ros_commands._MOST_SAMPLES", 500):
            found = read({
                "/joint_states": states(20, hz=20, a=0.0),
                "/cmd": commands(TRAJECTORY, lambda t: trajectory([[0.0]]), 20, hz=200),
            })
        self.assertAlmostEqual(found.dt, 0.04, delta=0.001)


class ArmFirst(unittest.TestCase):
    def test_a_joint_state_logged_just_before_the_first_command_starts_the_run(self):
        found = read({
            "/joint_states": states(2, offset=0.008, a=0.0),  # 1 ms before the command at 19 ms
            "/cmd": commands(TRAJECTORY, lambda t: trajectory([[t + 5]]), 2, begin=0.02),
        })
        self.assertEqual((found.action["a"][0], found.info["start_offset_s"]), (5.02, 0.01))

    def test_a_late_gripper_does_not_move_the_start(self):
        arm = lambda t: array(t, t, t, t, t, t)
        for at in (0.5, 1.1):
            found = read({
                "/joint_states": states(3, a=0.0),
                "/arm/commands": commands(ARRAY, arm, 3, begin=0.2),
                "/gripper/commands": commands(ARRAY, lambda t: array(0.8), 3, begin=at),
            })
            self.assertAlmostEqual(found.action["arm/commands[0]"][0], 0.2, places=6)
            self.assertEqual(set(found.action["gripper/commands[0]"]), {0.8})
            self.assertIn("/gripper/commands", found.info["borrowed"])
            self.assertIn("no measurement to hold", found.notes)

    def test_idle_time_before_the_policy_is_still_trimmed(self):
        found = read({
            "/joint_states": states(3, a=0.0),
            "/cmd": commands(TRAJECTORY, lambda t: trajectory([[t]]), 3, begin=1.5),
        })
        self.assertAlmostEqual(found.action["a"][0], 1.5)
        self.assertIn("starts 1.5 s in", found.notes)


class Trajectories(unittest.TestCase):
    def test_one_trajectory_sent_once_is_followed(self):
        points = [[k * 0.1] for k in range(21)]
        plan = trajectory(points, [k * 0.1 for k in range(21)])
        found = read({"/joint_states": states(2, a=0.0), "/plan": (TRAJECTORY, [(ns(-0.001), plan)])})
        for t, command in zip(found.times, found.action["a"]):
            self.assertAlmostEqual(command, t + 0.001, delta=1e-6)
        self.assertEqual(found.info["points"]["/plan"]["unreached"], 0)

    def test_a_plan_that_outlasts_the_recording_is_reported_only_if_by_much(self):
        for seconds, unreached in ((2.2, 0), (4.0, 16)):
            plan = trajectory([[0.0]] * (int(seconds * 10) + 1), [k * 0.1 for k in range(int(seconds * 10) + 1)])
            found = read({"/joint_states": states(2, a=0.0), "/plan": (TRAJECTORY, [(ns(0), plan)])})
            self.assertEqual(found.info["points"]["/plan"]["unreached"], unreached)

    def test_points_already_due_on_arrival_count_as_unused(self):
        plan = trajectory([[float(k)] for k in range(10)], [k * 0.1 for k in range(10)], stamp=(START - 5e8) / 1e9)
        found = read({"/joint_states": states(2, a=0.0), "/plan": (TRAJECTORY, [(ns(0), plan)])})
        self.assertEqual(found.info["points"]["/plan"]["unreached"], 5)

    def test_a_newer_chunk_replaces_the_rest_of_the_one_before(self):
        def chunk(t):
            # Points from 0.3 s ahead are wrong, but the next chunk arrives before they are due.
            return trajectory([[t + j * 0.1 + (5 if j >= 3 else 0)] for j in range(8)], [j * 0.1 for j in range(8)])

        found = read({"/joint_states": states(2, a=0.0), "/policy": commands(TRAJECTORY, chunk, 2, hz=10)})
        for t, command in zip(found.times, found.action["a"]):
            self.assertAlmostEqual(command, t, delta=0.002)
        points = found.info["points"]["/policy"]
        self.assertGreater(points["unreached"], 0.6 * points["points"])

    def test_naming_a_point_reads_only_that_point(self):
        plan = lambda t: trajectory([[t], [t + 7]], [0.0, 0.1])
        streams = {"/joint_states": states(2, a=0.0), "/policy": commands(TRAJECTORY, plan, 2, hz=10)}
        found = read(streams, ["/policy:points[1].positions"])
        self.assertEqual(found.action["a"][:11], [7.0] * 10 + [7.1])
        self.assertEqual(found.info["points"]["/policy"]["unreached"], 0)

    def test_without_usable_times_point_zero_is_read(self):
        plan = lambda t: trajectory([[t], [t + 7]], [0.0, 0.0])
        found = read({"/joint_states": states(2, a=0.0), "/policy": commands(TRAJECTORY, plan, 2, hz=10)})
        self.assertAlmostEqual(found.action["a"][-1], 1.9)
        self.assertEqual(found.info["points"]["/policy"]["untimed"], 20)

    def test_a_long_single_point_is_a_move_and_a_short_one_a_setpoint(self):
        move = (TRAJECTORY, [(ns(0), trajectory([[1.0]], [2.0]))])
        found = read({"/joint_states": states(3, a=0.0), "/goal": move})
        self.assertAlmostEqual(found.action["a"][100], 0.5, places=6)
        self.assertEqual(found.action["a"][-1], 1.0)
        step = (TRAJECTORY, [(ns(0), trajectory([[1.0]], [0.05]))])
        self.assertEqual(read({"/joint_states": states(3, a=0.0), "/goal": step}).action["a"][0], 1.0)

    def test_an_empty_trajectory_stops_where_the_arm_was_sent(self):
        sent = [(ns(0), trajectory([[1.0]], [2.0])), (ns(1), trajectory([], []))]
        found = read({"/joint_states": states(3, a=0.0), "/goal": (TRAJECTORY, sent)})
        self.assertAlmostEqual(found.action["a"][-1], 0.5, places=6)

    def test_the_header_stamp_says_when_the_trajectory_starts(self):
        plan = trajectory([[0.0], [1.0]], [0.0, 1.0], stamp=(START - 500_000_000) / 1e9)
        found = read({"/joint_states": states(2, a=0.0), "/plan": (TRAJECTORY, [(ns(0), plan)])})
        self.assertAlmostEqual(found.action["a"][0], 0.5, places=6)


class SplitStates(unittest.TestCase):
    def test_publishers_sharing_a_topic_are_merged_by_name(self):
        arm = states(2, a=lambda t: t)[1]
        finger = states(2, hz=50, offset=0.003, finger=0.02)[1]
        found = read({
            "/joint_states": (JOINT_STATE, sorted(arm + finger, key=lambda m: m[0])),
            "/cmd": commands(TRAJECTORY, lambda t: trajectory([[t]]), 2),
        })
        self.assertEqual(sorted(found.state), ["a", "finger"])
        self.assertAlmostEqual(found.state["a"][50], 0.5, places=6)
        self.assertIn("merged joint states by name from 2 publishers", found.notes)

    def test_topics_are_merged_when_asked(self):
        streams = {
            "/left/joint_states": states(2, a=1.0),
            "/right/joint_states": states(2, offset=0.004, b=2.0),
            "/cmd": commands(TRAJECTORY, lambda t: trajectory([[t, -t]], joints=("a", "b")), 2),
        }
        found = read(streams, state_topic="/left/joint_states", more_states=["/right/joint_states"])
        self.assertEqual((found.state["a"][0], found.state["b"][0]), (1.0, 2.0))
        self.assertEqual(sorted(found.action), ["a", "b"])

    def test_a_joint_reported_twice_is_refused(self):
        streams = {
            "/left/joint_states": states(2, a=1.0),
            "/right/joint_states": states(2, a=2.0),
            "/cmd": commands(TRAJECTORY, lambda t: trajectory([[t]]), 2),
        }
        with self.assertRaisesRegex(ValueError, "both report a.*--state"):
            read(streams, state_topic="/left/joint_states", more_states=["/right/joint_states"])
        overlapping = states(2, a=1.0)[1] + states(2, offset=0.004, a=1.0, b=2.0)[1]
        streams["/joint_states"] = (JOINT_STATE, sorted(overlapping, key=lambda m: m[0]))
        with self.assertRaisesRegex(ValueError, "appears in more than one"):
            read(streams)


if __name__ == "__main__":
    unittest.main()
