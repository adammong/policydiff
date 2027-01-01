"""Offline test suites for paired recordings."""

from math import isfinite

from .artifacts import DEMO, config, episode_has_rewards, paired
from .coverage import check_limit, missing, too_short
from .diff import score_delta, signal_stats

EPISODE_METRICS = ("return_delta", "return", "duration")
SIGNAL_GROUPS = ("actions", "observations", "same_input")
SIGNAL_MEASURES = ("mae", "peak", "rmse")
SUITE_KEYS = ("tests", "expect_seeds", "min_episodes", "duration_drop")


def _validate_tests(checks):
    for test in checks:
        if not isinstance(test, dict) or set(test) - {
            "name",
            "metric",
            "signal",
            "min",
            "max",
        }:
            raise ValueError("Invalid test fields")
        metric = test.get("metric")
        if not isinstance(metric, str):
            raise ValueError("Test metric must be a string")
        bounds = [k for k in ("min", "max") if k in test]
        if not bounds or any(
            type(test[k]) not in (float, int) or not isfinite(test[k])
            for k in bounds
        ):
            raise ValueError("Specify finite numeric min or max")
        if len(bounds) == 2 and test["min"] > test["max"]:
            raise ValueError("min exceeds max")
        if metric in EPISODE_METRICS:
            if "signal" in test:
                raise ValueError("Unexpected signal on episode metric")
        else:
            group, _, measure = metric.partition(".")
            if group not in SIGNAL_GROUPS or measure not in SIGNAL_MEASURES:
                raise ValueError(f"Unknown metric {metric}")
            signal = test.get("signal")
            if not isinstance(signal, str) or not signal:
                raise ValueError("Specify a signal for signal metrics")


def test_suite(spec, path=None):
    suite = config(spec)
    unknown = sorted(str(key) for key in suite if key not in SUITE_KEYS)
    if unknown:
        raise ValueError(
            f"Unknown suite key(s): {', '.join(unknown)}. A suite takes {', '.join(SUITE_KEYS)}"
        )
    limit = check_limit(suite["duration_drop"]) if "duration_drop" in suite else None
    checks = suite.get("tests")
    if not isinstance(checks, list) or not checks:
        raise ValueError("Expected a nonempty tests list")
    _validate_tests(checks)
    rows = []
    episodes = paired([path or DEMO])
    # An error rather than failed rows, so a caller can't read a pass from the rows alone.
    problems = missing(episodes, suite.get("expect_seeds"), suite.get("min_episodes"))
    if problems:
        raise ValueError(f"The recording lacks what the suite requires: {'; '.join(problems)}")
    for ep in episodes:
        a, b = ep["runs"]
        scored = episode_has_rewards(ep)
        metrics = {
            "return": b["score"],
            "duration": len(b["frames"]) * ep["dt"],
        }
        signals = {}
        for test in checks:
            metric = test["metric"]
            if not scored and metric in ("return", "return_delta"):
                # Missing rewards cannot satisfy a reward gate; never report a fake 0.
                rows.append(
                    {
                        "seed": ep["seed"],
                        "task": ep.get("task", "Hopper"),
                        "test": test,
                        "value": None,
                        "passed": False,
                        "unscored": True,
                    }
                )
                continue
            if metric == "return_delta":
                value = score_delta(a["score"], b["score"])
            elif metric in metrics:
                value = metrics[metric]
            else:
                group, _, measure = metric.partition(".")
                if group not in signals:
                    signals[group] = {
                        r["signal"]: r
                        for r in signal_stats(
                            ep, group == "observations", group == "same_input"
                        )
                    }
                stats = signals[group]
                if test["signal"] not in stats:
                    raise ValueError(
                        f"Unknown {group} signal {test['signal']!r}"
                    )
                value = stats[test["signal"]][measure]
            if not isfinite(value):
                raise ValueError(f"Non-finite value for metric {metric}")
            passed = (
                test.get("min", -float("inf")) <= value <= test.get("max", float("inf"))
            )
            rows.append(
                {
                    "seed": ep["seed"],
                    "task": ep.get("task", "Hopper"),
                    "test": test,
                    "value": value,
                    "passed": passed,
                }
            )
    if limit is not None:
        short = {id(row[0]) for row in too_short(episodes, limit)}
        rows += [
            {
                "seed": ep["seed"],
                "task": ep.get("task", "Hopper"),
                "test": {"metric": "duration_drop", "max": limit},
                "value": round((len(ep["runs"][0]["frames"]) - len(ep["runs"][1]["frames"])) * ep["dt"], 8),
                "passed": id(ep) not in short,
            }
            for ep in episodes
        ]
    return rows
