"""Offline test suites for paired recordings."""

from math import isfinite

from .artifacts import DEMO, config, paired
from .diff import signal_stats


def test_suite(spec, path=None):
    suite = config(spec)
    checks = suite.get("tests")
    if not isinstance(checks, list) or not checks:
        raise ValueError("Expected a nonempty tests list")
    rows = []
    for ep in paired([path or DEMO]):
        a, b = ep["runs"]
        metrics = {
            "return": b["score"],
            "duration": len(b["frames"]) * ep["dt"],
        }
        signals = {}
        for test in checks:
            if not isinstance(test, dict) or set(test) - {
                "name",
                "metric",
                "signal",
                "min",
                "max",
            }:
                raise ValueError("Invalid test fields")
            metric = test["metric"]
            bounds = [k for k in ("min", "max") if k in test]
            if not bounds or any(
                type(test[k]) not in (float, int) or not isfinite(test[k])
                for k in bounds
            ):
                raise ValueError("Specify finite numeric min or max")
            if len(bounds) == 2 and test["min"] > test["max"]:
                raise ValueError("min exceeds max")
            if metric == "return_delta" or metric in metrics:
                if "signal" in test:
                    raise ValueError("Unexpected signal on episode metric")
                if metric == "return_delta":
                    value = b["score"] - a["score"]
                    if not isfinite(value):
                        raise ValueError("Score delta overflows the finite range")
                else:
                    value = metrics[metric]
            else:
                group, _, measure = metric.partition(".")
                if group not in (
                    "actions",
                    "observations",
                    "same_input",
                ) or measure not in ("mae", "peak", "rmse"):
                    raise ValueError(f"Unknown metric {metric}")
                if group not in signals:
                    signals[group] = {
                        r["signal"]: r
                        for r in signal_stats(
                            ep, group == "observations", group == "same_input"
                        )
                    }
                value = signals[group][test["signal"]][measure]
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
    return rows
