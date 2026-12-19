"""PolicyDiff ROS 2 recorder package."""

from .recorder_core import (
    JSONL_SUFFIXES,
    TopicRecorder,
    TopicSpec,
    extract_reward,
    extract_spec,
    is_jsonl_path,
    normalize_msg_type,
    parse_field_spec,
    parse_mapping,
)

__all__ = [
    "JSONL_SUFFIXES",
    "TopicRecorder",
    "TopicSpec",
    "extract_reward",
    "extract_spec",
    "is_jsonl_path",
    "normalize_msg_type",
    "parse_field_spec",
    "parse_mapping",
]
