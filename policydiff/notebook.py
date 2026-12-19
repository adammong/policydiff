"""Jupyter and Google Colab inline display helpers for PolicyDiff."""

import html
import os

from .artifacts import check
from .cli import read, render
from .recorder import Run, episode

__all__ = ["ViewerDisplay", "show", "show_html"]


class ViewerDisplay:
    """Lightweight HTML wrapper returned outside an active IPython shell."""

    def __init__(self, html_content: str):
        self.html = html_content

    def _repr_html_(self) -> str:
        return self.html

    def __html__(self) -> str:
        return self.html

    def __str__(self) -> str:
        return self.html

    def __repr__(self) -> str:
        return f"ViewerDisplay({len(self.html)} chars)"


def _validate_episodes(episodes):
    if not episodes:
        raise ValueError("Expected a non-empty list of episode dicts")
    for item in episodes:
        if not isinstance(item, dict):
            raise TypeError(
                f"Expected episode dict, got {type(item).__name__}"
            )
    errors = [issue for issue in check(episodes) if issue.severity == "error"]
    if errors:
        issue = errors[0]
        location = f" {issue.location}" if issue.location else ""
        message = f"[{issue.code}]{location}: {issue.message}"
        if len(errors) > 1:
            message += f" (and {len(errors) - 1} more error(s))"
        raise ValueError(message)
    for ep in episodes:
        if len(ep["runs"]) != 2:
            raise ValueError("Expected paired runs at a shared positive timestep")
    return episodes


def _resolve_document(source, *, demos):
    if source is None:
        if demos:
            return render(demos=True)
        return render(episodes=read(None), demos=False)
    if isinstance(source, (str, os.PathLike)):
        path_str = os.fspath(source)
        if not isinstance(path_str, str) or not path_str.strip():
            raise ValueError("Path must be a non-empty string")
        return render(path_str, demos=demos)
    if isinstance(source, dict):
        return render(episodes=_validate_episodes([source]), demos=demos)
    if isinstance(source, list):
        return render(episodes=_validate_episodes(source), demos=demos)
    if isinstance(source, tuple):
        if len(source) != 3:
            raise ValueError("Tuple source must be (run_a, run_b, dt)")
        run_a, run_b, dt = source
        if not isinstance(run_a, Run) or not isinstance(run_b, Run):
            raise TypeError("Tuple source must contain (Run, Run, dt)")
        return render(episodes=[episode(run_a, run_b, dt=dt)], demos=demos)
    raise TypeError(
        f"Unsupported source type {type(source).__name__}; expected path, "
        "episode dict, list of episode dicts, (run_a, run_b, dt) tuple, or None"
    )


def show_html(source=None, *, height=720, demos=False) -> str:
    """Return an HTML string embedding the viewer in a sandboxed srcdoc iframe.

    ``source`` may be a path (``str`` or ``PathLike``) to a ``.json`` or
    ``.json.gz`` recording, a single paired episode dict, a non-empty list of
    paired episode dicts, a ``(run_a, run_b, dt)`` tuple of
    :class:`~policydiff.Run` instances, or ``None`` for the bundled Hopper demo.
    """
    if isinstance(height, bool) or not isinstance(height, int) or height <= 0:
        raise ValueError("height must be a positive integer")
    if not isinstance(demos, bool):
        raise TypeError("demos must be a bool")

    doc = _resolve_document(source, demos=demos)
    escaped = html.escape(doc, quote=True)
    return (
        f'<iframe srcdoc="{escaped}" width="100%" height="{height}" '
        'style="border:0;border-radius:8px;background:#0d1117;" '
        'loading="lazy" sandbox="allow-scripts allow-downloads" '
        'title="PolicyDiff viewer"></iframe>'
    )


def show(source=None, *, height=720, demos=False):
    """Display the PolicyDiff viewer inline in JupyterLab, Notebook, VS Code, or Colab.

    Imports IPython lazily so the base package stays dependency-free. When
    called inside an active IPython kernel, displays the sandboxed
    ``<iframe srcdoc="...">`` via ``IPython.display.display`` and returns
    ``None`` so the output cell never renders twice. Outside an active shell,
    returns a :class:`ViewerDisplay` implementing ``_repr_html_()``.
    """
    iframe = show_html(source, height=height, demos=demos)
    try:
        import IPython
        from IPython.display import HTML, display
    except ImportError:
        return ViewerDisplay(iframe)
    get_ipython = getattr(IPython, "get_ipython", None)
    if callable(get_ipython) and get_ipython() is not None:
        display(HTML(iframe))
        return None
    return ViewerDisplay(iframe)
