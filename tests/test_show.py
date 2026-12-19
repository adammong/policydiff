"""Tests for policydiff.show() and policydiff.show_html()."""

import builtins
import html as html_lib
import re
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import policydiff
from policydiff import Run, episode, save_episodes, show, show_html
from policydiff.notebook import ViewerDisplay


def _make_pair(name_a="Policy A", name_b="Policy B", signal="Joint rad", action="Cmd Nm"):
    a = Run(name_a)
    b = Run(name_b)
    for i in range(6):
        t = i * 0.1
        a.log({signal: t}, {action: 0.1 * i}, reward=1.0)
        b.log({signal: t + 0.05}, {action: -0.1 * i}, reward=0.8)
    return a, b


def _extract_srcdoc(iframe_html: str) -> str:
    match = re.fullmatch(
        r'<iframe srcdoc="([^"]*)" width="100%" height="(\d+)" '
        r'style="border:0;border-radius:8px;background:#0d1117;" '
        r'loading="lazy" sandbox="allow-scripts allow-downloads" '
        r'title="PolicyDiff viewer"></iframe>',
        iframe_html,
    )
    if not match:
        raise AssertionError(f"Unexpected iframe markup: {iframe_html[:200]!r}...")
    return match.group(1)


class ShowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.run_a, self.run_b = _make_pair()
        self.ep = episode(self.run_a, self.run_b, dt=0.02, seed=7, task="Reach")
        self.json_path = self.dir / "pair.json"
        self.gz_path = self.dir / "pair.json.gz"
        save_episodes(self.json_path, [self.ep])
        save_episodes(self.gz_path, [self.ep])

    def tearDown(self):
        self.tmp.cleanup()

    def test_exports(self):
        self.assertIn("show", policydiff.__all__)
        self.assertIn("show_html", policydiff.__all__)
        self.assertIs(policydiff.show, show)
        self.assertIs(policydiff.show_html, show_html)

    def test_sources_supported(self):
        sources = [
            str(self.json_path),
            self.json_path,
            self.gz_path,
            self.ep,
            [self.ep],
            (self.run_a, self.run_b, 0.02),
        ]
        for source in sources:
            with self.subTest(source_type=type(source).__name__):
                out = show_html(source, height=640, demos=False)
                self.assertIn('height="640"', out)
                raw_srcdoc = _extract_srcdoc(out)
                decoded = html_lib.unescape(raw_srcdoc)
                self.assertIn("const armDemo=null;", decoded)
                self.assertIn("Policy A", decoded)
                self.assertIn("Policy B", decoded)

    def test_none_source_defaults_to_hopper_without_arm_demo(self):
        slim = show_html(None, demos=False)
        slim_doc = html_lib.unescape(_extract_srcdoc(slim))
        self.assertIn("const armDemo=null;", slim_doc)
        self.assertIn("Torso", slim_doc)  # or Hopper metadata from episodes.json

        full = show_html(None, demos=True)
        full_doc = html_lib.unescape(_extract_srcdoc(full))
        self.assertNotIn("const armDemo=null;", full_doc)
        self.assertLess(len(slim), len(full))
        # UR5e arm demo alone is several MB uncompressed
        self.assertGreater(len(full) - len(slim), 2_000_000)

    def test_demos_false_much_smaller_than_true_for_custom_source(self):
        slim = show_html(self.json_path, demos=False)
        full = show_html(self.json_path, demos=True)
        self.assertIn("const armDemo=null;", html_lib.unescape(_extract_srcdoc(slim)))
        self.assertNotIn("const armDemo=null;", html_lib.unescape(_extract_srcdoc(full)))
        self.assertGreater(len(full) - len(slim), 5_000_000)

    def test_srcdoc_escaping_blocks_breakout(self):
        payload = '</script><script>alert(1)</script> "double" \'single\' & amp'
        a, b = _make_pair(name_a=payload, name_b="Safe B", signal=payload, action="Act")
        ep = episode(a, b, dt=0.05, seed=1, task=payload)
        iframe = show_html(ep, demos=False)

        # Exactly one iframe element and no raw breakout tags outside/inside srcdoc attribute
        self.assertEqual(iframe.count("<iframe"), 1)
        self.assertEqual(iframe.count("</iframe>"), 1)
        self.assertNotIn("</script>", iframe)
        self.assertNotIn("<script>alert(1)</script>", iframe)

        raw_srcdoc = _extract_srcdoc(iframe)
        # No raw special HTML attribute characters left unescaped in srcdoc value
        self.assertNotIn('"', raw_srcdoc)
        self.assertNotIn("'", raw_srcdoc)
        self.assertNotIn("<", raw_srcdoc)
        self.assertNotIn(">", raw_srcdoc)
        self.assertNotIn("alert(1)</script>", raw_srcdoc)

        decoded = html_lib.unescape(raw_srcdoc)
        self.assertNotIn("</script><script>alert(1)</script>", decoded)
        self.assertIn("\\u003c/script>", decoded)

    def test_show_without_ipython_installed(self):
        real_import = builtins.__import__

        def block_ipython(name, *args, **kwargs):
            if name == "IPython" or name.startswith("IPython."):
                raise ImportError("No module named 'IPython'")
            return real_import(name, *args, **kwargs)

        with mock.patch.dict(sys.modules, {"IPython": None, "IPython.display": None}):
            with mock.patch("builtins.__import__", side_effect=block_ipython):
                result = show((self.run_a, self.run_b, 0.02), height=500, demos=False)

        self.assertIsInstance(result, ViewerDisplay)
        html_out = result._repr_html_()
        self.assertEqual(html_out, result.__html__())
        self.assertEqual(html_out, str(result))
        self.assertIn('height="500"', html_out)
        self.assertIn("ViewerDisplay(", repr(result))
        _extract_srcdoc(html_out)

    def test_show_with_inactive_ipython_returns_display_wrapper(self):
        displayed = []
        fake_ipython = types.ModuleType("IPython")
        fake_ipython.get_ipython = lambda: None
        fake_display = types.ModuleType("IPython.display")
        fake_display.HTML = lambda s: ("HTML", s)
        fake_display.display = lambda obj: displayed.append(obj)

        with mock.patch.dict(
            sys.modules,
            {"IPython": fake_ipython, "IPython.display": fake_display},
        ):
            result = show(self.ep, demos=False)

        self.assertEqual(displayed, [])
        self.assertIsInstance(result, ViewerDisplay)
        _extract_srcdoc(result._repr_html_())

    def test_show_with_active_ipython_displays_once_and_returns_none(self):
        displayed = []
        fake_ipython = types.ModuleType("IPython")
        fake_ipython.get_ipython = lambda: object()
        fake_display = types.ModuleType("IPython.display")
        fake_display.HTML = lambda s: ("HTML", s)
        fake_display.display = lambda obj: displayed.append(obj)

        with mock.patch.dict(
            sys.modules,
            {"IPython": fake_ipython, "IPython.display": fake_display},
        ):
            result = show(self.ep, height=600, demos=False)

        self.assertIsNone(result)
        self.assertEqual(len(displayed), 1)
        tag, iframe = displayed[0]
        self.assertEqual(tag, "HTML")
        self.assertIn('height="600"', iframe)
        _extract_srcdoc(iframe)

    def test_invalid_height(self):
        for bad in (0, -1, -720, True, False, 720.5, "720", None):
            with self.subTest(height=bad):
                with self.assertRaises(ValueError):
                    show_html(self.ep, height=bad)

    def test_invalid_demos(self):
        for bad in (0, 1, "false", None, []):
            with self.subTest(demos=bad):
                with self.assertRaises(TypeError):
                    show_html(self.ep, demos=bad)

    def test_invalid_source(self):
        single_run_ep = dict(self.ep)
        single_run_ep["runs"] = [self.ep["runs"][0]]

        with self.assertRaises(TypeError):
            show_html(123)
        with self.assertRaises(TypeError):
            show_html(self.run_a)
        with self.assertRaises(ValueError):
            show_html("")
        with self.assertRaises(ValueError):
            show_html("   ")
        with self.assertRaises(ValueError):
            show_html([])
        with self.assertRaises(TypeError):
            show_html([123])
        with self.assertRaises(ValueError):
            show_html((self.run_a, self.run_b))
        with self.assertRaises(ValueError):
            show_html((self.run_a, self.run_b, 0.02, "extra"))
        with self.assertRaises(TypeError):
            show_html(("not a run", self.run_b, 0.02))
        with self.assertRaises(ValueError):
            show_html({})
        with self.assertRaises(ValueError):
            show_html(single_run_ep)


if __name__ == "__main__":
    unittest.main()
