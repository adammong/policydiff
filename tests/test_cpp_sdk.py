"""Unit tests for the C++17 single-header streaming SDK (sdk/cpp/policydiff.hpp)."""

import base64
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import textwrap
import unittest

from policydiff import artifacts, recorder

ROOT = Path(__file__).resolve().parents[1]
SDK_DIR = ROOT / "sdk" / "cpp"
HEADER = SDK_DIR / "policydiff.hpp"
EXAMPLE = SDK_DIR / "example.cpp"
SCHEMA_PATH = ROOT / "docs" / "format.schema.json"
HAS_JSONSCHEMA = importlib.util.find_spec("jsonschema") is not None


def _find_cxx():
    for candidate in ("clang++", "g++"):
        path = shutil.which(candidate)
        if path:
            return path
    return None


def _has_zlib(cxx):
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "probe.cpp"
        out = Path(tmp) / "probe"
        src.write_text("#include <zlib.h>\nint main(){return zlibVersion()?0:1;}\n", encoding="utf8")
        proc = subprocess.run(
            [cxx, "-std=c++17", str(src), "-lz", "-o", str(out)],
            capture_output=True,
            text=True,
        )
        return proc.returncode == 0


def _validate_schema(data):
    if not HAS_JSONSCHEMA:
        return
    import jsonschema

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf8"))
    jsonschema.Draft202012Validator(schema).validate(data)


CPP_TEST_SOURCE = textwrap.dedent(
    r"""
    #include "policydiff.hpp"

    #include <array>
    #include <atomic>
    #include <cassert>
    #include <cmath>
    #include <cstddef>
    #include <cstdint>
    #include <cstdlib>
    #include <cstdio>
    #include <iostream>
    #include <limits>
    #include <new>
    #include <string>
    #include <string_view>
    #include <vector>

    namespace {
    std::atomic<bool> g_count_allocs{false};
    std::atomic<std::size_t> g_alloc_count{0};
    }  // namespace

    void* operator new(std::size_t size) {
        if (g_count_allocs.load(std::memory_order_relaxed)) {
            g_alloc_count.fetch_add(1, std::memory_order_relaxed);
        }
        if (size == 0) size = 1;
        void* p = std::malloc(size);
        if (!p) throw std::bad_alloc();
        return p;
    }

    void* operator new(std::size_t size, const std::nothrow_t&) noexcept {
        if (g_count_allocs.load(std::memory_order_relaxed)) {
            g_alloc_count.fetch_add(1, std::memory_order_relaxed);
        }
        if (size == 0) size = 1;
        return std::malloc(size);
    }

    void operator delete(void* p) noexcept { std::free(p); }
    void operator delete(void* p, std::size_t) noexcept { std::free(p); }
    void operator delete(void* p, const std::nothrow_t&) noexcept { std::free(p); }

    static void require(bool cond, const char* msg) {
        if (!cond) {
            std::cerr << "FAIL: " << msg << "\n";
            std::exit(1);
        }
    }

    int main(int argc, char** argv) {
        require(argc == 2, "expected output directory argument");
        const std::string dir = argv[1];

        // Compile-time noexcept contract on log().
        {
            policydiff::StreamingRun dummy(dir + "/dummy.pdrec.jsonl");
            std::vector<policydiff::Field> sv{{"a", 0.0}};
            std::vector<policydiff::Field> av{{"b", 0.0}};
            static_assert(noexcept(dummy.log(sv, av, 0.0)), "vector log must be noexcept");
            static_assert(noexcept(dummy.log(sv.data(), sv.size(), av.data(), av.size(), 0.0)),
                          "pointer log must be noexcept");
            (void)dummy.close({}, false);
            std::remove((dir + "/dummy.pdrec.jsonl").c_str());
        }

        // 1. Zero-allocation hot path with set_schema + reserve + JPEG.
        {
            policydiff::Options opts;
            opts.task = "ZeroAlloc";
            opts.seed = 7;
            opts.dt = 0.02;
            opts.name = "RT";
            opts.source = "C++";
            opts.flush_interval = 5;
            opts.max_jpeg_bytes = 64;

            policydiff::StreamingRun run(dir + "/zero_alloc_jpeg.pdrec.jsonl", opts);
            require(run.is_open(), "open zero_alloc_jpeg");
            require(run.set_schema({"j1 (rad)", "j2 (rad)"}, {"m1 (Nm)"}), "set_schema");
            require(run.reserve(4096, 64), "reserve");

            const std::array<std::uint8_t, 5> jpg1 = {'h', 'e', 'l', 'l', 'o'};
            const std::array<std::uint8_t, 3> jpg2 = {'f', 'o', 'o'};
            const std::array<std::uint8_t, 2> jpg3 = {'f', 'o'};
            const std::array<std::uint8_t, 1> jpg4 = {'f'};

            g_alloc_count.store(0, std::memory_order_relaxed);
            g_count_allocs.store(true, std::memory_order_relaxed);
            for (int i = 0; i < 16; ++i) {
                const std::uint8_t* ptr = nullptr;
                std::size_t sz = 0;
                if (i == 0) { ptr = jpg1.data(); sz = jpg1.size(); }
                else if (i == 1) { ptr = jpg2.data(); sz = jpg2.size(); }
                else if (i == 2) { ptr = jpg3.data(); sz = jpg3.size(); }
                else if (i == 3) { ptr = jpg4.data(); sz = jpg4.size(); }
                const bool ok = run.log(
                    {{"j1 (rad)", 0.1 * i}, {"j2 (rad)", -0.05 * i}},
                    {{"m1 (Nm)", 0.2 * i}},
                    (i == 0) ? -0.0 : 0.25,
                    ptr,
                    sz,
                    0.02 * i);
                require(ok, run.last_error());
            }
            g_count_allocs.store(false, std::memory_order_relaxed);
            require(g_alloc_count.load() == 0, "expected 0 hot-path allocs with set_schema+JPEG");
            require(run.close("Done"), "close zero_alloc_jpeg");
        }

        // 2. Zero-allocation hot path AFTER first-frame warm-up (no set_schema).
        {
            policydiff::Options opts;
            opts.task = "Warmup";
            opts.seed = 1;
            opts.dt = 0.01;
            opts.name = "A";
            opts.source = "Sim";
            opts.has_rewards = false;
            opts.flush_interval = 0;  // buffer until explicit flush/close

            policydiff::StreamingRun run(dir + "/warmup.pdrec.jsonl", opts);
            require(run.is_open(), "open warmup");
            require(run.log({{"s0", 0.0}}, {{"a0", 1.0}}, 0.0), "warmup frame 0");
            require(run.has_schema(), "schema locked after frame 0");

            g_alloc_count.store(0, std::memory_order_relaxed);
            g_count_allocs.store(true, std::memory_order_relaxed);
            for (int i = 1; i <= 10; ++i) {
                require(run.log({{"s0", 0.1 * i}}, {{"a0", 1.0 - 0.05 * i}}, 0.0),
                        run.last_error());
            }
            g_count_allocs.store(false, std::memory_order_relaxed);
            require(g_alloc_count.load() == 0, "expected 0 hot-path allocs after frame 0");
            require(run.flush(), "explicit flush");
            require(run.close({}, false), "close without summary");
        }

        // 3. Validation errors: schema mismatch, NaN/Inf, inconsistent timestamp, bad inputs.
        {
            policydiff::Options opts;
            opts.task = "Escape \"test\" \\ line\n\t\x07 \xcf\x80";
            opts.seed = 99;
            opts.dt = 0.05;
            opts.name = "Policy \"A\"";
            opts.source = "Lab\\Rig";
            opts.outcome = "OK";

            policydiff::StreamingRun run(dir + "/validation.pdrec.jsonl", opts);
            require(run.is_open(), "open validation");

            // Bad frame 0 must NOT lock schema or write header.
            require(!run.log({{"", 1.0}}, {{"a", 1.0}}, 0.0), "reject empty state name");
            require(!run.log({{"s", 1.0}, {"s", 2.0}}, {{"a", 1.0}}, 0.0), "reject dup state name");
            require(!run.log({{"s", std::numeric_limits<double>::quiet_NaN()}}, {{"a", 1.0}}, 0.0),
                    "reject NaN in state on frame 0");
            require(!run.has_schema(), "schema must remain unlocked after failed frame 0");

            // Overlapping state and action signal name is allowed per spec.
            require(run.log({{"joint", 0.0}, {"vel", 0.1}}, {{"joint", 0.5}}, 1.0, nullptr, 0, 0.0),
                    "valid frame 0");
            require(!run.log({{"vel", 0.1}, {"joint", 0.0}}, {{"joint", 0.5}}, 1.0, nullptr, 0, 0.05),
                    "reject reordered state");
            require(!run.log({{"joint", 0.0}}, {{"joint", 0.5}}, 1.0, nullptr, 0, 0.05),
                    "reject missing signal");
            require(!run.log({{"joint", 0.0}, {"vel", 0.1}}, {{"other", 0.5}}, 1.0, nullptr, 0, 0.05),
                    "reject renamed action");
            require(!run.log({{"joint", 0.0}, {"vel", 0.1}}, {{"joint", 0.5}},
                             std::numeric_limits<double>::infinity(), nullptr, 0, 0.05),
                    "reject +Inf reward");
            require(!run.log({{"joint", 0.0}, {"vel", 0.1}},
                             {{"joint", -std::numeric_limits<double>::infinity()}},
                             1.0, nullptr, 0, 0.05),
                    "reject -Inf action");
            require(!run.log({{"joint", 0.0}, {"vel", 0.1}}, {{"joint", 0.5}}, 1.0,
                             nullptr, 0, std::nullopt),
                    "reject missing timestamp");
            require(!run.log({{"joint", 0.0}, {"vel", 0.1}}, {{"joint", 0.5}}, 1.0,
                             nullptr, 10, 0.05),
                    "reject null jpeg with nonzero size");
            require(!run.log({{"joint", 0.0}, {"vel", 0.1}}, {{"joint", 0.5}}, 1.0,
                             nullptr, 0, std::numeric_limits<double>::quiet_NaN()),
                    "reject NaN timestamp");

            // Valid frame 1 still succeeds cleanly!
            require(run.log({{"joint", 0.2}, {"vel", 0.3}}, {{"joint", 0.4}}, 2.0, nullptr, 0, 0.05),
                    "valid frame 1 after rejections");
            require(run.frame_count() == 2, "frame_count must remain 2");
            require(std::fabs(run.score() - 3.0) < 1e-12, "score must equal 3.0");
            require(run.close("Escaped \"outcome\"\n"), "close validation");
        }

        // 4. Reject invalid extension and invalid dt.
        {
            policydiff::StreamingRun bad_ext(dir + "/bad.json");
            require(!bad_ext.is_open() && bad_ext.last_error()[0] != '\0', "reject .json extension");

            policydiff::Options bad_dt_opts;
            bad_dt_opts.dt = 0.0;
            policydiff::StreamingRun bad_dt(dir + "/bad_dt.pdrec.jsonl", bad_dt_opts);
            require(!bad_dt.is_open() && bad_dt.last_error()[0] != '\0', "reject dt=0");
        }

        // 5. Move semantics and vector overload.
        {
            policydiff::StreamingRun a(dir + "/moved.pdrec.jsonl");
            require(a.is_open(), "open moved");
            policydiff::StreamingRun b(std::move(a));
            require(!a.is_open() && b.is_open(), "move transferred ownership");
            std::vector<policydiff::Field> s{{"q", 0.0}};
            std::vector<policydiff::Field> u{{"tau", 1.0}};
            require(b.log(s, u, 0.5), "moved frame 0");
            s[0].second = 0.2;
            u[0].second = 0.8;
            require(b.log(s, u, 0.7), "moved frame 1");
            require(b.close("Moved"), "close moved");
        }

        // 5b. Omitted rewards mark the header unscored; a later reward corrects it.
        {
            for (const bool late : {false, true}) {
                policydiff::StreamingRun run(dir + (late ? "/late_reward.pdrec.jsonl" : "/no_reward.pdrec.jsonl"));
                require(run.log({{"q", 0.0}}, {{"tau", 1.0}}), "no reward frame 0");
                policydiff::StreamingRun moved(std::move(run));
                require(late ? moved.log({{"q", 0.1}}, {{"tau", 1.0}}, 1.0)
                             : moved.log({{"q", 0.1}}, {{"tau", 1.0}}), "no reward frame 1");
                require(moved.close(), "close no reward");
            }
        }

        // 6. Gzip handling: rejected without POLICYDIFF_USE_ZLIB, zero-alloc + live flush with it.
    #ifndef POLICYDIFF_USE_ZLIB
        {
            policydiff::StreamingRun gz(dir + "/disabled.pdrec.jsonl.gz");
            require(!gz.is_open() && gz.last_error()[0] != '\0',
                    "reject .gz when POLICYDIFF_USE_ZLIB is not defined");
        }
    #else
        {
            policydiff::Options opts;
            opts.task = "GzipLive";
            opts.seed = 3;
            opts.dt = 0.02;
            opts.name = "GZ";
            opts.source = "C++";
            opts.flush_interval = 1;  // Z_SYNC_FLUSH every frame

            policydiff::StreamingRun gz(dir + "/live.pdrec.jsonl.gz", opts);
            require(gz.is_open() && gz.is_gzip(), "open gzip");
            require(gz.set_schema({"x (m)"}, {"f (N)"}), "gzip set_schema");

            g_alloc_count.store(0, std::memory_order_relaxed);
            g_count_allocs.store(true, std::memory_order_relaxed);
            for (int i = 0; i < 6; ++i) {
                require(gz.log({{"x (m)", 0.1 * i}}, {{"f (N)", 1.0 - 0.1 * i}}, 0.5,
                               nullptr, 0, 0.02 * i),
                        gz.last_error());
            }
            g_count_allocs.store(false, std::memory_order_relaxed);
            require(g_alloc_count.load() == 0, "expected 0 C++ heap allocs in gzip hot loop");
            require(gz.close("Finished"), "close gzip");
        }
    #endif

        std::cout << "ALL C++ TESTS PASSED\n";
        return 0;
    }
    """
)


@unittest.skipUnless(HEADER.is_file() and EXAMPLE.is_file(), "C++ SDK files not found")
class CppSdkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cxx = _find_cxx()
        cls.has_zlib = _has_zlib(cls.cxx) if cls.cxx else False

    def _require_cxx(self):
        if not self.cxx:
            self.skipTest("No C++ compiler (clang++ or g++) available")

    def _compile(self, src, out, extra_flags=()):
        cmd = [
            self.cxx,
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{SDK_DIR}",
            *extra_flags,
            str(src),
            "-o",
            str(out),
        ]
        # Note: -lz must follow the source file on GNU ld.
        if "-lz" in extra_flags:
            flags = [f for f in extra_flags if f != "-lz"]
            cmd = [
                self.cxx,
                "-std=c++17",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{SDK_DIR}",
                *flags,
                str(src),
                "-o",
                str(out),
                "-lz",
            ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(
            proc.returncode,
            0,
            f"Compile failed ({' '.join(cmd)}):\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}",
        )

    def test_example_and_convert_workflow(self):
        self._require_cxx()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            exe = tmp_path / "example"
            self._compile(EXAMPLE, exe, extra_flags=("-DNDEBUG",))

            baseline = tmp_path / "baseline.pdrec.jsonl"
            candidate = tmp_path / "candidate.pdrec.jsonl"
            with_jpeg = tmp_path / "with_jpeg.pdrec.jsonl"

            for args, out in (
                ([str(baseline), "baseline"], baseline),
                ([str(candidate), "candidate"], candidate),
                ([str(with_jpeg), "candidate", "--with-jpeg"], with_jpeg),
            ):
                proc = subprocess.run([str(exe), *args], capture_output=True, text=True)
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertIn("hot_path_allocs=0", proc.stdout)
                episodes = recorder.read_jsonl(out)
                artifacts.validate(episodes)
                _validate_schema(episodes)

            # Check base64 JPEG slot is valid raw base64 (no data: prefix).
            jpeg_ep = recorder.read_jsonl(with_jpeg)[0]
            img_b64 = jpeg_ep["runs"][0]["frames"][0][-1]
            self.assertIsInstance(img_b64, str)
            self.assertFalse(img_b64.startswith("data:"))
            self.assertTrue(base64.b64decode(img_b64).startswith(b"\xff\xd8\xff"))

            # Convert single-run and paired recordings.
            single_gz = tmp_path / "baseline.json.gz"
            pair_gz = tmp_path / "pair.json.gz"
            recorder.convert_jsonl(baseline, single_gz)
            recorder.convert_jsonl([baseline, candidate], pair_gz)
            for converted in (single_gz, pair_gz):
                loaded = artifacts.read_json(converted)
                artifacts.validate(loaded)
                _validate_schema(loaded)
            self.assertEqual(len(artifacts.read_json(pair_gz)[0]["runs"]), 2)

    def test_unit_suite_zero_alloc_validation_and_escaping(self):
        self._require_cxx()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "cpp_sdk_tests.cpp"
            exe = tmp_path / "cpp_sdk_tests"
            src.write_text(CPP_TEST_SOURCE, encoding="utf8")
            self._compile(src, exe, extra_flags=("-DNDEBUG",))

            proc = subprocess.run([str(exe), str(tmp_path)], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

            # Zero-alloc with JPEG: check exact base64 round-trip.
            z_ep = recorder.read_jsonl(tmp_path / "zero_alloc_jpeg.pdrec.jsonl")
            artifacts.validate(z_ep)
            _validate_schema(z_ep)
            frames = z_ep[0]["runs"][0]["frames"]
            self.assertEqual(len(frames), 16)
            self.assertEqual(base64.b64decode(frames[0][-1]), b"hello")
            self.assertEqual(base64.b64decode(frames[1][-1]), b"foo")
            self.assertEqual(base64.b64decode(frames[2][-1]), b"fo")
            self.assertEqual(base64.b64decode(frames[3][-1]), b"f")
            self.assertIsNone(frames[4][-1])
            self.assertEqual(z_ep[0]["runs"][0]["outcome"], "Done")

            no_reward = recorder.read_jsonl(tmp_path / "no_reward.pdrec.jsonl")[0]["runs"][0]
            self.assertIs(no_reward["has_rewards"], False)
            late = recorder.read_jsonl(tmp_path / "late_reward.pdrec.jsonl")[0]["runs"][0]
            self.assertNotIn("has_rewards", late)
            self.assertEqual(late["score"], 1.0)

            # Warm-up without summary: readable, computed score, has_rewards preserved in raw header.
            raw_warmup = (tmp_path / "warmup.pdrec.jsonl").read_text(encoding="utf8").splitlines()
            self.assertFalse(raw_warmup[-1].startswith('{"type":"summary"'))
            self.assertIs(json.loads(raw_warmup[0])["has_rewards"], False)
            w_ep = recorder.read_jsonl(tmp_path / "warmup.pdrec.jsonl")
            artifacts.validate(w_ep)
            _validate_schema(w_ep)
            self.assertEqual(len(w_ep[0]["runs"][0]["frames"]), 11)

            # Escaping & validation recovery.
            v_ep = recorder.read_jsonl(tmp_path / "validation.pdrec.jsonl")
            artifacts.validate(v_ep)
            _validate_schema(v_ep)
            self.assertEqual(v_ep[0]["task"], 'Escape "test" \\ line\n\t\x07 \u03c0')
            self.assertEqual(v_ep[0]["runs"][0]["name"], 'Policy "A"')
            self.assertEqual(v_ep[0]["runs"][0]["source"], "Lab\\Rig")
            self.assertEqual(v_ep[0]["runs"][0]["outcome"], 'Escaped "outcome"\n')
            self.assertEqual(v_ep[0]["signals"], [["joint", "vel"], ["joint"]])
            self.assertEqual(len(v_ep[0]["runs"][0]["frames"]), 2)
            self.assertAlmostEqual(v_ep[0]["runs"][0]["score"], 3.0)
            self.assertEqual(v_ep[0]["runs"][0]["timestamps"], [0.0, 0.05])

            # Moved writer.
            m_ep = recorder.read_jsonl(tmp_path / "moved.pdrec.jsonl")
            artifacts.validate(m_ep)
            _validate_schema(m_ep)
            self.assertEqual(m_ep[0]["runs"][0]["outcome"], "Moved")

    def test_zlib_gzip_output_and_live_sync_flush(self):
        self._require_cxx()
        if not self.has_zlib:
            self.skipTest("zlib development library not available")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "cpp_sdk_tests.cpp"
            exe = tmp_path / "cpp_sdk_tests_gz"
            src.write_text(CPP_TEST_SOURCE, encoding="utf8")
            self._compile(src, exe, extra_flags=("-DPOLICYDIFF_USE_ZLIB", "-DNDEBUG", "-lz"))

            proc = subprocess.run([str(exe), str(tmp_path)], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

            live_gz = tmp_path / "live.pdrec.jsonl.gz"
            episodes = recorder.read_jsonl(live_gz)
            artifacts.validate(episodes)
            _validate_schema(episodes)
            self.assertEqual(len(episodes[0]["runs"][0]["frames"]), 6)

            # Truncated gzip tail still recovers all complete Z_SYNC_FLUSH frames.
            raw = live_gz.read_bytes()
            truncated = tmp_path / "live_truncated.pdrec.jsonl.gz"
            truncated.write_bytes(raw[:-6])
            recovered = recorder.read_jsonl(truncated)
            artifacts.validate(recovered)
            self.assertGreaterEqual(len(recovered[0]["runs"][0]["frames"]), 2)

            # Example compiled with zlib.
            ex_gz = tmp_path / "example_gz"
            self._compile(EXAMPLE, ex_gz, extra_flags=("-DPOLICYDIFF_USE_ZLIB", "-lz"))
            out_gz = tmp_path / "example.pdrec.jsonl.gz"
            proc = subprocess.run(
                [str(ex_gz), str(out_gz), "candidate", "--with-jpeg"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertIn("gzip=on", proc.stdout)
            self.assertIn("hot_path_allocs=0", proc.stdout)
            ex_ep = recorder.read_jsonl(out_gz)
            artifacts.validate(ex_ep)
            _validate_schema(ex_ep)


if __name__ == "__main__":
    unittest.main()
