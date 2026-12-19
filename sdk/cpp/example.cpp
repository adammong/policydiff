// Minimal runnable example for the PolicyDiff C++17 single-header SDK.
//
// Compile (zero dependencies):
//   clang++ -std=c++17 -O2 -Wall -Wextra -Werror sdk/cpp/example.cpp -o example
//
// Compile with optional gzip (.pdrec.jsonl.gz) support:
//   clang++ -std=c++17 -O2 -Wall -Wextra -Werror -DPOLICYDIFF_USE_ZLIB sdk/cpp/example.cpp -lz -o example
//
// Usage:
//   ./example [output.pdrec.jsonl[.gz]] [baseline|candidate] [--with-jpeg]

#include "policydiff.hpp"

#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <string_view>

namespace {

std::atomic<bool> g_track_allocs{false};
std::atomic<std::size_t> g_hot_allocs{0};

}  // namespace

// Override global operator new to verify zero heap allocations in the hot loop.
void* operator new(std::size_t size) {
    if (g_track_allocs.load(std::memory_order_relaxed)) {
        g_hot_allocs.fetch_add(1, std::memory_order_relaxed);
    }
    if (size == 0) {
        size = 1;
    }
    void* ptr = std::malloc(size);
    if (ptr == nullptr) {
        throw std::bad_alloc();
    }
    return ptr;
}

void* operator new(std::size_t size, const std::nothrow_t&) noexcept {
    if (g_track_allocs.load(std::memory_order_relaxed)) {
        g_hot_allocs.fetch_add(1, std::memory_order_relaxed);
    }
    if (size == 0) {
        size = 1;
    }
    return std::malloc(size);
}

void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { std::free(ptr); }
void operator delete(void* ptr, const std::nothrow_t&) noexcept { std::free(ptr); }

int main(int argc, char** argv) {
    std::string out_path = "rollout.pdrec.jsonl";
    std::string mode = "baseline";
    bool with_jpeg = false;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--with-jpeg") {
            with_jpeg = true;
        } else if (arg == "baseline" || arg == "candidate") {
            mode = std::string(arg);
        } else {
            out_path = std::string(arg);
        }
    }

    const bool is_candidate = (mode == "candidate");
    policydiff::Options opts;
    opts.task = "UR5e Reach";
    opts.seed = 42;
    opts.dt = 0.02;
    opts.name = is_candidate ? "Candidate MPC" : "Baseline PD";
    opts.source = "C++ Controller";
    opts.outcome = "Recorded";
    opts.has_rewards = true;
    opts.flush_interval = 10;
    opts.max_jpeg_bytes = with_jpeg ? 64 : 0;

    policydiff::StreamingRun run(out_path, opts);
    if (!run.is_open()) {
        std::cerr << "Failed to open " << out_path << ": " << run.last_error() << "\n";
        return 1;
    }

    // Minimal synthetic JPEG marker bytes (only used when --with-jpeg is passed).
    const std::array<std::uint8_t, 12> sample_jpeg = {
        0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x4A, 0x46, 0x49, 0x46, 0xFF, 0xD9,
    };

    // Warm-up: lock the ordered signal schema and pre-allocate buffers before
    // entering the real-time control loop.
    const std::array<std::string_view, 3> state_names = {
        "Shoulder pan (rad)",
        "Elbow flex (rad)",
        "Gripper (m)",
    };
    const std::array<std::string_view, 2> action_names = {
        "Shoulder torque (Nm)",
        "Elbow torque (Nm)",
    };
    if (!run.set_schema(state_names.data(), state_names.size(),
                        action_names.data(), action_names.size())) {
        std::cerr << "set_schema failed: " << run.last_error() << "\n";
        return 1;
    }

    constexpr int kSteps = 60;
    g_hot_allocs.store(0, std::memory_order_relaxed);
    g_track_allocs.store(true, std::memory_order_relaxed);

    for (int step = 0; step < kSteps; ++step) {
        const double t = static_cast<double>(step) * opts.dt;
        const double phase_bias = is_candidate ? 0.08 : 0.0;
        const double amp = is_candidate ? 1.05 : 1.0;

        const double shoulder = amp * std::sin(2.4 * t + phase_bias) * 0.6;
        const double elbow = amp * std::cos(1.8 * t - phase_bias) * 0.45 - 0.3;
        const double gripper = step > (is_candidate ? 28 : 34) ? 0.01 : 0.08;

        const double tau_shoulder = is_candidate
                                        ? 1.15 * std::cos(2.4 * t + phase_bias)
                                        : 1.0 * std::cos(2.4 * t);
        const double tau_elbow = is_candidate
                                     ? -0.75 * std::sin(1.8 * t - phase_bias)
                                     : -0.7 * std::sin(1.8 * t);
        const double reward =
            (is_candidate ? 1.02 : 0.95) -
            0.25 * (shoulder * shoulder + (elbow + 0.3) * (elbow + 0.3));

        const std::array<policydiff::Field, 3> state = {{
            {"Shoulder pan (rad)", shoulder},
            {"Elbow flex (rad)", elbow},
            {"Gripper (m)", gripper},
        }};
        const std::array<policydiff::Field, 2> action = {{
            {"Shoulder torque (Nm)", tau_shoulder},
            {"Elbow torque (Nm)", tau_elbow},
        }};

        const bool logged = run.log(
            state.data(),
            state.size(),
            action.data(),
            action.size(),
            reward,
            with_jpeg ? sample_jpeg.data() : nullptr,
            with_jpeg ? sample_jpeg.size() : 0,
            t);
        if (!logged) {
            g_track_allocs.store(false, std::memory_order_relaxed);
            std::cerr << "log() failed at step " << step << ": " << run.last_error() << "\n";
            return 1;
        }
    }

    g_track_allocs.store(false, std::memory_order_relaxed);
    const std::size_t hot_allocs = g_hot_allocs.load(std::memory_order_relaxed);

    if (!run.close("Time limit")) {
        std::cerr << "close() failed: " << run.last_error() << "\n";
        return 1;
    }

    std::cout << "Wrote " << out_path << " (" << run.frame_count()
              << " frames, score=" << run.score()
              << ", hot_path_allocs=" << hot_allocs
              << ", gzip=" << (run.is_gzip() ? "on" : "off") << ")\n";
    return hot_allocs == 0 ? 0 : 2;
}
