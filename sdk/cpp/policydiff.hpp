// PolicyDiff C++17 single-header streaming logger (.pdrec.jsonl / .pdrec.jsonl.gz)
//
// Zero required external dependencies. Define POLICYDIFF_USE_ZLIB and link -lz
// to enable gzip-compressed output (.pdrec.jsonl.gz / .jsonl.gz) with
// Z_SYNC_FLUSH incremental flushing.
//
// Wire format specification: docs/format.md Section 11.
//
// Basic usage:
//   policydiff::Options opts;
//   opts.task = "Arm reach";
//   opts.seed = 0;
//   opts.dt = 0.02;
//   opts.name = "MPC";
//   opts.source = "Hardware";
//
//   policydiff::StreamingRun run("rollout.pdrec.jsonl", opts);
//   run.set_schema({"Joint 1 (rad)", "Joint 2 (rad)"},
//                  {"Motor 1 (Nm)", "Motor 2 (Nm)"});
//   run.log({{"Joint 1 (rad)", 0.0}, {"Joint 2 (rad)", 0.1}},
//           {{"Motor 1 (Nm)", 0.2}, {"Motor 2 (Nm)", -0.1}},
//           /*reward=*/0.5);
//   run.close("Time limit");

#ifndef POLICYDIFF_HPP
#define POLICYDIFF_HPP

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <new>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#ifdef POLICYDIFF_USE_ZLIB
#include <zlib.h>
#endif

namespace policydiff {

inline constexpr int kFormatVersion = 1;

// Ordered (signal_name, value) pair mirroring Python dict insertion order.
using Field = std::pair<std::string_view, double>;

// A frame reward that may be missing. Converts from double. Unlike
// std::optional<double>, the conversion is noexcept on every standard library.
struct Reward {
    double value = 0.0;
    bool measured = false;
    constexpr Reward() noexcept = default;
    constexpr Reward(double v) noexcept : value(v), measured(true) {}
};

struct Options {
    std::string task = "Robot";
    std::int64_t seed = 0;
    double dt = 0.02;
    std::string name = "Controller";
    std::string source = "Hardware";
    std::string outcome = "Recorded";
    // Optional hint matching Section 11.1 `has_rewards` (nullopt infers it from
    // whether log() is given rewards).
    std::optional<bool> has_rewards = std::nullopt;
    // Flush after this many frames (1 = flush every frame, 0 = flush only when
    // the I/O buffer fills or on explicit flush()/close()).
    std::size_t flush_interval = 1;
    // Pre-allocated I/O buffer size in bytes.
    std::size_t io_buffer_bytes = 64 * 1024;
    // Pre-allocated single-line formatting buffer size in bytes.
    std::size_t line_buffer_bytes = 4 * 1024;
    // Optional worst-case raw JPEG payload size (bytes) to pre-reserve so
    // base64-encoded image frames also avoid heap allocation on the hot path.
    std::size_t max_jpeg_bytes = 0;
    // Force gzip compression on/off; nullopt auto-detects a trailing ".gz".
    std::optional<bool> use_gzip = std::nullopt;
};

namespace detail {

inline bool ascii_ends_with_ci(std::string_view s, std::string_view suffix) noexcept {
    if (s.size() < suffix.size()) {
        return false;
    }
    const std::size_t offset = s.size() - suffix.size();
    for (std::size_t i = 0; i < suffix.size(); ++i) {
        const unsigned char a = static_cast<unsigned char>(s[offset + i]);
        const unsigned char b = static_cast<unsigned char>(suffix[i]);
        if (std::tolower(a) != std::tolower(b)) {
            return false;
        }
    }
    return true;
}

inline bool is_jsonl_path(std::string_view path) noexcept {
    return ascii_ends_with_ci(path, ".pdrec.jsonl") ||
           ascii_ends_with_ci(path, ".pdrec.jsonl.gz") ||
           ascii_ends_with_ci(path, ".jsonl") ||
           ascii_ends_with_ci(path, ".jsonl.gz");
}

inline bool is_gzip_path(std::string_view path) noexcept {
    return ascii_ends_with_ci(path, ".gz");
}

inline std::size_t base64_encoded_size(std::size_t input_bytes) noexcept {
    return ((input_bytes + 2) / 3) * 4;
}

inline bool has_unique_nonempty_names(const std::string_view* names,
                                      std::size_t count) noexcept {
    if (names == nullptr || count == 0) {
        return false;
    }
    for (std::size_t i = 0; i < count; ++i) {
        if (names[i].empty()) {
            return false;
        }
        for (std::size_t j = 0; j < i; ++j) {
            if (names[j] == names[i]) {
                return false;
            }
        }
    }
    return true;
}

inline bool has_unique_nonempty_field_names(const Field* fields,
                                            std::size_t count) noexcept {
    if (fields == nullptr || count == 0) {
        return false;
    }
    for (std::size_t i = 0; i < count; ++i) {
        if (fields[i].first.empty()) {
            return false;
        }
        for (std::size_t j = 0; j < i; ++j) {
            if (fields[j].first == fields[i].first) {
                return false;
            }
        }
    }
    return true;
}

// Simple non-throwing owning byte buffer backed by nothrow new[].
struct ByteBuffer {
    char* data = nullptr;
    std::size_t size = 0;
    std::size_t capacity = 0;

    ByteBuffer() noexcept = default;
    ~ByteBuffer() noexcept { delete[] data; }

    ByteBuffer(const ByteBuffer&) = delete;
    ByteBuffer& operator=(const ByteBuffer&) = delete;

    ByteBuffer(ByteBuffer&& other) noexcept
        : data(other.data), size(other.size), capacity(other.capacity) {
        other.data = nullptr;
        other.size = 0;
        other.capacity = 0;
    }

    ByteBuffer& operator=(ByteBuffer&& other) noexcept {
        if (this != &other) {
            delete[] data;
            data = other.data;
            size = other.size;
            capacity = other.capacity;
            other.data = nullptr;
            other.size = 0;
            other.capacity = 0;
        }
        return *this;
    }

    void clear() noexcept { size = 0; }

    bool reserve(std::size_t required) noexcept {
        if (required <= capacity) {
            return true;
        }
        std::size_t next_cap = capacity == 0 ? required : capacity;
        while (next_cap < required) {
            if (next_cap > (static_cast<std::size_t>(-1) / 2)) {
                next_cap = required;
                break;
            }
            next_cap *= 2;
        }
        char* next = new (std::nothrow) char[next_cap];
        if (next == nullptr) {
            return false;
        }
        if (size > 0 && data != nullptr) {
            std::memcpy(next, data, size);
        }
        delete[] data;
        data = next;
        capacity = next_cap;
        return true;
    }

    bool append_bytes(const char* src, std::size_t len) noexcept {
        if (len == 0) {
            return true;
        }
        if (size > static_cast<std::size_t>(-1) - len) {
            return false;
        }
        if (!reserve(size + len)) {
            return false;
        }
        std::memcpy(data + size, src, len);
        size += len;
        return true;
    }

    bool append_char(char c) noexcept {
        if (size >= capacity && !reserve(size + 1)) {
            return false;
        }
        data[size++] = c;
        return true;
    }

    bool append_sv(std::string_view sv) noexcept {
        return append_bytes(sv.data(), sv.size());
    }

    bool append_json_string(std::string_view sv) noexcept {
        static constexpr char kHex[] = "0123456789abcdef";
        if (!append_char('"')) {
            return false;
        }
        for (char raw : sv) {
            const unsigned char c = static_cast<unsigned char>(raw);
            switch (c) {
                case '"':
                    if (!append_bytes("\\\"", 2)) return false;
                    break;
                case '\\':
                    if (!append_bytes("\\\\", 2)) return false;
                    break;
                case '\b':
                    if (!append_bytes("\\b", 2)) return false;
                    break;
                case '\f':
                    if (!append_bytes("\\f", 2)) return false;
                    break;
                case '\n':
                    if (!append_bytes("\\n", 2)) return false;
                    break;
                case '\r':
                    if (!append_bytes("\\r", 2)) return false;
                    break;
                case '\t':
                    if (!append_bytes("\\t", 2)) return false;
                    break;
                default:
                    if (c < 0x20) {
                        const char esc[6] = {
                            '\\', 'u', '0', '0',
                            kHex[(c >> 4) & 0x0F],
                            kHex[c & 0x0F],
                        };
                        if (!append_bytes(esc, 6)) return false;
                    } else {
                        if (!append_char(raw)) return false;
                    }
                    break;
            }
        }
        return append_char('"');
    }

    bool append_int64(std::int64_t value) noexcept {
        char tmp[32];
        const auto res = std::to_chars(tmp, tmp + sizeof(tmp), value);
        if (res.ec != std::errc()) {
            return false;
        }
        return append_bytes(tmp, static_cast<std::size_t>(res.ptr - tmp));
    }

    bool append_uint64(std::uint64_t value) noexcept {
        char tmp[32];
        const auto res = std::to_chars(tmp, tmp + sizeof(tmp), value);
        if (res.ec != std::errc()) {
            return false;
        }
        return append_bytes(tmp, static_cast<std::size_t>(res.ptr - tmp));
    }

    bool append_double(double value) noexcept {
        if (!std::isfinite(value)) {
            return false;
        }
        if (value == 0.0) {
            value = 0.0;  // normalize -0.0 to 0
        }
        char tmp[64];
#if defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L && \
    (!defined(__APPLE__) ||                                         \
     (defined(__ENVIRONMENT_MAC_OS_X_VERSION_MIN_REQUIRED__) &&     \
      __ENVIRONMENT_MAC_OS_X_VERSION_MIN_REQUIRED__ >= 130300))
        const auto res =
            std::to_chars(tmp, tmp + sizeof(tmp), value, std::chars_format::general);
        if (res.ec != std::errc()) {
            return false;
        }
        return append_bytes(tmp, static_cast<std::size_t>(res.ptr - tmp));
#else
        const int n = std::snprintf(tmp, sizeof(tmp), "%.17g", value);
        if (n <= 0 || static_cast<std::size_t>(n) >= sizeof(tmp)) {
            return false;
        }
        for (int i = 0; i < n; ++i) {
            if (tmp[i] == ',') {
                tmp[i] = '.';
            }
        }
        return append_bytes(tmp, static_cast<std::size_t>(n));
#endif
    }

    bool append_base64_json_string(const std::uint8_t* src,
                                   std::size_t len) noexcept {
        static constexpr char kTable[] =
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        const std::size_t enc_len = base64_encoded_size(len);
        if (enc_len > static_cast<std::size_t>(-1) - 2 ||
            size > static_cast<std::size_t>(-1) - (enc_len + 2)) {
            return false;
        }
        if (!reserve(size + enc_len + 2)) {
            return false;
        }
        char* out = data + size;
        *out++ = '"';
        std::size_t i = 0;
        while (i + 3 <= len) {
            const std::uint32_t n = (static_cast<std::uint32_t>(src[i]) << 16) |
                                    (static_cast<std::uint32_t>(src[i + 1]) << 8) |
                                    static_cast<std::uint32_t>(src[i + 2]);
            *out++ = kTable[(n >> 18) & 0x3F];
            *out++ = kTable[(n >> 12) & 0x3F];
            *out++ = kTable[(n >> 6) & 0x3F];
            *out++ = kTable[n & 0x3F];
            i += 3;
        }
        const std::size_t rem = len - i;
        if (rem == 1) {
            const std::uint32_t n = static_cast<std::uint32_t>(src[i]) << 16;
            *out++ = kTable[(n >> 18) & 0x3F];
            *out++ = kTable[(n >> 12) & 0x3F];
            *out++ = '=';
            *out++ = '=';
        } else if (rem == 2) {
            const std::uint32_t n = (static_cast<std::uint32_t>(src[i]) << 16) |
                                    (static_cast<std::uint32_t>(src[i + 1]) << 8);
            *out++ = kTable[(n >> 18) & 0x3F];
            *out++ = kTable[(n >> 12) & 0x3F];
            *out++ = kTable[(n >> 6) & 0x3F];
            *out++ = '=';
        }
        *out++ = '"';
        size = static_cast<std::size_t>(out - data);
        return true;
    }
};

}  // namespace detail

class StreamingRun {
public:
    explicit StreamingRun(std::string_view path, Options options = {}) noexcept
        : options_(std::move(options)) {
        open_internal(path);
    }

    ~StreamingRun() noexcept { (void)close(); }

    StreamingRun(const StreamingRun&) = delete;
    StreamingRun& operator=(const StreamingRun&) = delete;

    StreamingRun(StreamingRun&& other) noexcept
        : options_(std::move(other.options_)),
          fp_(other.fp_),
          use_gzip_(other.use_gzip_),
          closed_(other.closed_),
          header_written_(other.header_written_),
          header_unscored_(other.header_unscored_),
          reward_logged_(other.reward_logged_),
          schema_locked_(other.schema_locked_),
          io_failed_(other.io_failed_),
          ts_mode_(other.ts_mode_),
          frame_count_(other.frame_count_),
          frames_since_flush_(other.frames_since_flush_),
          score_(other.score_),
          state_names_(std::move(other.state_names_)),
          action_names_(std::move(other.action_names_)),
          line_buf_(std::move(other.line_buf_)),
          io_buf_(std::move(other.io_buf_)),
          last_error_(other.last_error_)
#ifdef POLICYDIFF_USE_ZLIB
          ,
          zstream_(other.zstream_),
          gz_initialized_(other.gz_initialized_),
          gz_out_buf_(std::move(other.gz_out_buf_))
#endif
    {
        other.fp_ = nullptr;
        other.closed_ = true;
        other.header_written_ = false;
        other.last_error_ = "";
#ifdef POLICYDIFF_USE_ZLIB
        other.gz_initialized_ = false;
        std::memset(&other.zstream_, 0, sizeof(other.zstream_));
#endif
    }

    StreamingRun& operator=(StreamingRun&& other) noexcept {
        if (this != &other) {
            (void)close();
            options_ = std::move(other.options_);
            fp_ = other.fp_;
            use_gzip_ = other.use_gzip_;
            closed_ = other.closed_;
            header_written_ = other.header_written_;
            header_unscored_ = other.header_unscored_;
            reward_logged_ = other.reward_logged_;
            schema_locked_ = other.schema_locked_;
            io_failed_ = other.io_failed_;
            ts_mode_ = other.ts_mode_;
            frame_count_ = other.frame_count_;
            frames_since_flush_ = other.frames_since_flush_;
            score_ = other.score_;
            state_names_ = std::move(other.state_names_);
            action_names_ = std::move(other.action_names_);
            line_buf_ = std::move(other.line_buf_);
            io_buf_ = std::move(other.io_buf_);
            last_error_ = other.last_error_;
#ifdef POLICYDIFF_USE_ZLIB
            zstream_ = other.zstream_;
            gz_initialized_ = other.gz_initialized_;
            gz_out_buf_ = std::move(other.gz_out_buf_);
            other.gz_initialized_ = false;
            std::memset(&other.zstream_, 0, sizeof(other.zstream_));
#endif
            other.fp_ = nullptr;
            other.closed_ = true;
            other.header_written_ = false;
            other.last_error_ = "";
        }
        return *this;
    }

    bool is_open() const noexcept { return fp_ != nullptr && !closed_; }
    bool ok() const noexcept { return last_error_[0] == '\0' && !io_failed_; }
    const char* last_error() const noexcept { return last_error_; }
    std::size_t frame_count() const noexcept { return frame_count_; }
    double score() const noexcept { return score_; }
    bool has_schema() const noexcept { return schema_locked_; }
    bool is_gzip() const noexcept { return use_gzip_; }

    // Pre-allocate line formatting buffer (and optional worst-case JPEG base64
    // space) during warm-up so hot-path log() performs zero heap allocations.
    bool reserve(std::size_t line_buffer_bytes,
                 std::size_t max_jpeg_bytes = 0) noexcept {
        std::size_t required = line_buffer_bytes;
        if (max_jpeg_bytes > 0) {
            const std::size_t b64 = detail::base64_encoded_size(max_jpeg_bytes);
            const std::size_t overhead = 256;
            if (b64 > static_cast<std::size_t>(-1) - overhead) {
                return fail("Requested JPEG reserve size overflows");
            }
            required = std::max(required, b64 + overhead);
        }
        if (!line_buf_.reserve(required)) {
            return fail("Out of memory reserving line buffer");
        }
        return true;
    }

    // Lock the signal schema and emit the header line during warm-up so even
    // the very first log() call performs zero heap allocations.
    bool set_schema(const std::string_view* state_names,
                    std::size_t state_count,
                    const std::string_view* action_names,
                    std::size_t action_count) noexcept {
        if (!is_open()) {
            return fail("StreamingRun is not open");
        }
        if (io_failed_) {
            return fail("StreamingRun previously encountered an I/O error");
        }
        if (schema_locked_) {
            if (!matches_names(state_names_, state_names, state_count) ||
                !matches_names(action_names_, action_names, action_count)) {
                return fail("Signal schema does not match previously locked schema");
            }
            last_error_ = "";
            return true;
        }
        if (!detail::has_unique_nonempty_names(state_names, state_count) ||
            !detail::has_unique_nonempty_names(action_names, action_count)) {
            return fail("State and action signal names must be non-empty and unique");
        }
        if (!store_schema_names(state_names, state_count, action_names, action_count)) {
            return false;
        }
        if (!write_header()) {
            return false;
        }
        last_error_ = "";
        return true;
    }

    bool set_schema(std::initializer_list<std::string_view> state_names,
                    std::initializer_list<std::string_view> action_names) noexcept {
        return set_schema(state_names.begin(), state_names.size(),
                          action_names.begin(), action_names.size());
    }

    bool set_schema(const std::vector<std::string_view>& state_names,
                    const std::vector<std::string_view>& action_names) noexcept {
        return set_schema(state_names.data(), state_names.size(),
                          action_names.data(), action_names.size());
    }

    // Log one frame. Mirrors Python Run.log(state, action, reward, jpeg) with
    // optional frame timestamp. Omit reward (or pass {}) when it was not
    // measured, so reward checks report the run as unscored instead of
    // comparing zeros. Never throws; returns false and populates
    // last_error() on validation or I/O failure.
    bool log(const Field* state,
             std::size_t state_count,
             const Field* action,
             std::size_t action_count,
             Reward reward = {},
             const std::uint8_t* jpeg = nullptr,
             std::size_t jpeg_size = 0,
             std::optional<double> timestamp = std::nullopt) noexcept {
        if (!is_open()) {
            return fail("StreamingRun is not open");
        }
        if (io_failed_) {
            return fail("StreamingRun previously encountered an I/O error");
        }

        // Validate schema and ordering before touching output buffers.
        if (!schema_locked_) {
            if (!detail::has_unique_nonempty_field_names(state, state_count) ||
                !detail::has_unique_nonempty_field_names(action, action_count)) {
                return fail("State and action signal names must be non-empty and unique");
            }
        } else {
            if (state == nullptr || action == nullptr ||
                !matches_fields(state_names_, state, state_count) ||
                !matches_fields(action_names_, action, action_count)) {
                return fail("Signal names or order changed during the episode");
            }
        }

        if (jpeg_size > 0 && jpeg == nullptr) {
            return fail("jpeg pointer is null with non-zero jpeg_size");
        }
        if (!std::isfinite(reward.value)) {
            return fail("Reward must be a finite number");
        }
        for (std::size_t i = 0; i < state_count; ++i) {
            if (!std::isfinite(state[i].second)) {
                return fail("State signal values must be finite numbers");
            }
        }
        for (std::size_t i = 0; i < action_count; ++i) {
            if (!std::isfinite(action[i].second)) {
                return fail("Action signal values must be finite numbers");
            }
        }

        const bool has_ts = timestamp.has_value();
        if (has_ts && !std::isfinite(*timestamp)) {
            return fail("Timestamp must be a finite number");
        }
        if (ts_mode_ == TimestampMode::Present && !has_ts) {
            return fail("Missing timestamp; earlier frames included it");
        }
        if (ts_mode_ == TimestampMode::Absent && has_ts) {
            return fail("Unexpected timestamp; earlier frames omitted it");
        }

        // Build complete frame line before emitting anything so a failed
        // frame never leaves a partial record in the stream.
        line_buf_.clear();
        bool ok_fmt = line_buf_.append_sv("{\"type\":\"frame\",\"frame\":[");
        ok_fmt = ok_fmt && line_buf_.append_double(reward.value);
        for (std::size_t i = 0; ok_fmt && i < state_count; ++i) {
            ok_fmt = line_buf_.append_char(',') &&
                     line_buf_.append_double(state[i].second);
        }
        for (std::size_t i = 0; ok_fmt && i < action_count; ++i) {
            ok_fmt = line_buf_.append_char(',') &&
                     line_buf_.append_double(action[i].second);
        }
        if (ok_fmt) {
            ok_fmt = line_buf_.append_char(',');
        }
        if (ok_fmt) {
            if (jpeg != nullptr && jpeg_size > 0) {
                ok_fmt = line_buf_.append_base64_json_string(jpeg, jpeg_size);
            } else {
                ok_fmt = line_buf_.append_sv("null");
            }
        }
        if (ok_fmt) {
            ok_fmt = line_buf_.append_char(']');
        }
        if (ok_fmt && has_ts) {
            ok_fmt = line_buf_.append_sv(",\"timestamp\":") &&
                     line_buf_.append_double(*timestamp);
        }
        if (ok_fmt) {
            ok_fmt = line_buf_.append_sv("}\n");
        }
        if (!ok_fmt) {
            return fail("Failed to format frame record (out of memory)");
        }

        // Warm-up on first valid frame: lock schema and emit header record.
        if (!schema_locked_) {
            if (!store_schema_fields(state, state_count, action, action_count)) {
                return false;
            }
        }
        if (!header_written_) {
            header_unscored_ = !options_.has_rewards.has_value() && !reward.measured;
            if (!write_header()) {
                return false;
            }
        }

        if (!commit_bytes(line_buf_.data, line_buf_.size)) {
            return false;
        }
        ts_mode_ = has_ts ? TimestampMode::Present : TimestampMode::Absent;
        ++frame_count_;
        score_ += reward.value;
        reward_logged_ = reward_logged_ || reward.measured;
        ++frames_since_flush_;
        if (options_.flush_interval > 0 &&
            frames_since_flush_ >= options_.flush_interval) {
            if (!flush_locked(true)) {
                return false;
            }
        }
        last_error_ = "";
        return true;
    }

    bool log(std::initializer_list<Field> state,
             std::initializer_list<Field> action,
             Reward reward = {},
             const std::uint8_t* jpeg = nullptr,
             std::size_t jpeg_size = 0,
             std::optional<double> timestamp = std::nullopt) noexcept {
        return log(state.begin(), state.size(), action.begin(), action.size(),
                   reward, jpeg, jpeg_size, timestamp);
    }

    bool log(const std::vector<Field>& state,
             const std::vector<Field>& action,
             Reward reward = {},
             const std::uint8_t* jpeg = nullptr,
             std::size_t jpeg_size = 0,
             std::optional<double> timestamp = std::nullopt) noexcept {
        return log(state.data(), state.size(), action.data(), action.size(),
                   reward, jpeg, jpeg_size, timestamp);
    }

    // Flush buffered records to disk (and Z_SYNC_FLUSH for gzip streams).
    bool flush() noexcept {
        if (!is_open()) {
            return fail("StreamingRun is not open");
        }
        if (io_failed_) {
            return fail("StreamingRun previously encountered an I/O error");
        }
        if (!flush_locked(true)) {
            return false;
        }
        last_error_ = "";
        return true;
    }

    // Emit the optional trailing summary line, finish gzip trailer if active,
    // and close the underlying file handle. Idempotent.
    bool close(std::string_view outcome = {},
               bool write_summary = true) noexcept {
        if (closed_) {
            return !io_failed_;
        }
        if (!outcome.empty()) {
            try {
                options_.outcome.assign(outcome.data(), outcome.size());
            } catch (...) {
                io_failed_ = true;
                last_error_ = "Out of memory updating outcome";
            }
        }
        if (fp_ != nullptr && !io_failed_ && write_summary && header_written_) {
            if (!std::isfinite(score_)) {
                io_failed_ = true;
                last_error_ = "Episode score is non-finite; cannot write summary";
            } else {
                line_buf_.clear();
                bool ok_sum = line_buf_.append_sv("{\"type\":\"summary\",\"outcome\":");
                ok_sum = ok_sum && line_buf_.append_json_string(options_.outcome);
                ok_sum = ok_sum && line_buf_.append_sv(",\"score\":");
                ok_sum = ok_sum && line_buf_.append_double(score_);
                ok_sum = ok_sum && line_buf_.append_sv(",\"frames\":");
                ok_sum = ok_sum && line_buf_.append_uint64(
                                       static_cast<std::uint64_t>(frame_count_));
                if (header_unscored_ && reward_logged_) {
                    // Rewards started after the header said there were none.
                    ok_sum = ok_sum && line_buf_.append_sv(",\"has_rewards\":true");
                }
                ok_sum = ok_sum && line_buf_.append_sv("}\n");
                if (!ok_sum) {
                    io_failed_ = true;
                    last_error_ = "Failed to format summary record";
                } else {
                    (void)commit_bytes(line_buf_.data, line_buf_.size);
                }
            }
        }
        if (fp_ != nullptr && !io_failed_) {
            (void)flush_locked(false);
        }
#ifdef POLICYDIFF_USE_ZLIB
        if (gz_initialized_) {
            if (fp_ != nullptr && !io_failed_) {
                (void)finish_gzip();
            }
            deflateEnd(&zstream_);
            gz_initialized_ = false;
            std::memset(&zstream_, 0, sizeof(zstream_));
        }
#endif
        if (fp_ != nullptr) {
            if (std::fflush(fp_) != 0 && !io_failed_) {
                io_failed_ = true;
                last_error_ = "fflush failed on close";
            }
            if (std::fclose(fp_) != 0 && !io_failed_) {
                io_failed_ = true;
                last_error_ = "fclose failed";
            }
            fp_ = nullptr;
        }
        closed_ = true;
        return !io_failed_;
    }

private:
    enum class TimestampMode : unsigned char { Unset, Present, Absent };

    bool fail(const char* msg) noexcept {
        last_error_ = msg;
        return false;
    }

    bool fail_io(const char* msg) noexcept {
        io_failed_ = true;
        last_error_ = msg;
        return false;
    }

    void open_internal(std::string_view path) noexcept {
        if (!detail::is_jsonl_path(path)) {
            (void)fail("Path must end with .pdrec.jsonl, .pdrec.jsonl.gz, .jsonl, or .jsonl.gz");
            closed_ = true;
            return;
        }
        if (!std::isfinite(options_.dt) || options_.dt < 0.00001 ||
            options_.dt > 60.0) {
            (void)fail("dt must be a finite number in [1e-5, 60] seconds");
            closed_ = true;
            return;
        }
        use_gzip_ = options_.use_gzip.has_value()
                        ? *options_.use_gzip
                        : detail::is_gzip_path(path);
#ifndef POLICYDIFF_USE_ZLIB
        if (use_gzip_) {
            (void)fail("gzip output requires compiling with -DPOLICYDIFF_USE_ZLIB and linking -lz");
            closed_ = true;
            return;
        }
#endif
        const std::size_t io_cap = std::max<std::size_t>(options_.io_buffer_bytes, 4096);
        std::size_t line_cap = std::max<std::size_t>(options_.line_buffer_bytes, 1024);
        if (options_.max_jpeg_bytes > 0) {
            const std::size_t b64 = detail::base64_encoded_size(options_.max_jpeg_bytes);
            if (b64 <= static_cast<std::size_t>(-1) - 256) {
                line_cap = std::max(line_cap, b64 + 256);
            }
        }
        if (!io_buf_.reserve(io_cap) || !line_buf_.reserve(line_cap)) {
            (void)fail("Out of memory allocating recording buffers");
            closed_ = true;
            return;
        }

        std::string path_str;
        try {
            path_str.assign(path.data(), path.size());
        } catch (...) {
            (void)fail("Out of memory copying output path");
            closed_ = true;
            return;
        }

        fp_ = std::fopen(path_str.c_str(), "wb");
        if (fp_ == nullptr) {
            (void)fail("Failed to open output file for writing");
            closed_ = true;
            return;
        }
        // Disable stdio's lazy internal buffer allocation; we buffer in io_buf_.
        (void)std::setvbuf(fp_, nullptr, _IONBF, 0);

#ifdef POLICYDIFF_USE_ZLIB
        if (use_gzip_) {
            const std::size_t gz_cap = std::max<std::size_t>(io_cap, 16384);
            if (!gz_out_buf_.reserve(gz_cap)) {
                (void)fail("Out of memory allocating gzip output buffer");
                std::fclose(fp_);
                fp_ = nullptr;
                closed_ = true;
                return;
            }
            std::memset(&zstream_, 0, sizeof(zstream_));
            const int rc = deflateInit2(&zstream_, Z_DEFAULT_COMPRESSION,
                                        Z_DEFLATED, 15 + 16, 8,
                                        Z_DEFAULT_STRATEGY);
            if (rc != Z_OK) {
                (void)fail("deflateInit2 failed for gzip stream");
                std::fclose(fp_);
                fp_ = nullptr;
                closed_ = true;
                return;
            }
            gz_initialized_ = true;
        }
#endif
    }

    static bool matches_names(const std::vector<std::string>& locked,
                              const std::string_view* incoming,
                              std::size_t count) noexcept {
        if (incoming == nullptr || locked.size() != count) {
            return false;
        }
        for (std::size_t i = 0; i < count; ++i) {
            if (std::string_view(locked[i]) != incoming[i]) {
                return false;
            }
        }
        return true;
    }

    static bool matches_fields(const std::vector<std::string>& locked,
                               const Field* incoming,
                               std::size_t count) noexcept {
        if (locked.size() != count) {
            return false;
        }
        for (std::size_t i = 0; i < count; ++i) {
            if (std::string_view(locked[i]) != incoming[i].first) {
                return false;
            }
        }
        return true;
    }

    bool store_schema_names(const std::string_view* state_names,
                            std::size_t state_count,
                            const std::string_view* action_names,
                            std::size_t action_count) noexcept {
        try {
            state_names_.clear();
            state_names_.reserve(state_count);
            for (std::size_t i = 0; i < state_count; ++i) {
                state_names_.emplace_back(state_names[i].data(), state_names[i].size());
            }
            action_names_.clear();
            action_names_.reserve(action_count);
            for (std::size_t i = 0; i < action_count; ++i) {
                action_names_.emplace_back(action_names[i].data(), action_names[i].size());
            }
        } catch (...) {
            state_names_.clear();
            action_names_.clear();
            return fail("Out of memory storing signal schema");
        }
        schema_locked_ = true;
        return true;
    }

    bool store_schema_fields(const Field* state,
                             std::size_t state_count,
                             const Field* action,
                             std::size_t action_count) noexcept {
        try {
            state_names_.clear();
            state_names_.reserve(state_count);
            for (std::size_t i = 0; i < state_count; ++i) {
                state_names_.emplace_back(state[i].first.data(), state[i].first.size());
            }
            action_names_.clear();
            action_names_.reserve(action_count);
            for (std::size_t i = 0; i < action_count; ++i) {
                action_names_.emplace_back(action[i].first.data(), action[i].first.size());
            }
        } catch (...) {
            state_names_.clear();
            action_names_.clear();
            return fail("Out of memory storing signal schema");
        }
        schema_locked_ = true;
        return true;
    }

    bool write_header() noexcept {
        detail::ByteBuffer header_buf;
        if (!header_buf.reserve(512)) {
            return fail("Out of memory allocating header buffer");
        }
        bool ok_hdr = header_buf.append_sv("{\"type\":\"header\",\"format\":");
        ok_hdr = ok_hdr && header_buf.append_int64(kFormatVersion);
        ok_hdr = ok_hdr && header_buf.append_sv(",\"task\":");
        ok_hdr = ok_hdr && header_buf.append_json_string(options_.task);
        ok_hdr = ok_hdr && header_buf.append_sv(",\"seed\":");
        ok_hdr = ok_hdr && header_buf.append_int64(options_.seed);
        ok_hdr = ok_hdr && header_buf.append_sv(",\"dt\":");
        ok_hdr = ok_hdr && header_buf.append_double(options_.dt);
        ok_hdr = ok_hdr && header_buf.append_sv(",\"signals\":[[");
        for (std::size_t i = 0; ok_hdr && i < state_names_.size(); ++i) {
            if (i > 0) ok_hdr = header_buf.append_char(',');
            ok_hdr = ok_hdr && header_buf.append_json_string(state_names_[i]);
        }
        ok_hdr = ok_hdr && header_buf.append_sv("],[");
        for (std::size_t i = 0; ok_hdr && i < action_names_.size(); ++i) {
            if (i > 0) ok_hdr = header_buf.append_char(',');
            ok_hdr = ok_hdr && header_buf.append_json_string(action_names_[i]);
        }
        ok_hdr = ok_hdr && header_buf.append_sv("]],\"run\":{\"name\":");
        ok_hdr = ok_hdr && header_buf.append_json_string(options_.name);
        ok_hdr = ok_hdr && header_buf.append_sv(",\"source\":");
        ok_hdr = ok_hdr && header_buf.append_json_string(options_.source);
        ok_hdr = ok_hdr && header_buf.append_sv(",\"outcome\":");
        ok_hdr = ok_hdr && header_buf.append_json_string(options_.outcome);
        ok_hdr = ok_hdr && header_buf.append_char('}');
        if (ok_hdr && options_.has_rewards.has_value()) {
            ok_hdr = header_buf.append_sv(",\"has_rewards\":") &&
                     header_buf.append_sv(*options_.has_rewards ? "true" : "false");
        } else if (ok_hdr && header_unscored_) {
            ok_hdr = header_buf.append_sv(",\"has_rewards\":false");
        }
        ok_hdr = ok_hdr && header_buf.append_sv("}\n");
        if (!ok_hdr) {
            return fail("Failed to format header record");
        }
        if (!commit_bytes(header_buf.data, header_buf.size)) {
            return false;
        }
        header_written_ = true;
        return flush_locked(true);
    }

    bool write_raw_bytes(const char* src, std::size_t len) noexcept {
        if (len == 0) {
            return true;
        }
#ifdef POLICYDIFF_USE_ZLIB
        if (use_gzip_) {
            return deflate_bytes(src, len, Z_NO_FLUSH);
        }
#endif
        if (std::fwrite(src, 1, len, fp_) != len) {
            return fail_io("fwrite failed");
        }
        return true;
    }

    bool commit_bytes(const char* src, std::size_t len) noexcept {
        if (len == 0) {
            return true;
        }
        if (len <= io_buf_.capacity - io_buf_.size) {
            std::memcpy(io_buf_.data + io_buf_.size, src, len);
            io_buf_.size += len;
            return true;
        }
        if (io_buf_.size > 0) {
            if (!write_raw_bytes(io_buf_.data, io_buf_.size)) {
                return false;
            }
            io_buf_.clear();
        }
        if (len <= io_buf_.capacity) {
            std::memcpy(io_buf_.data, src, len);
            io_buf_.size = len;
            return true;
        }
        return write_raw_bytes(src, len);
    }

    bool flush_locked(bool sync_flush) noexcept {
        if (io_buf_.size > 0) {
            if (!write_raw_bytes(io_buf_.data, io_buf_.size)) {
                return false;
            }
            io_buf_.clear();
        }
#ifdef POLICYDIFF_USE_ZLIB
        if (use_gzip_ && sync_flush) {
            if (!deflate_bytes(nullptr, 0, Z_SYNC_FLUSH)) {
                return false;
            }
        }
#else
        (void)sync_flush;
#endif
        if (std::fflush(fp_) != 0) {
            return fail_io("fflush failed");
        }
        frames_since_flush_ = 0;
        return true;
    }

#ifdef POLICYDIFF_USE_ZLIB
    bool deflate_bytes(const char* src, std::size_t len, int flush_mode) noexcept {
        std::size_t offset = 0;
        do {
            const std::size_t remaining = len - offset;
            const uInt chunk = static_cast<uInt>(
                std::min<std::size_t>(remaining, 0x40000000U));
            zstream_.next_in = const_cast<Bytef*>(
                reinterpret_cast<const Bytef*>(src == nullptr ? "" : src + offset));
            zstream_.avail_in = chunk;
            do {
                zstream_.next_out =
                    reinterpret_cast<Bytef*>(gz_out_buf_.data);
                zstream_.avail_out = static_cast<uInt>(gz_out_buf_.capacity);
                const int rc = deflate(&zstream_,
                                       (offset + chunk == len) ? flush_mode : Z_NO_FLUSH);
                if (rc == Z_STREAM_ERROR) {
                    return fail_io("zlib deflate failed");
                }
                const std::size_t produced =
                    gz_out_buf_.capacity - static_cast<std::size_t>(zstream_.avail_out);
                if (produced > 0 &&
                    std::fwrite(gz_out_buf_.data, 1, produced, fp_) != produced) {
                    return fail_io("fwrite failed while writing gzip data");
                }
            } while (zstream_.avail_out == 0);
            offset += chunk;
        } while (offset < len);
        return true;
    }

    bool finish_gzip() noexcept {
        zstream_.next_in = nullptr;
        zstream_.avail_in = 0;
        int rc = Z_OK;
        do {
            zstream_.next_out = reinterpret_cast<Bytef*>(gz_out_buf_.data);
            zstream_.avail_out = static_cast<uInt>(gz_out_buf_.capacity);
            rc = deflate(&zstream_, Z_FINISH);
            if (rc != Z_OK && rc != Z_STREAM_END) {
                return fail_io("zlib deflate(Z_FINISH) failed");
            }
            const std::size_t produced =
                gz_out_buf_.capacity - static_cast<std::size_t>(zstream_.avail_out);
            if (produced > 0 &&
                std::fwrite(gz_out_buf_.data, 1, produced, fp_) != produced) {
                return fail_io("fwrite failed while finishing gzip stream");
            }
        } while (rc != Z_STREAM_END);
        return true;
    }
#endif

    Options options_;
    std::FILE* fp_ = nullptr;
    bool use_gzip_ = false;
    bool closed_ = false;
    bool header_written_ = false;
    bool header_unscored_ = false;
    bool reward_logged_ = false;
    bool schema_locked_ = false;
    bool io_failed_ = false;
    TimestampMode ts_mode_ = TimestampMode::Unset;
    std::size_t frame_count_ = 0;
    std::size_t frames_since_flush_ = 0;
    double score_ = 0.0;
    std::vector<std::string> state_names_;
    std::vector<std::string> action_names_;
    detail::ByteBuffer line_buf_;
    detail::ByteBuffer io_buf_;
    const char* last_error_ = "";
#ifdef POLICYDIFF_USE_ZLIB
    z_stream zstream_{};
    bool gz_initialized_ = false;
    detail::ByteBuffer gz_out_buf_;
#endif
};

}  // namespace policydiff

#endif  // POLICYDIFF_HPP
