#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace autodub::timeline {

enum class FitStrategy : int {
    FIT_NONE = 0,       // Landed naturally
    FIT_TRANSLATE = 1,  // L1 isometric re-decode
    FIT_DURATION = 2,   // L2 phoneme duration control
    FIT_STRETCH = 3,    // L3 WSOLA / phase vocoder / PSOLA (<= 15%)
    FIT_GAP = 4,        // L4 gap borrow (steal <= 40% of adjacent silence > 120ms)
    FIT_OVERFLOW = 5    // L5 accept overflow + duck + 20ms crossfade -> needs_review
};

std::string fit_strategy_name(FitStrategy s);

struct SilenceContext {
    double lead_gap_ms{0.0};
    double trail_gap_ms{0.0};
    double borrowable_ms{0.0};
};

struct SpeechInterval {
    std::string utt_id;
    double start_sec{0.0};
    double end_sec{0.0};

    double duration_sec() const noexcept { return end_sec > start_sec ? (end_sec - start_sec) : 0.0; }
    double duration_ms() const noexcept { return duration_sec() * 1000.0; }
};

struct SegmentLockStats {
    double start_drift_ms{0.0};
    double end_drift_ms{0.0};
    bool within_40ms_bar{true};
};

SegmentLockStats evaluate_segment_lock(double src_start_sec, double src_end_sec,
                                       double dub_start_sec, double dub_end_sec,
                                       double tolerance_ms = 40.0) noexcept;

}  // namespace autodub::timeline
