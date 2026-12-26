#include "autodub/timeline/segment.hpp"

#include <cmath>

namespace autodub::timeline {

std::string fit_strategy_name(FitStrategy s) {
    switch (s) {
        case FitStrategy::FIT_NONE:
            return "FIT_NONE";
        case FitStrategy::FIT_TRANSLATE:
            return "FIT_TRANSLATE";
        case FitStrategy::FIT_DURATION:
            return "FIT_DURATION";
        case FitStrategy::FIT_STRETCH:
            return "FIT_STRETCH";
        case FitStrategy::FIT_GAP:
            return "FIT_GAP";
        case FitStrategy::FIT_OVERFLOW:
            return "FIT_OVERFLOW";
    }
    return "FIT_NONE";
}

SegmentLockStats evaluate_segment_lock(double src_start_sec, double src_end_sec,
                                       double dub_start_sec, double dub_end_sec,
                                       double tolerance_ms) noexcept {
    SegmentLockStats stats;
    stats.start_drift_ms = (dub_start_sec - src_start_sec) * 1000.0;
    stats.end_drift_ms = (dub_end_sec - src_end_sec) * 1000.0;
    stats.within_40ms_bar = (std::abs(stats.start_drift_ms) <= tolerance_ms + 1e-3) &&
                            (std::abs(stats.end_drift_ms) <= tolerance_ms + 1e-3);
    return stats;
}

}  // namespace autodub::timeline
