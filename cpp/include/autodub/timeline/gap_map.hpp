#pragma once

#include "autodub/timeline/segment.hpp"
#include <cstddef>
#include <vector>

namespace autodub::timeline {

struct SilenceGap {
    double start_sec{0.0};
    double end_sec{0.0};
    double consumed_from_left_ms{0.0};
    double consumed_from_right_ms{0.0};

    double duration_ms() const noexcept {
        return (end_sec > start_sec) ? ((end_sec - start_sec) * 1000.0) : 0.0;
    }

    double remaining_ms() const noexcept {
        const double rem = duration_ms() - consumed_from_left_ms - consumed_from_right_ms;
        return rem > 0.0 ? rem : 0.0;
    }
};

class GapMap {
public:
    GapMap() = default;
    GapMap(const std::vector<SpeechInterval>& speech_intervals,
           double media_duration_sec,
           double min_borrow_silence_ms = 120.0,
           double max_steal_ratio = 0.40);

    // Post-process raw VAD intervals: merge close intervals and prune micro-bursts
    static std::vector<SpeechInterval> refine_vad_intervals(
        const std::vector<SpeechInterval>& raw_intervals,
        double media_duration_sec,
        double min_speech_ms = 150.0,
        double min_silence_ms = 100.0,
        double pad_ms = 25.0);

    std::size_t num_utterances() const noexcept { return speech_.size(); }
    std::size_t num_gaps() const noexcept { return gaps_.size(); }
    const std::vector<SilenceGap>& gaps() const noexcept { return gaps_; }

    SilenceContext context_for_utterance(std::size_t utt_index) const;
    SilenceContext context_for_window(double start_sec, double end_sec) const;

    // Attempt to borrow up to `needed_ms` from trailing (preferred) and leading silence
    // Returns actual borrowed milliseconds (and updates interval tree consumption)
    double borrow_for_utterance(std::size_t utt_index, double needed_ms,
                                double& out_lead_borrowed_ms,
                                double& out_trail_borrowed_ms);

private:
    std::vector<SpeechInterval> speech_;
    std::vector<SilenceGap> gaps_;  // size = speech_.size() + 1
    double media_duration_sec_{0.0};
    double min_borrow_silence_ms_{120.0};
    double max_steal_ratio_{0.40};
};

}  // namespace autodub::timeline
