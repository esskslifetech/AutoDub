#include "autodub/timeline/gap_map.hpp"

#include <algorithm>
#include <cmath>

namespace autodub::timeline {

std::vector<SpeechInterval> GapMap::refine_vad_intervals(
    const std::vector<SpeechInterval>& raw_intervals,
    double media_duration_sec,
    double min_speech_ms,
    double min_silence_ms,
    double pad_ms) {
    if (raw_intervals.empty()) return {};

    std::vector<SpeechInterval> sorted = raw_intervals;
    std::sort(sorted.begin(), sorted.end(), [](const SpeechInterval& a, const SpeechInterval& b) {
        return a.start_sec < b.start_sec;
    });

    const double pad_sec = pad_ms / 1000.0;
    const double min_sil_sec = min_silence_ms / 1000.0;
    const double min_sp_sec = min_speech_ms / 1000.0;

    std::vector<SpeechInterval> merged;
    merged.reserve(sorted.size());

    for (const auto& iv : sorted) {
        SpeechInterval padded = iv;
        padded.start_sec = std::max(0.0, iv.start_sec - pad_sec);
        padded.end_sec = (media_duration_sec > 0.0)
                             ? std::min(media_duration_sec, iv.end_sec + pad_sec)
                             : (iv.end_sec + pad_sec);
        if (padded.end_sec <= padded.start_sec) continue;

        if (!merged.empty() && (padded.start_sec - merged.back().end_sec) < min_sil_sec) {
            merged.back().end_sec = std::max(merged.back().end_sec, padded.end_sec);
        } else {
            merged.push_back(padded);
        }
    }

    std::vector<SpeechInterval> filtered;
    filtered.reserve(merged.size());
    for (const auto& iv : merged) {
        if (iv.duration_sec() >= min_sp_sec) {
            filtered.push_back(iv);
        }
    }
    return filtered;
}

GapMap::GapMap(const std::vector<SpeechInterval>& speech_intervals,
               double media_duration_sec,
               double min_borrow_silence_ms,
               double max_steal_ratio)
    : speech_(speech_intervals),
      media_duration_sec_(media_duration_sec),
      min_borrow_silence_ms_(min_borrow_silence_ms),
      max_steal_ratio_(std::clamp(max_steal_ratio, 0.0, 0.90)) {
    std::sort(speech_.begin(), speech_.end(), [](const SpeechInterval& a, const SpeechInterval& b) {
        return a.start_sec < b.start_sec;
    });

    gaps_.clear();
    if (speech_.empty()) {
        gaps_.push_back(SilenceGap{0.0, std::max(0.0, media_duration_sec_), 0.0, 0.0});
        return;
    }

    gaps_.reserve(speech_.size() + 1);
    gaps_.push_back(SilenceGap{0.0, std::max(0.0, speech_.front().start_sec), 0.0, 0.0});
    for (std::size_t i = 0; i + 1 < speech_.size(); ++i) {
        const double g_start = speech_[i].end_sec;
        const double g_end = std::max(g_start, speech_[i + 1].start_sec);
        gaps_.push_back(SilenceGap{g_start, g_end, 0.0, 0.0});
    }
    const double tail_start = speech_.back().end_sec;
    const double tail_end = std::max(tail_start, media_duration_sec_);
    gaps_.push_back(SilenceGap{tail_start, tail_end, 0.0, 0.0});
}

SilenceContext GapMap::context_for_utterance(std::size_t utt_index) const {
    SilenceContext ctx;
    if (utt_index >= speech_.size() || gaps_.size() < speech_.size() + 1) {
        return ctx;
    }
    const auto& lead_gap = gaps_[utt_index];
    const auto& trail_gap = gaps_[utt_index + 1];

    ctx.lead_gap_ms = lead_gap.remaining_ms();
    ctx.trail_gap_ms = trail_gap.remaining_ms();

    double borrowable = 0.0;
    if (ctx.trail_gap_ms > min_borrow_silence_ms_) {
        borrowable += ctx.trail_gap_ms * max_steal_ratio_;
    }
    if (ctx.lead_gap_ms > min_borrow_silence_ms_) {
        borrowable += ctx.lead_gap_ms * (max_steal_ratio_ * 0.5);
    }
    ctx.borrowable_ms = borrowable;
    return ctx;
}

SilenceContext GapMap::context_for_window(double start_sec, double end_sec) const {
    for (std::size_t i = 0; i < speech_.size(); ++i) {
        if (std::abs(speech_[i].start_sec - start_sec) < 0.05 &&
            std::abs(speech_[i].end_sec - end_sec) < 0.05) {
            return context_for_utterance(i);
        }
    }
    SilenceContext ctx;
    return ctx;
}

double GapMap::borrow_for_utterance(std::size_t utt_index, double needed_ms,
                                    double& out_lead_borrowed_ms,
                                    double& out_trail_borrowed_ms) {
    out_lead_borrowed_ms = 0.0;
    out_trail_borrowed_ms = 0.0;
    if (needed_ms <= 0.0 || utt_index >= speech_.size() || gaps_.size() < speech_.size() + 1) {
        return 0.0;
    }

    auto& lead_gap = gaps_[utt_index];
    auto& trail_gap = gaps_[utt_index + 1];

    // Prefer borrowing from trailing silence gap first (up to max_steal_ratio_ = 40%)
    const double trail_rem = trail_gap.remaining_ms();
    if (trail_rem > min_borrow_silence_ms_) {
        const double max_trail_steal = trail_rem * max_steal_ratio_;
        out_trail_borrowed_ms = std::min(needed_ms, max_trail_steal);
        trail_gap.consumed_from_left_ms += out_trail_borrowed_ms;
        needed_ms -= out_trail_borrowed_ms;
    }

    // If still needed, borrow from leading silence gap (up to 20% so start stays within +/- 40ms)
    const double lead_rem = lead_gap.remaining_ms();
    if (needed_ms > 0.0 && lead_rem > min_borrow_silence_ms_) {
        const double max_lead_steal = std::min(35.0, lead_rem * (max_steal_ratio_ * 0.5));
        out_lead_borrowed_ms = std::min(needed_ms, max_lead_steal);
        lead_gap.consumed_from_right_ms += out_lead_borrowed_ms;
    }

    return out_lead_borrowed_ms + out_trail_borrowed_ms;
}

}  // namespace autodub::timeline
