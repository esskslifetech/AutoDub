#include "autodub/timeline/fitter.hpp"
#include "autodub/dsp/elastic.hpp"
#include "autodub/dsp/fades.hpp"
#include "autodub/dsp/phase_vocoder.hpp"
#include "autodub/dsp/psola.hpp"
#include "autodub/dsp/wsola.hpp"

#include <algorithm>
#include <cmath>

namespace autodub::timeline {

TimelineFitter::TimelineFitter(FitterConfig config) : cfg_(std::move(config)) {}

std::vector<float> TimelineFitter::run_stretch(std::span<const float> audio,
                                               double ratio,
                                               std::size_t target_samples) const {
    if (audio.empty()) return std::vector<float>(target_samples, 0.0f);
    if (cfg_.l3_algorithm == "elastic") {
        return autodub::dsp::phoneme_elastic_stretch(
            audio, {}, target_samples, cfg_.sample_rate,
            cfg_.elastic_min_ratio, cfg_.elastic_max_ratio);
    }
    if (cfg_.l3_algorithm == "phase_vocoder") {
        return autodub::dsp::phase_vocoder_stretch(audio, ratio, 1024, 256, target_samples);
    }
    if (cfg_.l3_algorithm == "psola") {
        return autodub::dsp::psola_transform(audio, ratio, 1.0, cfg_.sample_rate, target_samples);
    }
    return autodub::dsp::wsola_stretch(audio, ratio, cfg_.sample_rate, target_samples);
}

FitResult TimelineFitter::fit_segment(const std::string& utt_id,
                                      std::size_t utt_index,
                                      double src_start_sec,
                                      double src_end_sec,
                                      std::span<const float> synth_audio,
                                      GapMap& gap_map,
                                      bool was_l1_redecoded,
                                      bool was_l2_duration_scaled) const {
    FitResult res;
    res.utt_id = utt_id;
    const int sr = std::max(1, cfg_.sample_rate);
    const double target_win_sec = std::max(0.02, src_end_sec - src_start_sec);
    const std::size_t target_samples = std::max<std::size_t>(
        1, static_cast<std::size_t>(std::llround(target_win_sec * sr)));

    if (synth_audio.empty()) {
        res.locked_start_sec = src_start_sec;
        res.locked_end_sec = src_end_sec;
        res.final_duration_sec = target_win_sec;
        res.fitted_audio.assign(target_samples, 0.0f);
        res.strategy = FitStrategy::FIT_NONE;
        res.fit_ratio = 1.0f;
        return res;
    }

    // L2.5 PauseSqueeze: recover 5-15% duration from internal pauses before
    // stretching any phones. Only when the clip is longer than the window.
    std::vector<float> squeezed;
    if (cfg_.enable_pause_squeeze && synth_audio.size() > target_samples * 1.02) {
        squeezed = autodub::dsp::pause_squeeze(
            synth_audio, sr, cfg_.pause_max_ms, cfg_.pause_target_ms, cfg_.breath_keep_ratio);
        if (!squeezed.empty() && squeezed.size() < synth_audio.size()) {
            synth_audio = squeezed;
        }
    }

    res.synth_duration_sec = static_cast<double>(synth_audio.size()) / static_cast<double>(sr);
    const double raw_ratio = target_win_sec / std::max(1e-4, res.synth_duration_sec);
    const double abs_diff_ms = std::abs(res.synth_duration_sec - target_win_sec) * 1000.0;
    const std::size_t micro_fade = static_cast<std::size_t>(std::llround(sr * 0.005));

    // Case 1: Fits naturally within lock_tolerance_ms (+/- 40 ms) or after L1/L2
    if (abs_diff_ms <= cfg_.lock_tolerance_ms || (raw_ratio >= 0.975 && raw_ratio <= 1.025)) {
        res.fitted_audio = run_stretch(synth_audio, raw_ratio, target_samples);
        autodub::dsp::apply_fade_in(res.fitted_audio, micro_fade);
        autodub::dsp::apply_fade_out(res.fitted_audio, micro_fade);
        res.locked_start_sec = src_start_sec;
        res.locked_end_sec = src_end_sec;
        res.final_duration_sec = target_win_sec;
        res.fit_ratio = static_cast<float>(raw_ratio);

        if (was_l2_duration_scaled) {
            res.strategy = FitStrategy::FIT_DURATION;
        } else if (was_l1_redecoded) {
            res.strategy = FitStrategy::FIT_TRANSLATE;
        } else {
            res.strategy = FitStrategy::FIT_NONE;
        }
        res.start_drift_ms = 0.0;
        res.end_drift_ms = 0.0;
        return res;
    }

    // Case 2: L3 Time-Stretch within [0.85, 1.15] (<= 15% compression or expansion)
    if (raw_ratio >= cfg_.l3_min_ratio && raw_ratio <= cfg_.l3_max_ratio) {
        res.fitted_audio = run_stretch(synth_audio, raw_ratio, target_samples);
        autodub::dsp::apply_fade_in(res.fitted_audio, micro_fade);
        autodub::dsp::apply_fade_out(res.fitted_audio, micro_fade);
        res.locked_start_sec = src_start_sec;
        res.locked_end_sec = src_end_sec;
        res.final_duration_sec = target_win_sec;
        res.fit_ratio = static_cast<float>(raw_ratio);
        res.strategy = FitStrategy::FIT_STRETCH;
        res.start_drift_ms = 0.0;
        res.end_drift_ms = 0.0;
        return res;
    }

    // Case 3: Synthesized audio is SHORTER than window (raw_ratio > l3_max_ratio)
    // Keep natural 1.0x vocal speed (never slow-motion stretch!) and pad tail with silence to lock window
    if (raw_ratio > cfg_.l3_max_ratio) {
        const std::size_t copy_samples = std::min<std::size_t>(target_samples, synth_audio.size());
        std::vector<float> natural_clip(synth_audio.begin(), synth_audio.begin() + copy_samples);
        autodub::dsp::apply_fade_in(natural_clip, micro_fade);
        autodub::dsp::apply_fade_out(natural_clip, micro_fade);

        res.fitted_audio.assign(target_samples, 0.0f);
        std::copy(natural_clip.begin(), natural_clip.end(), res.fitted_audio.begin());

        res.locked_start_sec = src_start_sec;
        res.locked_end_sec = src_end_sec;
        res.final_duration_sec = target_win_sec;
        res.fit_ratio = 1.0f;
        res.strategy = was_l2_duration_scaled ? FitStrategy::FIT_DURATION : FitStrategy::FIT_STRETCH;
        res.start_drift_ms = 0.0;
        res.end_drift_ms = 0.0;
        return res;
    }

    // Case 4: Synthesized audio is LONGER than window by > 15% (raw_ratio < 0.85)
    // Try L4 Gap Borrowing: if segment abuts silence > 120ms, steal up to 40% of it
    const double compressed_at_l3_sec = res.synth_duration_sec * cfg_.l3_min_ratio;
    const double overflow_needed_ms = std::max(0.0, (compressed_at_l3_sec - target_win_sec) * 1000.0);

    double lead_borrowed_ms = 0.0;
    double trail_borrowed_ms = 0.0;
    const double total_borrowed_ms = gap_map.borrow_for_utterance(
        utt_index, overflow_needed_ms, lead_borrowed_ms, trail_borrowed_ms);

    res.borrowed_lead_ms = lead_borrowed_ms;
    res.borrowed_trail_ms = trail_borrowed_ms;

    const double expanded_win_sec = target_win_sec + (total_borrowed_ms / 1000.0);
    const double expanded_ratio = expanded_win_sec / std::max(1e-4, res.synth_duration_sec);

    if (total_borrowed_ms > 0.0 && expanded_ratio >= (cfg_.l3_min_ratio - 1e-4)) {
        // L4 Gap Borrowing succeeded! Let the audio occupy the borrowed silence at natural speed
        const std::size_t expanded_samples = std::max<std::size_t>(
            1, static_cast<std::size_t>(std::llround(expanded_win_sec * sr)));
        const double allowed_extra_sec = std::min(
            total_borrowed_ms / 1000.0, (cfg_.lock_tolerance_ms * 0.95) / 1000.0);

        res.fitted_audio = run_stretch(synth_audio, expanded_ratio, expanded_samples);
        autodub::dsp::apply_fade_in(res.fitted_audio, micro_fade);
        autodub::dsp::apply_fade_out(res.fitted_audio, micro_fade);

        res.locked_start_sec = src_start_sec;
        res.locked_end_sec = src_end_sec + allowed_extra_sec;
        res.final_duration_sec = expanded_win_sec;
        res.fit_ratio = static_cast<float>(expanded_ratio);
        res.strategy = FitStrategy::FIT_GAP;
        res.start_drift_ms = 0.0;
        res.end_drift_ms = (res.locked_end_sec - src_end_sec) * 1000.0;
        res.needs_review = false;
        return res;
    }

    // Case 5: L5 Accept Overflow
    // Overlap into adjacent non-speech region with ducking + 20ms crossfade. Flag for human review.
    const double l5_dur_sec = compressed_at_l3_sec;
    const std::size_t l5_samples = std::max<std::size_t>(
        1, static_cast<std::size_t>(std::llround(l5_dur_sec * sr)));
    res.fitted_audio = run_stretch(synth_audio, cfg_.l3_min_ratio, l5_samples);

    const std::size_t xfade_samples = static_cast<std::size_t>(
        std::llround(sr * (cfg_.l5_crossfade_ms / 1000.0)));
    autodub::dsp::apply_fade_in(res.fitted_audio, micro_fade);
    autodub::dsp::apply_fade_out(res.fitted_audio, xfade_samples,
                                 autodub::dsp::FadeCurve::EQUAL_POWER);

    res.locked_start_sec = src_start_sec;
    res.locked_end_sec = src_end_sec;  // Nominal timeline anchor stays locked; audio overflows with ducking
    res.final_duration_sec = l5_dur_sec;
    res.fit_ratio = static_cast<float>(cfg_.l3_min_ratio);
    res.strategy = FitStrategy::FIT_OVERFLOW;
    res.start_drift_ms = 0.0;
    res.end_drift_ms = (l5_dur_sec - target_win_sec) * 1000.0;
    res.needs_review = true;
    return res;
}

}  // namespace autodub::timeline
