#include "autodub/dsp/world.hpp"
#include "autodub/dsp/psola.hpp"
#include "autodub/dsp/stft.hpp"
#include "autodub/util/simd.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace autodub::dsp {

WorldAnalysis world_analyze(std::span<const float> signal,
                            int sample_rate,
                            double frame_period_ms,
                            float f0_floor_hz,
                            float f0_ceil_hz) {
    WorldAnalysis out;
    out.sample_rate = sample_rate;
    out.frame_period_ms = frame_period_ms;
    out.spectral_tilt.assign(16, 0.0f);

    if (signal.empty() || sample_rate <= 0) return out;

    const std::size_t hop = std::max<std::size_t>(
        1, static_cast<std::size_t>(std::llround(sample_rate * frame_period_ms / 1000.0)));
    const std::size_t win = std::max<std::size_t>(
        hop * 3, static_cast<std::size_t>(std::llround(sample_rate * 0.035)));

    const std::size_t min_lag = std::max<std::size_t>(
        8, static_cast<std::size_t>(std::floor(sample_rate / std::max(80.0f, f0_ceil_hz))));
    const std::size_t max_lag = std::max<std::size_t>(
        min_lag + 4, static_cast<std::size_t>(std::ceil(sample_rate / std::max(40.0f, f0_floor_hz))));

    const std::size_t num_frames = (signal.size() + hop - 1) / hop;
    out.f0_contour.resize(num_frames, 0.0f);
    out.energy_contour.resize(num_frames, 0.0f);

    float f0_sum = 0.0f;
    std::size_t voiced_count = 0;

    for (std::size_t f = 0; f < num_frames; ++f) {
        const std::size_t center = f * hop;
        const std::size_t start = (center > win / 2) ? (center - win / 2) : 0;
        const std::size_t avail = (start < signal.size()) ? std::min(win, signal.size() - start) : 0;
        if (avail < max_lag * 2) {
            continue;
        }

        const float* ptr = signal.data() + start;
        const float energy = std::sqrt(autodub::util::simd::sum_squares(ptr, avail) /
                                       static_cast<float>(avail));
        out.energy_contour[f] = energy;

        if (energy < 1e-3f) {
            out.f0_contour[f] = 0.0f;
            continue;
        }

        const std::size_t corr_len = avail - max_lag;
        // Wait until autocorrelation drops below 0.2 (past zero-lag lobe) then find first local peak
        bool passed_zero_lobe = false;
        float best_r = 0.35f;  // voicing threshold
        std::size_t best_lag = 0;

        float prev_r = 1.0f;
        for (std::size_t lag = min_lag; lag <= max_lag; ++lag) {
            const float r = autodub::util::simd::normalized_cross_correlation(ptr, ptr + lag, corr_len);
            if (!passed_zero_lobe) {
                if (r < 0.2f || r > prev_r) {
                    passed_zero_lobe = true;
                }
                prev_r = r;
                continue;
            }
            if (r > best_r) {
                best_r = r;
                best_lag = lag;
            } else if (best_lag > 0 && r < best_r - 0.15f && best_r > 0.65f) {
                // Found strong fundamental peak; stop before 2*T subharmonic
                break;
            }
            prev_r = r;
        }

        if (best_lag > min_lag && best_lag < max_lag) {
            // Check 1-sample neighbors and apply parabolic refinement
            const float r_prev = autodub::util::simd::normalized_cross_correlation(
                ptr, ptr + best_lag - 1, corr_len);
            const float r_curr = autodub::util::simd::normalized_cross_correlation(
                ptr, ptr + best_lag, corr_len);
            const float r_next = autodub::util::simd::normalized_cross_correlation(
                ptr, ptr + best_lag + 1, corr_len);

            const float denom = 2.0f * (2.0f * r_curr - r_prev - r_next);
            float delta = 0.0f;
            if (std::abs(denom) > 1e-6f) {
                delta = std::clamp((r_next - r_prev) / denom, -0.5f, 0.5f);
            }
            const float refined_lag = static_cast<float>(best_lag) + delta;
            const float f0 = static_cast<float>(sample_rate) / refined_lag;
            if (f0 >= f0_floor_hz && f0 <= f0_ceil_hz) {
                out.f0_contour[f] = f0;
                f0_sum += f0;
                ++voiced_count;
            }
        }
    }

    out.mean_f0 = (voiced_count > 0) ? (f0_sum / static_cast<float>(voiced_count)) : 150.0f;

    // Compute 16-band average spectral envelope for timbre matching
    const Spectrogram spec = stft(signal, 1024, 256);
    if (spec.num_frames > 0 && spec.num_bins >= 16) {
        const std::size_t bins_per_band = spec.num_bins / 16;
        for (std::size_t b = 0; b < 16; ++b) {
            double accum = 0.0;
            std::size_t count = 0;
            for (std::size_t f = 0; f < spec.num_frames; ++f) {
                for (std::size_t k = b * bins_per_band;
                     k < std::min(spec.num_bins, (b + 1) * bins_per_band); ++k) {
                    accum += std::abs(spec.at(f, k));
                    ++count;
                }
            }
            out.spectral_tilt[b] = static_cast<float>(
                std::log10(std::max(1e-6, accum / std::max<std::size_t>(1, count))));
        }
    }

    return out;
}

std::vector<float> world_transfer_prosody(std::span<const float> synth_signal,
                                          const WorldAnalysis& source_analysis,
                                          float target_speaker_mean_f0,
                                          float pitch_strength,
                                          float energy_strength,
                                          int sample_rate) {
    if (synth_signal.empty()) return {};

    const WorldAnalysis syn_ana = world_analyze(synth_signal, sample_rate,
                                                source_analysis.frame_period_ms);

    const float src_f0 = (source_analysis.mean_f0 > 50.0f) ? source_analysis.mean_f0 : 150.0f;
    const float ref_f0 = (target_speaker_mean_f0 > 50.0f) ? target_speaker_mean_f0 : src_f0;
    const float syn_f0 = (syn_ana.mean_f0 > 50.0f) ? syn_ana.mean_f0 : ref_f0;

    pitch_strength = std::clamp(pitch_strength, 0.0f, 1.0f);
    energy_strength = std::clamp(energy_strength, 0.0f, 1.0f);

    const double raw_pitch_ratio = static_cast<double>(ref_f0) / static_cast<double>(syn_f0);
    const double pitch_scale = std::clamp(
        1.0 + static_cast<double>(pitch_strength) * (raw_pitch_ratio - 1.0), 0.70, 1.45);

    std::vector<float> pitched = psola_transform(synth_signal, 1.0, pitch_scale,
                                                 sample_rate, synth_signal.size());

    // Spectral envelope tilt transfer (timbre alignment in STFT domain)
    if (source_analysis.spectral_tilt.size() == 16 && syn_ana.spectral_tilt.size() == 16) {
        Spectrogram spec = stft(pitched, 1024, 256);
        if (spec.num_frames > 0 && spec.num_bins >= 16) {
            const std::size_t bins_per_band = spec.num_bins / 16;
            std::vector<float> band_gains(16, 1.0f);
            for (std::size_t b = 0; b < 16; ++b) {
                const float diff_db =
                    std::clamp((source_analysis.spectral_tilt[b] - syn_ana.spectral_tilt[b]) * 6.0f,
                               -6.0f, 6.0f);
                band_gains[b] = std::pow(10.0f, (diff_db * 0.5f) / 20.0f);
            }
            for (std::size_t f = 0; f < spec.num_frames; ++f) {
                for (std::size_t k = 0; k < spec.num_bins; ++k) {
                    const std::size_t b = std::min<std::size_t>(15, k / bins_per_band);
                    spec.at(f, k) *= band_gains[b];
                }
            }
            pitched = istft(spec, synth_signal.size());
        }
    }

    // Apply smoothed energy contour arc from source utterance
    if (!source_analysis.energy_contour.empty() && !syn_ana.energy_contour.empty() &&
        energy_strength > 0.0f) {
        float src_mean_e = 0.0f;
        for (float e : source_analysis.energy_contour) src_mean_e += e;
        src_mean_e = std::max(1e-4f, src_mean_e / static_cast<float>(source_analysis.energy_contour.size()));

        const std::size_t n = pitched.size();
        const std::size_t src_frames = source_analysis.energy_contour.size();
        for (std::size_t i = 0; i < n; ++i) {
            const double u = static_cast<double>(i) / static_cast<double>(std::max<std::size_t>(1, n - 1));
            const std::size_t sf = std::min(src_frames - 1,
                                            static_cast<std::size_t>(std::round(u * (src_frames - 1))));
            const float rel_env = std::clamp(source_analysis.energy_contour[sf] / src_mean_e, 0.5f, 1.6f);
            const float gain = (1.0f - energy_strength) + energy_strength * rel_env;
            pitched[i] = std::clamp(pitched[i] * gain, -0.99f, 0.99f);
        }
    }

    return pitched;
}

}  // namespace autodub::dsp
