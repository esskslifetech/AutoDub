// Dependency-free native self-test for the AutoDub v2 C++20 core.
// Covers SIMD, the thread pool, STFT, the stretch family, WORLD prosody,
// resampling/loudness and the full L1-L5 timeline ladder without GoogleTest.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numbers>
#include <vector>

#include "autodub/dsp/loudness.hpp"
#include "autodub/dsp/phase_vocoder.hpp"
#include "autodub/dsp/psola.hpp"
#include "autodub/dsp/resample.hpp"
#include "autodub/dsp/stft.hpp"
#include "autodub/dsp/world.hpp"
#include "autodub/dsp/wsola.hpp"
#include "autodub/timeline/fitter.hpp"
#include "autodub/timeline/gap_map.hpp"
#include "autodub/util/simd.hpp"
#include "autodub/util/thread_pool.hpp"

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

void check_near(double actual, double expected, double tolerance, const char* what) {
    if (std::abs(actual - expected) > tolerance) {
        std::fprintf(stderr, "FAIL: %s (got %.6f, expected %.6f +/- %.6f)\n", what, actual,
                     expected, tolerance);
        ++failures;
    }
}

std::vector<float> make_harmonic_signal(double duration_sec, float f0_hz = 160.0f,
                                        int sr = 48000, float amp = 0.4f) {
    const std::size_t n = static_cast<std::size_t>(std::llround(duration_sec * sr));
    std::vector<float> sig(n, 0.0f);
    for (std::size_t i = 0; i < n; ++i) {
        const float t = static_cast<float>(i) / static_cast<float>(sr);
        sig[i] = amp * (0.6f * std::sin(2.0f * std::numbers::pi_v<float> * f0_hz * t) +
                        0.25f * std::sin(4.0f * std::numbers::pi_v<float> * f0_hz * t) +
                        0.15f * std::sin(6.0f * std::numbers::pi_v<float> * f0_hz * t));
    }
    return sig;
}

}  // namespace

int main() {
    // ---- SIMD: normalized cross-correlation + active ISA detection.
    {
        auto sig = make_harmonic_signal(0.1, 200.0f, 48000);
        const float corr = autodub::util::simd::normalized_cross_correlation(
            sig.data(), sig.data(), sig.size());
        check_near(corr, 1.0, 1e-4, "self cross-correlation must be 1.0");
        check(!autodub::util::simd::active_isa().empty(), "active_isa must report an ISA");
    }

    // ---- ThreadPool: every index is executed exactly once.
    {
        autodub::util::ThreadPool pool(4);
        std::vector<int> results(64, 0);
        pool.parallel_for(64, [&results](std::size_t idx) {
            results[idx] = static_cast<int>(idx * idx);
        });
        for (int i = 0; i < 64; ++i) {
            check(results[static_cast<std::size_t>(i)] == i * i,
                  "parallel_for must cover every index");
        }
    }

    // ---- STFT: perfect reconstruction away from the boundary frames.
    {
        auto sig = make_harmonic_signal(0.5, 220.0f, 48000);
        auto spec = autodub::dsp::stft(sig, 1024, 256);
        auto rec = autodub::dsp::istft(spec, sig.size());
        check(rec.size() == sig.size(), "istft must restore the sample count");
        float max_err = 0.0f;
        if (rec.size() == sig.size()) {
            for (std::size_t i = 512; i + 512 < sig.size(); ++i) {
                max_err = std::max(max_err, std::abs(sig[i] - rec[i]));
            }
        }
        check_near(max_err, 0.0, 1e-4, "stft/istft must reconstruct the waveform");
    }

    // ---- Stretch family: exact requested sample count.
    {
        auto sig = make_harmonic_signal(1.0, 150.0f, 48000);
        const std::size_t target = 40800;  // 0.85 s
        auto wsola_out = autodub::dsp::wsola_stretch(sig, 0.85, 48000, target);
        auto pv_out = autodub::dsp::phase_vocoder_stretch(sig, 0.85, 1024, 256, target);
        auto psola_out = autodub::dsp::psola_transform(sig, 0.85, 1.1, 48000, target);
        check(wsola_out.size() == target, "wsola_stretch must hit the target exactly");
        check(pv_out.size() == target, "phase_vocoder_stretch must hit the target exactly");
        check(psola_out.size() == target, "psola_transform must hit the target exactly");
    }

    // ---- WORLD: analysis tracks the source F0; prosody transfer keeps length.
    {
        auto src = make_harmonic_signal(0.8, 180.0f, 48000);
        auto ana = autodub::dsp::world_analyze(src, 48000);
        check_near(ana.mean_f0, 180.0, 12.0, "world analysis must recover 180 Hz");

        auto synth = make_harmonic_signal(0.8, 140.0f, 48000);
        auto transferred =
            autodub::dsp::world_transfer_prosody(synth, ana, 180.0f, 0.85f, 0.75f, 48000);
        check(transferred.size() == synth.size(),
              "world_transfer_prosody must preserve the sample count");
    }

    // ---- Resampling + EBU R128 loudness/true-peak.
    {
        auto sig24k = make_harmonic_signal(1.0, 200.0f, 24000, 0.1f);
        auto sig48k = autodub::dsp::polyphase_resample(sig24k, 24000, 48000);
        check(sig48k.size() == 48000u, "24k->48k resample must produce 48000 samples");

        auto norm = autodub::dsp::normalize_loudness_r128(sig48k, -16.0f, -1.0f, 48000);
        auto rep = autodub::dsp::measure_loudness_r128(norm, 48000);
        check_near(rep.integrated_lufs, -16.0, 1.5, "normalized loudness must be -16 LUFS");
        check(rep.true_peak_dbfs <= -0.5f, "true peak must stay below -0.5 dBFS");
    }

    // ---- Timeline ladder: L1, L3, L4 and L5 on the same gap map.
    {
        std::vector<autodub::timeline::SpeechInterval> intervals = {
            {"utt_0", 0.50, 2.50},  // 500 ms trailing gap
            {"utt_1", 3.00, 4.00},  // 50 ms trailing gap
            {"utt_2", 4.05, 5.05},
        };
        autodub::timeline::GapMap gap_map(intervals, 6.0, 120.0, 0.40);
        autodub::timeline::TimelineFitter fitter;

        // L1: 2.01 s into a 2.00 s window (within the 40 ms tolerance).
        auto synth_l1 = make_harmonic_signal(2.01, 160.0f, 48000);
        auto res_l1 =
            fitter.fit_segment("utt_0", 0, 0.50, 2.50, synth_l1, gap_map, true, false);
        check(res_l1.strategy == autodub::timeline::FitStrategy::FIT_TRANSLATE,
              "L1 must report FIT_TRANSLATE");
        check_near(res_l1.end_drift_ms, 0.0, 1.0, "L1 must not drift");

        // L3: 2.25 s into 2.00 s -> ratio 0.888, inside [0.85, 1.15].
        auto synth_l3 = make_harmonic_signal(2.25, 160.0f, 48000);
        auto res_l3 =
            fitter.fit_segment("utt_0", 0, 0.50, 2.50, synth_l3, gap_map, false, false);
        check(res_l3.strategy == autodub::timeline::FitStrategy::FIT_STRETCH,
              "L3 must report FIT_STRETCH");
        check_near(res_l3.end_drift_ms, 0.0, 1.0, "L3 must not drift");

        // L4: 2.50 s compressed 15% needs 125 ms from the 500 ms gap.
        auto synth_l4 = make_harmonic_signal(2.50, 160.0f, 48000);
        auto res_l4 =
            fitter.fit_segment("utt_0", 0, 0.50, 2.50, synth_l4, gap_map, false, false);
        check(res_l4.strategy == autodub::timeline::FitStrategy::FIT_GAP,
              "L4 must report FIT_GAP");
        check(!res_l4.needs_review, "a successfully borrowed gap must not flag review");
        check(std::abs(res_l4.end_drift_ms) <= 40.0, "L4 must stay inside the sync budget");

        // L5: 1.50 s into 1.00 s with only 50 ms available -> flagged overflow.
        auto synth_l5 = make_harmonic_signal(1.50, 160.0f, 48000);
        auto res_l5 =
            fitter.fit_segment("utt_1", 1, 3.00, 4.00, synth_l5, gap_map, false, false);
        check(res_l5.strategy == autodub::timeline::FitStrategy::FIT_OVERFLOW,
              "L5 must report FIT_OVERFLOW");
        check(res_l5.needs_review, "L5 overflow must be flagged for review");
    }

    if (failures == 0) {
        std::puts("native core selftest: PASS");
        return EXIT_SUCCESS;
    }
    std::fprintf(stderr, "native core selftest: %d failure(s)\n", failures);
    return EXIT_FAILURE;
}
