#include <gtest/gtest.h>
#include <cmath>
#include <numbers>
#include <vector>

#include "autodub/audio/buffer.hpp"
#include "autodub/audio/codec_io.hpp"
#include "autodub/audio/mix.hpp"
#include "autodub/audio/ring.hpp"
#include "autodub/dsp/fades.hpp"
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

TEST(SimdTest, DotProductAndCrossCorrelation) {
    auto sig = make_harmonic_signal(0.1, 200.0f, 48000);
    float corr = autodub::util::simd::normalized_cross_correlation(sig.data(), sig.data(), sig.size());
    EXPECT_NEAR(corr, 1.0f, 1e-4f);
    EXPECT_FALSE(autodub::util::simd::active_isa().empty());
}

TEST(ThreadPoolTest, WorkStealingParallelFor) {
    autodub::util::ThreadPool pool(4);
    std::vector<int> results(64, 0);
    pool.parallel_for(64, [&results](std::size_t idx) {
        results[idx] = static_cast<int>(idx * idx);
    });
    for (int i = 0; i < 64; ++i) {
        EXPECT_EQ(results[i], i * i);
    }
}

TEST(StftTest, PerfectReconstruction) {
    auto sig = make_harmonic_signal(0.5, 220.0f, 48000);
    auto spec = autodub::dsp::stft(sig, 1024, 256);
    auto rec = autodub::dsp::istft(spec, sig.size());
    ASSERT_EQ(rec.size(), sig.size());
    float max_err = 0.0f;
    for (std::size_t i = 512; i + 512 < sig.size(); ++i) {
        max_err = std::max(max_err, std::abs(sig[i] - rec[i]));
    }
    EXPECT_LT(max_err, 1e-4f);
}

TEST(DspStretchTest, WsolaPhaseVocoderPsolaExactSampleCount) {
    auto sig = make_harmonic_signal(1.0, 150.0f, 48000);
    const std::size_t target = 40800;  // 0.85s (compressed 15%)
    auto wsola_out = autodub::dsp::wsola_stretch(sig, 0.85, 48000, target);
    auto pv_out = autodub::dsp::phase_vocoder_stretch(sig, 0.85, 1024, 256, target);
    auto psola_out = autodub::dsp::psola_transform(sig, 0.85, 1.1, 48000, target);
    EXPECT_EQ(wsola_out.size(), target);
    EXPECT_EQ(pv_out.size(), target);
    EXPECT_EQ(psola_out.size(), target);
}

TEST(WorldVocoderTest, AnalyzeAndTransferProsody) {
    auto src = make_harmonic_signal(0.8, 180.0f, 48000);
    auto ana = autodub::dsp::world_analyze(src, 48000);
    EXPECT_NEAR(ana.mean_f0, 180.0f, 12.0f);

    auto synth = make_harmonic_signal(0.8, 140.0f, 48000);
    auto transferred = autodub::dsp::world_transfer_prosody(synth, ana, 180.0f, 0.85f, 0.75f, 48000);
    EXPECT_EQ(transferred.size(), synth.size());
}

TEST(ResampleAndLoudnessTest, PolyphaseAndEbuR128) {
    auto sig24k = make_harmonic_signal(1.0, 200.0f, 24000, 0.1f);
    auto sig48k = autodub::dsp::polyphase_resample(sig24k, 24000, 48000);
    EXPECT_EQ(sig48k.size(), 48000u);

    auto norm = autodub::dsp::normalize_loudness_r128(sig48k, -16.0f, -1.0f, 48000);
    auto rep = autodub::dsp::measure_loudness_r128(norm, 48000);
    EXPECT_NEAR(rep.integrated_lufs, -16.0f, 1.5f);
    EXPECT_LE(rep.true_peak_dbfs, -0.5f);
}

TEST(TimelineFitterTest, ResolutionLadderL1ToL5) {
    std::vector<autodub::timeline::SpeechInterval> intervals = {
        {"utt_0", 0.50, 2.50},  // 2.0s window, followed by 0.50s gap (500ms > 120ms)
        {"utt_1", 3.00, 4.00},  // 1.0s window, followed by 0.05s gap (50ms < 120ms -> no borrow)
        {"utt_2", 4.05, 5.05}
    };
    autodub::timeline::GapMap gap_map(intervals, 6.0, 120.0, 0.40);
    autodub::timeline::TimelineFitter fitter;

    // 1. Natural / L1 fit (2.01s into 2.00s window -> within 40ms)
    auto synth_l1 = make_harmonic_signal(2.01, 160.0f, 48000);
    auto res_l1 = fitter.fit_segment("utt_0", 0, 0.50, 2.50, synth_l1, gap_map, true, false);
    EXPECT_EQ(res_l1.strategy, autodub::timeline::FitStrategy::FIT_TRANSLATE);
    EXPECT_NEAR(res_l1.end_drift_ms, 0.0, 1.0);

    // 2. L3 Stretch fit (2.25s into 2.00s window -> ratio = 0.888 >= 0.85)
    auto synth_l3 = make_harmonic_signal(2.25, 160.0f, 48000);
    auto res_l3 = fitter.fit_segment("utt_0", 0, 0.50, 2.50, synth_l3, gap_map, false, false);
    EXPECT_EQ(res_l3.strategy, autodub::timeline::FitStrategy::FIT_STRETCH);
    EXPECT_NEAR(res_l3.end_drift_ms, 0.0, 1.0);

    // 3. L4 Gap Borrow (2.50s into 2.00s window -> 2.50*0.85 = 2.125s -> needs 125ms from 500ms gap; max steal = 200ms)
    auto synth_l4 = make_harmonic_signal(2.50, 160.0f, 48000);
    auto res_l4 = fitter.fit_segment("utt_0", 0, 0.50, 2.50, synth_l4, gap_map, false, false);
    EXPECT_EQ(res_l4.strategy, autodub::timeline::FitStrategy::FIT_GAP);
    EXPECT_FALSE(res_l4.needs_review);
    EXPECT_LE(std::abs(res_l4.end_drift_ms), 40.0);

    // 4. L5 Overflow (1.50s into 1.00s window on utt_1 which only has 50ms trailing gap)
    auto synth_l5 = make_harmonic_signal(1.50, 160.0f, 48000);
    auto res_l5 = fitter.fit_segment("utt_1", 1, 3.00, 4.00, synth_l5, gap_map, false, false);
    EXPECT_EQ(res_l5.strategy, autodub::timeline::FitStrategy::FIT_OVERFLOW);
    EXPECT_TRUE(res_l5.needs_review);
}
