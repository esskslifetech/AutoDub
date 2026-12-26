#include <benchmark/benchmark.h>
#include <cmath>
#include <numbers>
#include <vector>

#include "autodub/dsp/loudness.hpp"
#include "autodub/dsp/phase_vocoder.hpp"
#include "autodub/dsp/resample.hpp"
#include "autodub/dsp/stft.hpp"
#include "autodub/dsp/wsola.hpp"
#include "autodub/timeline/fitter.hpp"
#include "autodub/timeline/gap_map.hpp"

namespace {
std::vector<float> make_signal(double sec, int sr = 48000) {
    const std::size_t n = static_cast<std::size_t>(sec * sr);
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i) {
        const float t = static_cast<float>(i) / static_cast<float>(sr);
        v[i] = 0.4f * std::sin(2.0f * std::numbers::pi_v<float> * 180.0f * t);
    }
    return v;
}
}  // namespace

static void BM_STFT_1Sec_48k(benchmark::State& state) {
    auto sig = make_signal(1.0, 48000);
    for (auto _ : state) {
        auto spec = autodub::dsp::stft(sig, 1024, 256);
        auto rec = autodub::dsp::istft(spec, sig.size());
        benchmark::DoNotOptimize(rec);
    }
}
BENCHMARK(BM_STFT_1Sec_48k);

static void BM_WSOLA_2Sec_48k(benchmark::State& state) {
    auto sig = make_signal(2.0, 48000);
    for (auto _ : state) {
        auto out = autodub::dsp::wsola_stretch(sig, 0.88, 48000);
        benchmark::DoNotOptimize(out);
    }
}
BENCHMARK(BM_WSOLA_2Sec_48k);

static void BM_LoudnessR128_5Sec_48k(benchmark::State& state) {
    auto sig = make_signal(5.0, 48000);
    for (auto _ : state) {
        auto out = autodub::dsp::normalize_loudness_r128(sig, -16.0f, -1.0f, 48000);
        benchmark::DoNotOptimize(out);
    }
}
BENCHMARK(BM_LoudnessR128_5Sec_48k);

static void BM_TimelineFitter_Segment(benchmark::State& state) {
    auto sig = make_signal(2.2, 48000);
    std::vector<autodub::timeline::SpeechInterval> ivs = {{"u0", 0.5, 2.5}};
    for (auto _ : state) {
        autodub::timeline::GapMap gm(ivs, 4.0);
        autodub::timeline::TimelineFitter fitter;
        auto res = fitter.fit_segment("u0", 0, 0.5, 2.5, sig, gm);
        benchmark::DoNotOptimize(res);
    }
}
BENCHMARK(BM_TimelineFitter_Segment);

BENCHMARK_MAIN();
