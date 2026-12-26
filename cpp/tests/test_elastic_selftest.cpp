// Dependency-free native self-test for the v2 elastic timeline (L2.5/L3).
// Builds with g++ + the core sources, no GoogleTest required, so the DSP can be
// verified on any machine with a C++20 compiler (including WSL).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numbers>
#include <span>
#include <vector>

#include "autodub/dsp/elastic.hpp"
#include "autodub/timeline/fitter.hpp"
#include "autodub/timeline/gap_map.hpp"

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

std::vector<float> tone(double seconds, float hz = 180.0f, int sr = 16000, float amp = 0.35f) {
    const std::size_t n = static_cast<std::size_t>(std::llround(seconds * sr));
    std::vector<float> out(n, 0.0f);
    for (std::size_t i = 0; i < n; ++i) {
        const float t = static_cast<float>(i) / static_cast<float>(sr);
        out[i] = amp * std::sin(2.0f * std::numbers::pi_v<float> * hz * t);
    }
    return out;
}

void append(std::vector<float>& dst, const std::vector<float>& src) {
    dst.insert(dst.end(), src.begin(), src.end());
}

bool finite_energy(std::span<const float> audio) {
    if (audio.empty()) return false;
    double energy = 0.0;
    for (float v : audio) {
        if (!std::isfinite(v)) return false;
        energy += static_cast<double>(v) * v;
    }
    return energy > 1e-6;
}

}  // namespace

int main() {
    constexpr int sr = 16000;

    // ---- L2.5 PauseSqueeze: internal pauses >120 ms are compressed toward 75 ms.
    {
        std::vector<float> speech;
        append(speech, tone(0.6));
        speech.resize(speech.size() + std::size_t(0.5 * sr), 0.0f);
        append(speech, tone(0.6));
        speech.resize(speech.size() + std::size_t(0.5 * sr), 0.0f);
        append(speech, tone(0.6));

        auto squeezed = autodub::dsp::pause_squeeze(speech, sr, 120.0, 75.0, 0.70);
        check(squeezed.size() < speech.size(), "pause_squeeze must shorten long pauses");
        check(squeezed.size() + std::size_t(0.5 * sr) < speech.size(),
              "pause_squeeze must recover a meaningful amount from 2x500 ms pauses");
        check(finite_energy(squeezed), "pause_squeeze output must be finite and non-silent");
    }

    // Regression: a continuous voiced tone has no pauses. It must not be
    // treated as one long silence (which collapsed 2.5 s to ~70 ms).
    {
        auto steady = tone(2.0);
        auto unchanged = autodub::dsp::pause_squeeze(steady, sr, 120.0, 75.0, 0.70);
        check(unchanged.size() == steady.size(),
              "pause_squeeze must be a no-op on audio without pauses");
        auto steady_regions = autodub::dsp::classify_elastic_regions(steady, sr);
        check(!steady_regions.empty() && steady_regions.front().elasticity > 0.9f,
              "a steady voiced tone must classify as elastic (vowel), not silence");
    }

    // ---- L3 PhonemeElastic: exact sample count both directions + coverage.
    {
        auto audio = tone(1.2);
        auto regions = autodub::dsp::classify_elastic_regions(audio, sr);
        check(!regions.empty(), "classify_elastic_regions must find regions");
        check(regions.front().start == 0, "classified regions must start at sample 0");
        check(regions.back().start + regions.back().length == audio.size(),
              "classified regions must cover the whole signal");
        for (const auto& region : regions) {
            check(region.elasticity >= 0.09f && region.elasticity <= 1.01f,
                  "region elasticity must stay in [0.1, 1.0]");
        }

        for (std::size_t target : {std::size_t(0.9 * sr), std::size_t(1.5 * sr)}) {
            auto stretched =
                autodub::dsp::phoneme_elastic_stretch(audio, regions, target, sr, 0.80, 1.25);
            check(stretched.size() == target, "phoneme_elastic_stretch must hit target exactly");
            check(finite_energy(stretched), "elastic output must be finite and non-silent");
        }

        auto baseline = autodub::dsp::classify_elastic_regions(audio, sr);
        auto ratios = autodub::dsp::solve_elastic_ratios(baseline, audio.size());
        for (double ratio : ratios) check(std::abs(ratio - 1.0) < 1e-6,
                                          "identity target must keep all ratios at 1.0");
    }

    // ---- Ladder integration: PauseSqueeze turns an L5 overflow into L3 stretch.
    {
        std::vector<float> synth;
        append(synth, tone(1.0));
        synth.resize(synth.size() + std::size_t(0.4 * sr), 0.0f);  // 400 ms internal pause
        append(synth, tone(0.2));
        const double window_sec = 1.15;

        autodub::timeline::FitterConfig cfg;
        cfg.sample_rate = sr;
        cfg.l3_algorithm = "elastic";
        cfg.enable_pause_squeeze = true;
        autodub::timeline::GapMap gaps;
        autodub::timeline::TimelineFitter fitter(cfg);
        auto fitted = fitter.fit_segment("u0", 0, 0.0, window_sec, synth, gaps, false, false);
        const auto expected = static_cast<std::size_t>(std::llround(window_sec * sr));
        check(fitted.fitted_audio.size() == expected, "fit_segment must lock the exact window");
        check(fitted.strategy == autodub::timeline::FitStrategy::FIT_STRETCH,
              "pause squeeze must allow the elastic L3 path instead of overflow");
        check(fitted.fit_ratio < 0.99f, "fit_ratio must reflect real compression after squeeze");
        check(std::abs(fitted.end_drift_ms) < 1e-6, "locked fit must not drift");

        cfg.enable_pause_squeeze = false;
        autodub::timeline::TimelineFitter raw_fitter(cfg);
        autodub::timeline::GapMap raw_gaps;
        auto overflow = raw_fitter.fit_segment("u0", 0, 0.0, window_sec, synth, raw_gaps, false, false);
        check(overflow.strategy == autodub::timeline::FitStrategy::FIT_OVERFLOW,
              "without pause squeeze the same clip must overflow and be flagged");
        check(overflow.needs_review, "overflow must be sent to review");
    }

    if (failures == 0) {
        std::puts("native elastic selftest: PASS");
        return EXIT_SUCCESS;
    }
    std::fprintf(stderr, "native elastic selftest: %d failure(s)\n", failures);
    return EXIT_FAILURE;
}
