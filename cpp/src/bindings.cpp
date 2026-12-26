#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "autodub/audio/buffer.hpp"
#include "autodub/audio/codec_io.hpp"
#include "autodub/audio/mix.hpp"
#include "autodub/audio/ring.hpp"
#include "autodub/dsp/elastic.hpp"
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
#include "autodub/timeline/segment.hpp"
#include "autodub/util/simd.hpp"
#include "autodub/util/thread_pool.hpp"

namespace py = pybind11;

namespace {

// Zero-copy view from contiguous numpy float32 array
std::span<const float> as_const_span(const py::array_t<float, py::array::c_style | py::array::forcecast>& arr) {
    py::buffer_info info = arr.request();
    return std::span<const float>(static_cast<const float*>(info.ptr),
                                  static_cast<std::size_t>(info.size));
}

// Move std::vector<float> into a NumPy array without copying
py::array_t<float> vec_to_numpy(std::vector<float>&& vec) {
    auto* heap_vec = new std::vector<float>(std::move(vec));
    py::capsule free_when_done(heap_vec, [](void* f) {
        delete reinterpret_cast<std::vector<float>*>(f);
    });
    return py::array_t<float>(
        {static_cast<py::ssize_t>(heap_vec->size())},
        {static_cast<py::ssize_t>(sizeof(float))},
        heap_vec->data(),
        free_when_done);
}

}  // namespace

PYBIND11_MODULE(_autodub_cpp, m) {
    m.doc() = "Auto-Dub C++20 Performance Core (DSP, Audio, Timeline Fitter, SIMD)";

    // SIMD & Util
    m.def("active_isa", &autodub::util::simd::active_isa,
          "Returns active SIMD instruction set (AVX2, SSE2, NEON, or SCALAR)");
    m.def("normalized_cross_correlation",
          [](py::array_t<float, py::array::c_style | py::array::forcecast> a,
             py::array_t<float, py::array::c_style | py::array::forcecast> b) {
              auto sa = as_const_span(a);
              auto sb = as_const_span(b);
              const std::size_t n = std::min(sa.size(), sb.size());
              return autodub::util::simd::normalized_cross_correlation(sa.data(), sb.data(), n);
          });

    // DSP: WSOLA, Phase Vocoder, PSOLA
    m.def("wsola_stretch",
          [](py::array_t<float, py::array::c_style | py::array::forcecast> signal,
             double duration_ratio, int sample_rate, std::size_t target_samples) {
              return vec_to_numpy(autodub::dsp::wsola_stretch(
                  as_const_span(signal), duration_ratio, sample_rate, target_samples));
          },
          py::arg("signal"), py::arg("duration_ratio"),
          py::arg("sample_rate") = 48000, py::arg("target_samples") = 0);

    m.def("phase_vocoder_stretch",
          [](py::array_t<float, py::array::c_style | py::array::forcecast> signal,
             double duration_ratio, std::size_t n_fft, std::size_t hop_length,
             std::size_t target_samples) {
              return vec_to_numpy(autodub::dsp::phase_vocoder_stretch(
                  as_const_span(signal), duration_ratio, n_fft, hop_length, target_samples));
          },
          py::arg("signal"), py::arg("duration_ratio"),
          py::arg("n_fft") = 1024, py::arg("hop_length") = 256,
          py::arg("target_samples") = 0);

    m.def("psola_transform",
          [](py::array_t<float, py::array::c_style | py::array::forcecast> signal,
             double duration_ratio, double pitch_scale, int sample_rate,
             std::size_t target_samples) {
              return vec_to_numpy(autodub::dsp::psola_transform(
                  as_const_span(signal), duration_ratio, pitch_scale, sample_rate, target_samples));
          },
          py::arg("signal"), py::arg("duration_ratio") = 1.0,
          py::arg("pitch_scale") = 1.0, py::arg("sample_rate") = 48000,
          py::arg("target_samples") = 0);

    // DSP: PauseSqueeze & PhonemeElastic (L2.5 / L3)
    m.def("pause_squeeze",
          [](py::array_t<float, py::array::c_style | py::array::forcecast> signal,
             int sample_rate, double max_pause_ms, double target_pause_ms,
             double breath_keep_ratio) {
              return vec_to_numpy(autodub::dsp::pause_squeeze(
                  as_const_span(signal), sample_rate, max_pause_ms,
                  target_pause_ms, breath_keep_ratio));
          },
          py::arg("signal"), py::arg("sample_rate") = 48000,
          py::arg("max_pause_ms") = 120.0, py::arg("target_pause_ms") = 75.0,
          py::arg("breath_keep_ratio") = 0.70);

    m.def("phoneme_elastic_stretch",
          [](py::array_t<float, py::array::c_style | py::array::forcecast> signal,
             std::size_t target_samples, int sample_rate,
             double min_ratio, double max_ratio) {
              return vec_to_numpy(autodub::dsp::phoneme_elastic_stretch(
                  as_const_span(signal), {}, target_samples, sample_rate,
                  min_ratio, max_ratio));
          },
          py::arg("signal"), py::arg("target_samples"),
          py::arg("sample_rate") = 48000,
          py::arg("min_ratio") = 0.80, py::arg("max_ratio") = 1.25);

    m.def("classify_elastic_regions",
          [](py::array_t<float, py::array::c_style | py::array::forcecast> signal,
             int sample_rate) {
              std::vector<py::tuple> out;
              for (const auto& r : autodub::dsp::classify_elastic_regions(
                       as_const_span(signal), sample_rate)) {
                  out.push_back(py::make_tuple(r.start, r.length, r.elasticity));
              }
              return out;
          },
          py::arg("signal"), py::arg("sample_rate") = 48000);

    // DSP: Resample
    m.def("polyphase_resample",
          [](py::array_t<float, py::array::c_style | py::array::forcecast> signal,
             int src_rate, int dst_rate, std::size_t num_taps_per_phase) {
              return vec_to_numpy(autodub::dsp::polyphase_resample(
                  as_const_span(signal), src_rate, dst_rate, num_taps_per_phase));
          },
          py::arg("signal"), py::arg("src_rate"), py::arg("dst_rate"),
          py::arg("num_taps_per_phase") = 16);

    // DSP: Loudness (EBU R128 / ITU-R BS.1770-4)
    py::class_<autodub::dsp::LoudnessReport>(m, "LoudnessReport")
        .def_readonly("integrated_lufs", &autodub::dsp::LoudnessReport::integrated_lufs)
        .def_readonly("short_term_max_lufs", &autodub::dsp::LoudnessReport::short_term_max_lufs)
        .def_readonly("true_peak_dbfs", &autodub::dsp::LoudnessReport::true_peak_dbfs);

    m.def("measure_loudness_r128",
          [](py::array_t<float, py::array::c_style | py::array::forcecast> signal, int sample_rate) {
              return autodub::dsp::measure_loudness_r128(as_const_span(signal), sample_rate);
          },
          py::arg("signal"), py::arg("sample_rate") = 48000);

    m.def("normalize_loudness_r128",
          [](py::array_t<float, py::array::c_style | py::array::forcecast> signal,
             float target_lufs, float max_true_peak_dbfs, int sample_rate) {
              return vec_to_numpy(autodub::dsp::normalize_loudness_r128(
                  as_const_span(signal), target_lufs, max_true_peak_dbfs, sample_rate));
          },
          py::arg("signal"), py::arg("target_lufs") = -23.0f,
          py::arg("max_true_peak_dbfs") = -1.0f, py::arg("sample_rate") = 48000);

    // DSP: Fades & Crossfade
    m.def("crossfade",
          [](py::array_t<float, py::array::c_style | py::array::forcecast> a,
             py::array_t<float, py::array::c_style | py::array::forcecast> b,
             std::size_t crossfade_samples) {
              return vec_to_numpy(autodub::dsp::crossfade(
                  as_const_span(a), as_const_span(b), crossfade_samples));
          },
          py::arg("a"), py::arg("b"), py::arg("crossfade_samples"));

    // DSP: WORLD Vocoder & Prosody Transfer
    py::class_<autodub::dsp::WorldAnalysis>(m, "WorldAnalysis")
        .def(py::init<>())
        .def_readwrite("sample_rate", &autodub::dsp::WorldAnalysis::sample_rate)
        .def_readwrite("frame_period_ms", &autodub::dsp::WorldAnalysis::frame_period_ms)
        .def_readwrite("f0_contour", &autodub::dsp::WorldAnalysis::f0_contour)
        .def_readwrite("energy_contour", &autodub::dsp::WorldAnalysis::energy_contour)
        .def_readwrite("mean_f0", &autodub::dsp::WorldAnalysis::mean_f0)
        .def_readwrite("spectral_tilt", &autodub::dsp::WorldAnalysis::spectral_tilt);

    m.def("world_analyze",
          [](py::array_t<float, py::array::c_style | py::array::forcecast> signal,
             int sample_rate, double frame_period_ms, float f0_floor_hz, float f0_ceil_hz) {
              return autodub::dsp::world_analyze(
                  as_const_span(signal), sample_rate, frame_period_ms, f0_floor_hz, f0_ceil_hz);
          },
          py::arg("signal"), py::arg("sample_rate") = 48000,
          py::arg("frame_period_ms") = 10.0, py::arg("f0_floor_hz") = 65.0f,
          py::arg("f0_ceil_hz") = 500.0f);

    m.def("world_transfer_prosody",
          [](py::array_t<float, py::array::c_style | py::array::forcecast> synth_signal,
             const autodub::dsp::WorldAnalysis& source_analysis,
             float target_speaker_mean_f0, float pitch_strength,
             float energy_strength, int sample_rate) {
              return vec_to_numpy(autodub::dsp::world_transfer_prosody(
                  as_const_span(synth_signal), source_analysis, target_speaker_mean_f0,
                  pitch_strength, energy_strength, sample_rate));
          },
          py::arg("synth_signal"), py::arg("source_analysis"),
          py::arg("target_speaker_mean_f0") = 0.0f,
          py::arg("pitch_strength") = 0.85f,
          py::arg("energy_strength") = 0.75f,
          py::arg("sample_rate") = 48000);

    // F0 contour extraction (100 Hz frame grid by default) and its named
    // prosody-transfer alias. These were called by the Python layer but missing
    // from the binding surface (audit drift); the C++ implementations existed.
    m.def("extract_f0_contour_hz",
          [](py::array_t<float, py::array::c_style | py::array::forcecast> signal,
             int sample_rate, double frame_period_ms, float f0_floor_hz, float f0_ceil_hz) {
              auto analysis = autodub::dsp::world_analyze(
                  as_const_span(signal), sample_rate, frame_period_ms,
                  f0_floor_hz, f0_ceil_hz);
              return analysis.f0_contour;
          },
          py::arg("signal"), py::arg("sample_rate") = 48000,
          py::arg("frame_period_ms") = 10.0, py::arg("f0_floor_hz") = 65.0f,
          py::arg("f0_ceil_hz") = 500.0f);

    // Contour-level prosody transfer: analyze the carrier, replace its F0 with
    // the requested contour (resampled to the analysis frame grid), transfer.
    m.def("world_prosody_transfer",
          [](py::array_t<float, py::array::c_style | py::array::forcecast> synth_signal,
             py::array_t<float, py::array::c_style | py::array::forcecast> syn_f0,
             py::array_t<float, py::array::c_style | py::array::forcecast> target_f0,
             int sample_rate, double frame_period_ms) {
              (void)syn_f0;  // kept for API compatibility; the C++ analysis owns the grid
              auto signal = as_const_span(synth_signal);
              auto target = as_const_span(target_f0);
              autodub::dsp::WorldAnalysis analysis =
                  autodub::dsp::world_analyze(signal, sample_rate, frame_period_ms);
              const std::size_t frames = analysis.f0_contour.size();
              std::vector<float> new_f0(frames, 0.0f);
              if (target.size() == 1) {
                  std::fill(new_f0.begin(), new_f0.end(), target[0]);
              } else if (!target.empty() && frames > 0) {
                  for (std::size_t i = 0; i < frames; ++i) {
                      const double pos = frames > 1
                          ? static_cast<double>(i) * static_cast<double>(target.size() - 1) /
                                static_cast<double>(frames - 1)
                          : 0.0;
                      const std::size_t i0 = static_cast<std::size_t>(pos);
                      const std::size_t i1 = std::min(target.size() - 1, i0 + 1);
                      const float frac = static_cast<float>(pos - static_cast<double>(i0));
                      new_f0[i] = target[i0] * (1.0f - frac) + target[i1] * frac;
                  }
              }
              autodub::dsp::WorldAnalysis wanted = analysis;
              wanted.f0_contour = std::move(new_f0);
              double voiced_sum = 0.0;
              std::size_t voiced_n = 0;
              for (float f : wanted.f0_contour) {
                  if (f > 50.0f) { voiced_sum += f; ++voiced_n; }
              }
              wanted.mean_f0 = voiced_n ? static_cast<float>(voiced_sum / static_cast<double>(voiced_n)) : 0.0f;
              return vec_to_numpy(autodub::dsp::world_transfer_prosody(
                  signal, wanted, 0.0f, 1.0f, 1.0f, sample_rate));
          },
          py::arg("synth_signal"), py::arg("syn_f0"), py::arg("target_f0"),
          py::arg("sample_rate") = 48000, py::arg("frame_period_ms") = 10.0);

    // Audio: Codec I/O
    m.def("read_audio_wav",
          [](const std::string& path) {
              auto buf = autodub::audio::read_audio_file(path);
              auto mono = buf.to_mono();
              return py::make_tuple(vec_to_numpy( std::move(mono.vector())), mono.sample_rate());
          });

    m.def("write_audio_wav",
          [](const std::string& path,
             py::array_t<float, py::array::c_style | py::array::forcecast> samples,
             int sample_rate) {
              autodub::audio::AudioBuffer buf(as_const_span(samples), sample_rate, 1);
              autodub::audio::write_audio_file(path, buf, "WAV");
          },
          py::arg("path"), py::arg("samples"), py::arg("sample_rate") = 48000);

    // Audio: Multitrack Mix Bus
    py::class_<autodub::audio::PlacedSegment>(m, "PlacedSegment")
        .def(py::init<>())
        .def_readwrite("start_sec", &autodub::audio::PlacedSegment::start_sec)
        .def_readwrite("end_sec", &autodub::audio::PlacedSegment::end_sec)
        .def_readwrite("is_overflow", &autodub::audio::PlacedSegment::is_overflow)
        .def_readwrite("samples", &autodub::audio::PlacedSegment::samples);

    py::class_<autodub::audio::MixConfig>(m, "MixConfig")
        .def(py::init<>())
        .def_readwrite("sample_rate", &autodub::audio::MixConfig::sample_rate)
        .def_readwrite("duck_bg", &autodub::audio::MixConfig::duck_bg)
        .def_readwrite("bg_gain_db", &autodub::audio::MixConfig::bg_gain_db)
        .def_readwrite("dub_gain_db", &autodub::audio::MixConfig::dub_gain_db)
        .def_readwrite("dub_target_lufs", &autodub::audio::MixConfig::dub_target_lufs)
        .def_readwrite("duck_attenuation_db", &autodub::audio::MixConfig::duck_attenuation_db)
        .def_readwrite("overflow_duck_db", &autodub::audio::MixConfig::overflow_duck_db)
        .def_readwrite("crossfade_ms", &autodub::audio::MixConfig::crossfade_ms)
        .def_readwrite("keep_source_stem", &autodub::audio::MixConfig::keep_source_stem)
        .def_readwrite("source_stem_gain_db", &autodub::audio::MixConfig::source_stem_gain_db);

    m.def("mix_multitrack",
          [](py::array_t<float, py::array::c_style | py::array::forcecast> bg_stem,
             py::array_t<float, py::array::c_style | py::array::forcecast> source_vocal_stem,
             const std::vector<autodub::audio::PlacedSegment>& segments,
             const autodub::audio::MixConfig& cfg) {
              return vec_to_numpy(autodub::audio::mix_multitrack(
                  as_const_span(bg_stem), as_const_span(source_vocal_stem), segments, cfg));
          },
          py::arg("bg_stem"), py::arg("source_vocal_stem"),
          py::arg("segments"), py::arg("cfg") = autodub::audio::MixConfig{});

    // Timeline: FitStrategy, SpeechInterval, SilenceContext, GapMap, TimelineFitter
    py::enum_<autodub::timeline::FitStrategy>(m, "FitStrategy")
        .value("FIT_NONE", autodub::timeline::FitStrategy::FIT_NONE)
        .value("FIT_TRANSLATE", autodub::timeline::FitStrategy::FIT_TRANSLATE)
        .value("FIT_DURATION", autodub::timeline::FitStrategy::FIT_DURATION)
        .value("FIT_STRETCH", autodub::timeline::FitStrategy::FIT_STRETCH)
        .value("FIT_GAP", autodub::timeline::FitStrategy::FIT_GAP)
        .value("FIT_OVERFLOW", autodub::timeline::FitStrategy::FIT_OVERFLOW)
        .export_values();

    py::class_<autodub::timeline::SilenceContext>(m, "SilenceContext")
        .def(py::init<>())
        .def_readwrite("lead_gap_ms", &autodub::timeline::SilenceContext::lead_gap_ms)
        .def_readwrite("trail_gap_ms", &autodub::timeline::SilenceContext::trail_gap_ms)
        .def_readwrite("borrowable_ms", &autodub::timeline::SilenceContext::borrowable_ms);

    py::class_<autodub::timeline::SpeechInterval>(m, "SpeechInterval")
        .def(py::init<>())
        .def(py::init<std::string, double, double>(),
             py::arg("utt_id"), py::arg("start_sec"), py::arg("end_sec"))
        .def_readwrite("utt_id", &autodub::timeline::SpeechInterval::utt_id)
        .def_readwrite("start_sec", &autodub::timeline::SpeechInterval::start_sec)
        .def_readwrite("end_sec", &autodub::timeline::SpeechInterval::end_sec)
        .def("duration_sec", &autodub::timeline::SpeechInterval::duration_sec)
        .def("duration_ms", &autodub::timeline::SpeechInterval::duration_ms);

    py::class_<autodub::timeline::GapMap>(m, "GapMap")
        .def(py::init<const std::vector<autodub::timeline::SpeechInterval>&, double, double, double>(),
             py::arg("speech_intervals"), py::arg("media_duration_sec"),
             py::arg("min_borrow_silence_ms") = 120.0, py::arg("max_steal_ratio") = 0.40)
        .def_static("refine_vad_intervals", &autodub::timeline::GapMap::refine_vad_intervals,
                    py::arg("raw_intervals"), py::arg("media_duration_sec"),
                    py::arg("min_speech_ms") = 150.0, py::arg("min_silence_ms") = 100.0,
                    py::arg("pad_ms") = 25.0)
        .def("num_utterances", &autodub::timeline::GapMap::num_utterances)
        .def("num_gaps", &autodub::timeline::GapMap::num_gaps)
        .def("context_for_utterance", &autodub::timeline::GapMap::context_for_utterance);

    py::class_<autodub::timeline::FitterConfig>(m, "FitterConfig")
        .def(py::init<>())
        .def_readwrite("sample_rate", &autodub::timeline::FitterConfig::sample_rate)
        .def_readwrite("lock_tolerance_ms", &autodub::timeline::FitterConfig::lock_tolerance_ms)
        .def_readwrite("l3_min_ratio", &autodub::timeline::FitterConfig::l3_min_ratio)
        .def_readwrite("l3_max_ratio", &autodub::timeline::FitterConfig::l3_max_ratio)
        .def_readwrite("l3_algorithm", &autodub::timeline::FitterConfig::l3_algorithm)
        .def_readwrite("l4_min_silence_ms", &autodub::timeline::FitterConfig::l4_min_silence_ms)
        .def_readwrite("l4_max_steal_ratio", &autodub::timeline::FitterConfig::l4_max_steal_ratio)
        .def_readwrite("l5_crossfade_ms", &autodub::timeline::FitterConfig::l5_crossfade_ms)
        .def_readwrite("enable_pause_squeeze", &autodub::timeline::FitterConfig::enable_pause_squeeze)
        .def_readwrite("pause_max_ms", &autodub::timeline::FitterConfig::pause_max_ms)
        .def_readwrite("pause_target_ms", &autodub::timeline::FitterConfig::pause_target_ms)
        .def_readwrite("breath_keep_ratio", &autodub::timeline::FitterConfig::breath_keep_ratio)
        .def_readwrite("elastic_min_ratio", &autodub::timeline::FitterConfig::elastic_min_ratio)
        .def_readwrite("elastic_max_ratio", &autodub::timeline::FitterConfig::elastic_max_ratio);

    py::class_<autodub::timeline::FitResult>(m, "FitResult")
        .def_readonly("utt_id", &autodub::timeline::FitResult::utt_id)
        .def_readonly("strategy", &autodub::timeline::FitResult::strategy)
        .def_readonly("fit_ratio", &autodub::timeline::FitResult::fit_ratio)
        .def_readonly("locked_start_sec", &autodub::timeline::FitResult::locked_start_sec)
        .def_readonly("locked_end_sec", &autodub::timeline::FitResult::locked_end_sec)
        .def_readonly("synth_duration_sec", &autodub::timeline::FitResult::synth_duration_sec)
        .def_readonly("final_duration_sec", &autodub::timeline::FitResult::final_duration_sec)
        .def_readonly("borrowed_lead_ms", &autodub::timeline::FitResult::borrowed_lead_ms)
        .def_readonly("borrowed_trail_ms", &autodub::timeline::FitResult::borrowed_trail_ms)
        .def_readonly("start_drift_ms", &autodub::timeline::FitResult::start_drift_ms)
        .def_readonly("end_drift_ms", &autodub::timeline::FitResult::end_drift_ms)
        .def_readonly("needs_review", &autodub::timeline::FitResult::needs_review)
        .def_property_readonly("fitted_audio", [](const autodub::timeline::FitResult& r) {
            std::vector<float> copy = r.fitted_audio;
            return vec_to_numpy(std::move(copy));
        });

    py::class_<autodub::timeline::TimelineFitter>(m, "TimelineFitter")
        .def(py::init<autodub::timeline::FitterConfig>(), py::arg("config") = autodub::timeline::FitterConfig{})
        .def("fit_segment",
             [](const autodub::timeline::TimelineFitter& self,
                const std::string& utt_id,
                std::size_t utt_index,
                double src_start_sec,
                double src_end_sec,
                py::array_t<float, py::array::c_style | py::array::forcecast> synth_audio,
                autodub::timeline::GapMap& gap_map,
                bool was_l1_redecoded,
                bool was_l2_duration_scaled) {
                 return self.fit_segment(
                     utt_id, utt_index, src_start_sec, src_end_sec,
                     as_const_span(synth_audio), gap_map,
                     was_l1_redecoded, was_l2_duration_scaled);
             },
             py::arg("utt_id"), py::arg("utt_index"),
             py::arg("src_start_sec"), py::arg("src_end_sec"),
             py::arg("synth_audio"), py::arg("gap_map"),
             py::arg("was_l1_redecoded") = false,
             py::arg("was_l2_duration_scaled") = false);
}
