#include "autodub/audio/codec_io.hpp"

#include <sndfile.h>
#include <stdexcept>
#include <vector>

namespace autodub::audio {

AudioBuffer read_audio_file(const std::string& path) {
    SF_INFO sfinfo{};
    SNDFILE* infile = sf_open(path.c_str(), SFM_READ, &sfinfo);
    if (!infile) {
        throw std::runtime_error("libsndfile failed to open file for reading: " + path +
                                 " (" + sf_strerror(nullptr) + ")");
    }
    const std::size_t total_samples =
        static_cast<std::size_t>(sfinfo.frames) * static_cast<std::size_t>(sfinfo.channels);
    std::vector<float> samples(total_samples, 0.0f);
    const sf_count_t read_frames = sf_readf_float(infile, samples.data(), sfinfo.frames);
    sf_close(infile);
    samples.resize(static_cast<std::size_t>(read_frames) * static_cast<std::size_t>(sfinfo.channels));
    return AudioBuffer(std::move(samples), sfinfo.samplerate, sfinfo.channels);
}

void write_audio_file(const std::string& path, const AudioBuffer& buffer, const std::string& format) {
    SF_INFO sfinfo{};
    sfinfo.samplerate = buffer.sample_rate();
    sfinfo.channels = buffer.channels();
    if (format == "FLAC" || path.ends_with(".flac")) {
        sfinfo.format = SF_FORMAT_FLAC | SF_FORMAT_PCM_16;
    } else {
        sfinfo.format = SF_FORMAT_WAV | SF_FORMAT_PCM_16;
    }

    SNDFILE* outfile = sf_open(path.c_str(), SFM_WRITE, &sfinfo);
    if (!outfile) {
        throw std::runtime_error("libsndfile failed to open file for writing: " + path +
                                 " (" + sf_strerror(nullptr) + ")");
    }
    sf_writef_float(outfile, buffer.data(), static_cast<sf_count_t>(buffer.num_frames()));
    sf_write_sync(outfile);
    sf_close(outfile);
}

}  // namespace autodub::audio
