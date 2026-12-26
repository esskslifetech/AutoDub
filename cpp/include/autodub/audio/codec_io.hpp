#pragma once

#include "autodub/audio/buffer.hpp"
#include <string>

namespace autodub::audio {

AudioBuffer read_audio_file(const std::string& path);
void write_audio_file(const std::string& path, const AudioBuffer& buffer, const std::string& format = "WAV");

}  // namespace autodub::audio
