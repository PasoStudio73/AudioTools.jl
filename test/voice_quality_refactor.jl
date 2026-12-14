using Test
using AudioTools

using BenchmarkTools

sr = 16000
base_dir = joinpath(@__DIR__, "test_files")
file = "spectral_test.wav"

audio = AudioTools.AudioFile(joinpath(base_dir, file); sr, resolution=Float32, norm=true)
pitch = PitchTrack(audio, Rapt; winsize=512, winstep=256)
stft = Stft(audio; winsize=512, winstep=256, nfft=512)

stats = voice_quality(get_data(audio), pitch, get_spec(stft))
@btime voice_quality(get_data(audio), pitch, get_spec(stft));
# 20.050 ms (2970 allocations: 8.66 MiB)
