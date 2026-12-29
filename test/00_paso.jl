using AudioTools
using BenchmarkTools

sr = 16000
base_dir = joinpath(@__DIR__, "test_files")
file = "spectral_test.wav"
winsize = 512
winstep = 256

audio = AudioTools.AudioFile(
    joinpath(base_dir, file);
    sr,
    resolution=Float32,
    norm=true
)

stft = Stft(audio)
lin = LinSpec(stft)
mel = MelSpec(stft)

loud = Loudness(lin)

@btime Loudness(lin)
# 22.988 ms (22 allocations: 2.50 MiB)
