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

stft = Stft(audio; spectrum=Magnitude)

@btime Stft($audio);
# 450.240 μs (109 allocations: 2.53 MiB)
# 838.208 μs (110 allocations: 5.03 MiB)

lin = LinSpec(stft; win_norm=true)
mel = MelSpec(stft; win_norm=true)

loud = Loudness(lin)

@btime Loudness(lin)
# 22.988 ms (22 allocations: 2.50 MiB)
