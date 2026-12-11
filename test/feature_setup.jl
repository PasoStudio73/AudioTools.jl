using Test
using AudioTools

using BenchmarkTools

sr = 16000
base_dir = joinpath(@__DIR__, "test_files")
file = "spectral_test.wav"

fs = FeatureSetup(sr)

audio = AudioTools.AudioFile(
    joinpath(base_dir, file);
    sr,
    resolution=Float32,
    norm=true
)

spectral_features(audio, fs)

# @btime spectral_features(audio, fs);
# 3.263 ms (941 allocations: 3.56 MiB)
# 3.265 ms (941 allocations: 3.56 MiB)
# 3.197 ms (941 allocations: 3.56 MiB)