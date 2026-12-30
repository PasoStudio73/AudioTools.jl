using AudioTools
const AT = AudioTools
using BenchmarkTools

sr = 16000
base_dir = joinpath(@__DIR__, "test_files")
file = "spectral_test.wav"
winsize = 512
winstep = 256
T = Float32

audio = AudioTools.AudioFile(
    joinpath(base_dir, file);
    sr,
    resolution=Float32,
    norm=true
)

stft = Stft(audio; spectrum=Power)

@btime Stft($audio);
# 450.240 μs (109 allocations: 2.53 MiB)

lin = LinSpec(stft; win_norm=false)
mel = MelSpec(stft; win_norm=false)

AT.get_spectrum(stft)
AT.get_spectrum(lin)
AT.get_spectrum(mel)

setup = AT.LoudnessSetup{T}(sr; frequency_resolution=0.1)
loud = Loudness(setup, lin)

loud = Loudness(lin)

@btime Loudness($lin)
# 22.988 ms (22 allocations: 2.50 MiB)
# 23.055 ms (21 allocations: 2.50 MiB)
# 22.646 ms (20 allocations: 2.50 MiB)
# 5.076 ms (41 allocations: 608.27 KiB)

coc = Cochleagram(stft)

@btime Cochleagram(stft)
# 6.570 ms (44 allocations: 3.05 MiB)

# julia> a.spec
# 2528-element Vector{Float32}:
#  1.6
#  2.7297628
#  5.1800756
#  3.2339532
#  ⋮
#  2.454642
#  2.8175397
#  2.2922418

# julia> loud.spec
# 2528-element Vector{Float32}:
#  1.6
#  2.7297626
#  5.1800756
#  3.2339535
#  ⋮
#  2.4546416
#  2.8175378
#  2.2922413