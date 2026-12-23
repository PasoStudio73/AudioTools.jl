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

pitch = PitchTrack(
    audio,
    Hps;
    winsize,
    winstep,
    pitchrange=(40, 450)
)

d32 = get_data(audio)
data = Float64.(d32)

@btime PitchTrack(audio, Ncf; winsize, winstep, pitchrange=(40, 450))
# 7.460 ms (43 allocations: 2.52 MiB)

new_pitch = Pitch(data, sr)
# Pitch{Float32}(4044 frames, dt = 0.01 s, 1909 voiced, ceiling = 600.0 Hz)

@btime Pitch(data, sr)
# 99.488 ms (21947 allocations: 10.18 MiB)
# 98.773 ms (21947 allocations: 10.18 MiB)
# 74.247 ms (12362 allocations: 9.15 MiB)
# 73.213 ms (12362 allocations: 9.15 MiB)
# 71.960 ms (12362 allocations: 9.15 MiB)
# 70.531 ms (12362 allocations: 9.15 MiB)
# 71.038 ms (12359 allocations: 4.21 MiB)
# 70.219 ms (8031 allocations: 1.45 MiB) # Float64
# 70.960 ms (12360 allocations: 4.21 MiB) # Float32
# 70.377 ms (8034 allocations: 6.39 MiB)
# 70.191 ms (8031 allocations: 1.45 MiB)
# 70.022 ms (8031 allocations: 1.45 MiB)
# 68.891 ms (8046 allocations: 1.45 MiB)
# 67.788 ms (8050 allocations: 1.46 MiB)
# 68.338 ms (6540 allocations: 1.39 MiB)

# Pitch{AcHanning,Float64}
#   Frames:      2155
#   Voiced:      1048
#   Time range:  0.0 - 40.474 s
#   Time step:   0.0188 s
#   Ceiling:     450.0 Hz
#   F0 range:    48.5 - 330.7 Hz

setup = AudioTools.PitchSetup(sr;)
axis = AudioTools.BufferAxis(data, sr)
# julia> axis.dx
# 6.25e-5
win = AudioTools.PitchWindow(setup, axis.dx)

w = AudioTools.make_window(Float64, Hanning, 10, false)

win = AudioTools.hanning_window(Float64, 10)

# step by step
# 305.252 ns (15 allocations: 336 bytes) empty
# 116.404 ns (0 allocations: 0 bytes) typed PitchSetup
# 318.366 μs (49 allocations: 178.27 KiB) PitchBuffer
# 118.149 ns (0 allocations: 0 bytes) pitchbuffer empty
# 5.794 ns (0 allocations: 0 bytes) use $
# 8.165 ns (0 allocations: 0 bytes) first part of pitchbuffer
# 994.700 ns (3 allocations: 16.95 KiB) frame_times
# 78.735 μs (2 allocations: 16.91 KiB) mean_data
# 264.661 μs (2 allocations: 16.91 KiB) global_peak
# 76.237 μs (2 allocations: 16.91 KiB) @inbounds @fastmath @simd
# 127.680 μs (30 allocations: 100.62 KiB) buffer_setup OK
# 78.303 μs (30 allocations: 63.93 KiB) float32
# 172.814 μs (30 allocations: 164.66 KiB) acgaussian
# 85.049 μs (26 allocations: 54.70 KiB) ccnormal
# 84.752 μs (26 allocations: 54.70 KiB) ccaccurate
# 203.035 μs (49 allocations: 178.27 KiB) PitchBuffer @code_typewarn pass
# 69.549 ms (6514 allocations: 919.05 KiB) pitch frame
# 200.290 μs (49 allocations: 178.27 KiB) empty
# 209.824 μs (49 allocations: 178.27 KiB) until local mean
# 874.021 μs (49 allocations: 178.27 KiB) local mean
# 2.376 ms (49 allocations: 178.27 KiB) local peak
# 6.608 ms (49 allocations: 178.27 KiB) mul!
# 5.747 ms (55 allocations: 210.47 KiB) FFTW.MEASURE
# 6.099 ms (49 allocations: 178.27 KiB) revert