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

data = get_data(audio)
data = Float64.(data)

@btime PitchTrack(audio, Ncf; winsize, winstep, pitchrange=(40, 450))
# 7.460 ms (43 allocations: 2.52 MiB)

new_pitch = Pitch(data, sr)
# Pitch{Float32}(4044 frames, dt = 0.01 s, 1909 voiced, ceiling = 600.0 Hz)

@btime Pitch(data, sr)
# 99.488 ms (21947 allocations: 10.18 MiB)
# 98.773 ms (21947 allocations: 10.18 MiB)
# 74.247 ms (12362 allocations: 9.15 MiB)
# 73.213 ms (12362 allocations: 9.15 MiB)