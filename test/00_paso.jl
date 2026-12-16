# using JuliaPraat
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

p = Pitch(data, sr; method=PitchAcHanning)
# pp = to_pointprocess_cc(x, fs, p)
# # detected pulses coincide with the true pulse centres
# matched = count(t -> minimum(abs.(pp.t .- t)) < 0.5 / fs + 1e-9 + 1 / fs, times)
# @test matched >= length(times) - 2
# jt = JuliaPraat.jitter(pp)
