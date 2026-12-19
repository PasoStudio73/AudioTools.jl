using JuliaPraat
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

# p = JuliaPraat.Pitch(data, sr; method=JuliaPraat.PitchAcHanning)
# pp = JuliaPraat.to_pointprocess_cc(data, sr, p)
# jt = JuliaPraat.jitter(pp)

p = AudioTools.Pitch(data, sr; method=AudioTools.PitchAcHanning)
pp = AudioTools.to_pointprocess_cc(data, sr, p)
jt = AudioTools.jitter(pp)
sh = AudioTools.shimmer(pp, data, sr)

data = Float32.(data)

p = AudioTools.Pitch(data, sr; method=AudioTools.PitchAcHanning)
pp = AudioTools.to_pointprocess_cc(data, sr, p)
jt = AudioTools.jitter(pp)
sh = AudioTools.shimmer(pp, data, sr)

vr = JuliaPraat.voice_report(data, sr)

vr.jitter.ddp
vr.jitter.local_absolute
vr.jitter.ppq5
vr.jitter.rap
vr.jitter.local
vr.shimmer.apq11
vr.shimmer.apq5
vr.shimmer.local_dB
vr.shimmer.apq3
vr.shimmer.dda
vr.shimmer.local
