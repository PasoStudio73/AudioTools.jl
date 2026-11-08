using Test
using AudioTools
const AT = AudioTools

using BenchmarkTools
using InteractiveUtils

test_files_dir() = joinpath(dirname(@__FILE__), "..", "test_files")
test_file(filename) = joinpath(test_files_dir(), filename)

wav_file = test_file("test.wav")

audiofile = AT.AudioFile(wav_file; sr=8000, norm=false)
x32 = get_data(audiofile)
sr = get_sr(audiofile)

AT.PitchTrack(x32, sr, Rapt; n_cands=10)