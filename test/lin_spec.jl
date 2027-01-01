using Test
using AudioTools
using AudioTools: get_spec
const AT = AudioTools

using MAT
using BenchmarkTools

test_files_dir() = joinpath(dirname(@__FILE__), "test_files")
test_file(filename) = joinpath(test_files_dir(), filename)

wav_file = test_file("test.wav")
mp3_file = test_file("test.mp3")

audiofile = AT.AudioFile(wav_file, resolution=Float64)
@test audiofile.sr == 16000
@test audiofile.norm == false
@test size(audiofile.data, 2) == 1

# ---------------------------------------------------------------------------- #
#                            test against matlab                               #
# ---------------------------------------------------------------------------- #
matlab_files_dir()    = joinpath(dirname(@__FILE__), "matlab_files/lin_spec")
matlab_file(filename) = joinpath(matlab_files_dir(), filename)

# aFE = audioFeatureExtractor(
#     SampleRate=fs_wav,
#     Window=hamming(512,"periodic"),
#     OverlapLength=256,
#     linearSpectrum=true);

# setExtractorParameters(
#     aFE,"linearSpectrum",
#     FrequencyRange=[100,1000],
#     SpectrumType="power",
#     WindowNormalization=true
# )

matfile = matlab_file("matlab_linspec_01.mat")
mat = MAT.matread(matfile)
mat_lin_spec = mat["features"]

stft = Stft(
    audiofile; winsize=512, winstep=256, type=Hamming, periodic=true, spectrum=Power)
lin_spec = LinSpec(stft; freqrange=(100,1000), win_norm=true)

@test isapprox(get_spec(lin_spec), mat_lin_spec)

# aFE = audioFeatureExtractor(
#     SampleRate=fs_wav,
#     Window=bartlett(256),
#     OverlapLength=128,
#     linearSpectrum=true);

# setExtractorParameters(
#     aFE,"linearSpectrum",
#     FrequencyRange=[200,800],
#     SpectrumType="magnitude",
#     WindowNormalization=false
# )

matfile = matlab_file("matlab_linspec_02.mat")
mat = MAT.matread(matfile)
mat_lin_spec = mat["features"]

stft = Stft(
    audiofile; winsize=256, winstep=128, nfft=256, type=Bartlett, periodic=false, spectrum=Magnitude)
lin_spec = LinSpec(stft; freqrange=(200,800), win_norm=false)

@test isapprox(get_spec(lin_spec), mat_lin_spec)

# aFE = audioFeatureExtractor(
#     SampleRate=fs_wav,
#     Window=hann(417,"periodic"),
#     OverlapLength=111,
#     linearSpectrum=true);

# setExtractorParameters(
#     aFE,"linearSpectrum",
#     FrequencyRange=[97,1243],
#     SpectrumType="power",
#     WindowNormalization=false
# )

matfile = matlab_file("matlab_linspec_03.mat")
mat = MAT.matread(matfile)
mat_lin_spec = mat["features"]

stft = Stft(
    audiofile; winsize=417, winstep=417-111, nfft=417, type=Hanning, periodic=false, spectrum=Power)
lin_spec = LinSpec(stft; freqrange=(97,1243), win_norm=false)

@test isapprox(get_spec(lin_spec), mat_lin_spec)

@btime LinSpec(stft; freqrange=(100,1000), win_norm=true);
# 2.692 μs (9 allocations: 21.54 KiB)
# 1.726 μs (7 allocations: 21.24 KiB)
