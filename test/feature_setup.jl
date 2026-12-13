using Test
using AudioTools

using BenchmarkTools

sr = 16000
base_dir = joinpath(@__DIR__, "test_files")
file = "spectral_test.wav"

audio_setup = FeatureSetup(
    sr;
    spectrogram=MelSpec,
    # filterbank
    nbands=26,
    scale=Htk,
    norm=Bandwidth,
    domain=Linear,
    window=Bartlett,
    freqrange=(0, sr ÷ 2),
    # mfcc
    cepstrum=Mfcc,
    ncoeffs=20,
    rect=Mlog, # Mlog, Nlog, CubicRoot, Db
    dither=0.0,
    dct=OrthoDct, # OrthoDct, HtkDct, PlainDct
    lifter=0,
    lifter_offset=0,
    first=0,
    energy_source=RawEnergy, # RawEnergy, SpecEnergy
    top_db=-Inf,
    # deltas
    deltas=1,
    delta_length=9,
    ## source TODO
    # spectrals
    spectrals=[
        AudioTools.BandwidthSpec, AudioTools.Centroid, AudioTools.Crest, AudioTools.Decrease,
        AudioTools.Entropy, AudioTools.Flatness, AudioTools.Flux, AudioTools.Kurtosis,
        AudioTools.Rolloff, AudioTools.Skewness, AudioTools.Slope, AudioTools.Spread
    ],
    # vad
    vad=true,
    vad_db=30.0,
    min_frames=10,
)

audio = AudioTools.AudioFile(
    joinpath(base_dir, file);
    sr,
    resolution=Float32,
    norm=true
)

stft = Stft(
    audio;
    winsize=get_winsize(audio_setup),
    winstep=get_winstep(audio_setup),
    nfft=get_nfft(audio_setup)
)

# bands = get_spectrogram(audio_setup)(
#     stft;
#     nbands=get_nbands(audio_setup),
#     freqrange=get_freqrange(audio_setup)
# )

# @btime AudioTools.cepstrum(bands; ncoeffs=20);

AuditoryFilterBank(stft; scale=Htk)

# @btime AudioTools.auditory_fbank(stft);

# 20.219 μs (791 allocations: 83.89 KiB)
# 20.647 μs (792 allocations: 83.91 KiB)
# 20.976 μs (792 allocations: 83.91 KiB)
# 6.626 μs (55 allocations: 57.19 KiB)
# 5.477 μs (39 allocations: 30.26 KiB)

spectral_features(audio, audio_setup)

@btime spectral_features(audio, audio_setup);
# 3.263 ms (941 allocations: 3.56 MiB)
# 3.265 ms (941 allocations: 3.56 MiB)
# 3.197 ms (941 allocations: 3.56 MiB)
# 10.429 ms (131682 allocations: 5.51 MiB)
# 11.098 ms (131684 allocations: 5.51 MiB)
# 3.385 ms (226 allocations: 3.51 MiB)
# 3.430 ms (223 allocations: 3.50 MiB)
# 3.413 ms (218 allocations: 3.71 MiB)
# 3.239 ms (218 allocations: 3.71 MiB)