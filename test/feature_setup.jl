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

spectral_features(audio, audio_setup)

@btime spectral_features(audio, audio_setup);
