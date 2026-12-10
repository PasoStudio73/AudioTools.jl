module AudioTools

# ---------------------------------------------------------------------------------------- #
#                                 audio related packages                                   #
# ---------------------------------------------------------------------------------------- #
using Reexport

using FFTW: plan_rfft, plan_brfft
using DSP
using LinearAlgebra: mul!, LAPACK
using Statistics: mean, std, median

# codecs for the internal audio loader
using libsndfile_jll: libsndfile
using mpg123_jll: libmpg123

# reexport DSP's window functions
@reexport using DSP: rect, hanning, hamming, cosine, lanczos, triang
@reexport using DSP: bartlett, bartlett_hann, blackman

# ---------------------------------------------------------------------------------------- #
#                                     abstract types                                       #
# ---------------------------------------------------------------------------------------- #
"""
    AbstractSetup

Supertype of the immutable `info` records every stage carries.
"""
abstract type AbstractSetup end

"""
    AbstractFrame

Supertype of framed time-domain signals ([`Frames`](@ref)).
"""
abstract type AbstractFrame end

"""
    AbstractAudioFile

Supertype of loaded audio ([`AudioFile`](@ref)).
"""
abstract type AbstractAudioFile end

"""
    AbstractAudioSpectrum

Supertype of every frame-rate feature of the pipeline.
"""
abstract type AbstractAudioSpectrum end

"""
    AbstractSpectrogram <: AbstractAudioSpectrum

A time-frequency representation: a real, non-negative `frames × bins` matrix
with a frequency axis. Front ends (`Stft`, `Cwt`) and filterbank outputs
(`LinSpec`, `MelSpec`, `BarkSpec`, `ErbSpec`) are subtypes. See the
[pipeline design](@ref design) for the interface a subtype must implement.
"""
abstract type AbstractSpectrogram{T<:AbstractFloat} <: AbstractAudioSpectrum end
Base.eltype(::AbstractSpectrogram{T}) where T = T

"""
    AbstractFBank

Supertype of filterbank designs ([`FBank`](@ref)).
"""
abstract type AbstractFBank end

"""
    AbstractCepstrum <: AbstractAudioSpectrum

Cepstral coefficients (`Mfcc`, `Gtcc`).
"""
abstract type AbstractCepstrum <: AbstractAudioSpectrum end

"""
    AbstractSpectral <: AbstractAudioSpectrum

One value per frame descriptors (`Centroid`, `Rms`, ...).
"""
abstract type AbstractSpectral <: AbstractAudioSpectrum end

"""
    AbstractDelta <: AbstractAudioSpectrum

Temporal derivatives of a feature matrix (`Delta`).
"""
abstract type AbstractDelta <: AbstractAudioSpectrum end

abstract type AbstractPitchAlgo end
abstract type AbstractPitch{T<:AbstractFloat} end

# ---------------------------------------------------------------------------------------- #
#                                         types                                            #
# ---------------------------------------------------------------------------------------- #
"""
    SUPPORTED_FORMATS

Supported audio container formats, identified by `Symbol`: `:wav`, `:flac`,
`:ogg` (Vorbis) and `:mp3`. [`detect_format`](@ref) returns one of these from
a file's extension and magic bytes.
"""
const SUPPORTED_FORMATS = (:wav, :flac, :ogg, :mp3)

"""
    FreqRange

A frequency range in Hz, as a tuple `(min, max)` of integers.

```julia
fr::FreqRange = (20, 20000)
```
"""
const FreqRange = Tuple{T, T} where {T<:Int}

"""
    get_low(fr), get_hi(fr)

Lower and upper bound of a [`FreqRange`](@ref), or of any `(low, high)` real tuple
(e.g. a frequency range mapped to a perceptual scale).
"""
get_low(fr::Tuple{T,T}) where {T<:Real} = fr[1]
get_hi(fr::Tuple{T,T}) where {T<:Real}  = fr[2]

export FreqRange, get_low, get_hi

# ---------------------------------------------------------------------------------------- #
#                                        modules                                           #
# ---------------------------------------------------------------------------------------- #
export Wav, Flac, Ogg, Mp3, AudioFile, save
export Polyphase, Sinc
export detect_format, get_origin_sr, is_norm, get_path
export to_mono, normalize_peak, preemphasis, deemphasis
include("audio/utils.jl")
include("audio/resample.jl")
include("audio/libsndfile.jl")
include("audio/mpg123.jl")
include("audio/audiofile.jl")

export Frames, povey, make_window
export get_size, get_step
include("windows.jl")
include("frames.jl")

export Stft, power, magnitude, winpower, winmagnitude
export get_spec, get_freq, get_setup
include("stft/stft.jl")

export LinSpec
include("stft/lin_spec.jl")

export FBank
export htk, slaney, bark, linspace, erb, octave, logspace
export area, bandwidth, none_norm
export triangular, etsi, point, bohman, kaiser, gauss
export auditory_fbank, gammatone_fbank
include("stft/fbank.jl")

export MelSpec, BarkSpec, ErbSpec
include("stft/mel_spec.jl")

export Mfcc, Gtcc
export mlog, nlog, cubic_root, db
export dct_ortho, dct_htk, dct_plain
include("stft/mfcc.jl")

export Delta
include("stft/delta.jl")

export Centroid, Crest, Decrease, Entropy, Flatness, Flux
export Kurtosis, Rolloff, Skewness, Slope, Spread, Bandwidth
include("stft/spectral.jl")

export Chroma, ChromaFBank, chroma_fbank, hz_to_octs
export Tonnetz, SpectralContrast, PolyFeatures
include("features/chroma.jl")

export PitchTrack, Rapt, Pyin, Yin, Ncf, Hps, Lhs, Pef, SpecPeak
export get_f0, get_voiced, get_amp
include("features/pitch.jl")
include("features/common.jl")
include("features/pitch/rapt.jl")
include("features/pitch/pyin.jl")
include("features/pitch/yin.jl")
include("features/pitch/ncf.jl")
include("features/pitch/hps.jl")
include("features/pitch/lhs.jl")
include("features/pitch/pef.jl")
include("features/pitch/specpeak.jl")

export hnr, formants
include("features/voice.jl")

export speech_mask, syllables, rhythm
include("features/rhythm.jl")

# ---------------------------------------------------------------------------------------- #
#                                 features extraction                                      #
# ---------------------------------------------------------------------------------------- #
export FeatureSetup
export get_filterbank, get_cepstrum, spectral_name, get_winsize, get_winstep, get_preemph
export get_nbands, get_freqrange, get_ncoeffs, get_energy_mode, get_deltas
export get_delta_length, get_ncontrast, get_spectrals, get_nformants, get_vad, get_vad_db
export get_min_frames, get_max_length, get_pitch_algo, get_pitchrange, get_pitch_kwargs
export get_voice_quality
include("statistics/feature_setup.jl")

export spectral_features
include("statistics/spectral_features.jl")

# ---------------------------------------------------------------------------------------- #
#                                   general methods                                        #
# ---------------------------------------------------------------------------------------- #
# general
export get_data, get_setup, get_sr, get_overlap, get_nfft

end
