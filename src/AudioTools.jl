module AudioTools

# ---------------------------------------------------------------------------------------- #
#                                 audio related packages                                   #
# ---------------------------------------------------------------------------------------- #
using FFTW: plan_rfft, plan_brfft, plan_irfft
using DSP
using LinearAlgebra: mul!, dot, LAPACK
using Statistics: mean, std, median, quantile

# codecs for the internal audio loader
using libsndfile_jll: libsndfile
using mpg123_jll: libmpg123

# ---------------------------------------------------------------------------------------- #
#                                     abstract types                                       #
# ---------------------------------------------------------------------------------------- #
abstract type AbstractSetup{T<:AbstractFloat} end
abstract type AbstractBuffer{T<:AbstractFloat} end
abstract type AbstractResult{T<:AbstractFloat} end

abstract type AbstractAudioFile end
abstract type AbstractFrame end

abstract type AbstractWindow end

abstract type AbstractAudioSpectrum{T<:AbstractFloat} end
abstract type AbstractSpectrogram{T<:AbstractFloat} <: AbstractAudioSpectrum{T} end

abstract type AbstractScale end
abstract type AbstractNormalization end
abstract type AbstractDomain end

abstract type AbstractFBank end

abstract type AbstractEnergySource end
abstract type AbstractRectifier end
abstract type AbstractDct end

abstract type AbstractCepstrum{T<:AbstractFloat} <: AbstractAudioSpectrum{T} end
abstract type AbstractSpectral{T<:AbstractFloat} <: AbstractAudioSpectrum{T} end
abstract type AbstractDelta{T<:AbstractFloat} <: AbstractAudioSpectrum{T} end

abstract type AbstractPitchAlgo end
abstract type AbstractPitch{T<:AbstractFloat} end

abstract type AbstractPitchMethod end
# Internal: peak refinement methods of `improve_extremum` (utils/numerics.jl).
abstract type AbstractPeakInterpolation end

# ---------------------------------------------------------------------------------------- #
#                                        getters                                           #
# ---------------------------------------------------------------------------------------- #
@inline get_sr(s::AbstractSetup) = s.sr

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
const FreqRange = Tuple{Int,Int}

"""
    get_low(fr), get_hi(fr)

Lower and upper bound of a [`FreqRange`](@ref), or of any `(low, high)` tuple.
"""
get_low(fr::FreqRange) = fr[1]
get_hi(fr::FreqRange) = fr[2]

export FreqRange, get_low, get_hi

@inline tNaN(::Type{T}) where {T<:AbstractFloat} = T(NaN)
@inline half(::Type{T}) where {T<:AbstractFloat} = T(0.5)
@inline two(::Type{T}) where {T<:AbstractFloat} = T(2.0)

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

export Rect, Hanning, Hamming, Cosine, Lanczos, Triang, Bartlett, BartlettHann
export Blackman, Povey, Point, Bohman, Kaiser, Gauss
include("windows.jl")
include("frames.jl")

export Stft
export get_spec, get_freq, get_setup
include("stft/stft.jl")

export LinSpec
include("stft/lin_spec.jl")

export Htk, Slaney, Bark, PraatBark, Erb, LinSpace, LogSpace, Octave
include("stft/utils/scale.jl")
export Bandwidth, Area, NoNorm
include("stft/utils/norm.jl")
export Linear, Warped, Bins
include("stft/utils/domain.jl")
export Power, Magnitude, WinPower, WinMagnitude
include("stft/utils/spec_norm.jl")

export AuditoryFilterBank, GammatoneFilterBank
include("stft/fbank.jl")

export MelSpec, BarkSpec, ErbSpec
include("stft/mel_spec.jl")

export Mlog, Nlog, CubicRoot, Db
include("stft/utils/rectifier.jl")
export OrthoDct, HtkDct, PlainDct
include("stft/utils/dct.jl")

export Mfcc, Gtcc
include("stft/mfcc.jl")

export Energy, RawEnergy, SpecEnergy
include("stft/energy.jl")

export Delta
include("stft/delta.jl")

export Centroid, Crest, Decrease, Entropy, Flatness, Flux
export Kurtosis, Rolloff, Skewness, Slope, Spread, BandwidthSpec
include("stft/spectral.jl")
include("stft/descriptors.jl")
export Loudness
include("stft/loudness.jl")
export Cochleagram
include("stft/cochleagram.jl")
export Lpc, lpcc
include("stft/lpc.jl")

export Chroma, ChromaFBank, chroma_fbank, hz_to_octs
export Tonnetz, SpectralContrast, PolyFeatures
include("features/chroma.jl")

# export jitter, shimmer
# include("praat/jitter.jl")
# include("praat/shimmer.jl")

export Pitch, Rapt, Pyin, Yin, Ncf, Hps, Pef, Shs, Spinet, SpecPeak, PraatAc, PraatCc
export get_f0, get_voiced, get_amp
include("pitch/pitch.jl")
include("pitch/common.jl")
include("pitch/algos/rapt.jl")
include("pitch/algos/pyin.jl")
include("pitch/algos/yin.jl")
include("pitch/algos/ncf.jl")
include("pitch/algos/hps.jl")
include("pitch/algos/pef.jl")
include("pitch/algos/shs.jl")
include("pitch/algos/spinet.jl")
include("pitch/algos/specpeak.jl")
include("pitch/algos/praat.jl")

export speech_mask, syllables, rhythm
include("features/rhythm.jl")

# voice quality statistics
export hnr, formants
include("statistics/hnr.jl")
include("statistics/formants.jl")
export PeriodMarks, period_marks, get_periods
include("statistics/period_marks.jl")
include("statistics/perturbation.jl")
export jitter, JITTER_KINDS
include("statistics/jitter.jl")
export shimmer, SHIMMER_KINDS
include("statistics/shimmer.jl")
export praat_pulses, jitter_praat, shimmer_praat, breaks_praat, formants_praat
export harmonicity_praat, intensity_praat, mean_intensity_praat
export ltas_praat, ltas_mean_praat, ltas_slope_praat, ltas_max_praat
export ltas_regression_slope_praat, gne_praat
export lpc_praat, lpc_residual_praat
export voice_report_praat
include("statistics/praat_pulses.jl")
include("statistics/jitter_praat.jl")
include("statistics/shimmer_praat.jl")
include("statistics/breaks_praat.jl")
include("statistics/formants_praat.jl")
include("statistics/harmonicity_praat.jl")
include("statistics/intensity_praat.jl")
include("statistics/ltas_praat.jl")
include("statistics/lpc_praat.jl")
include("statistics/gne_praat.jl")
include("statistics/voice_report_praat.jl")
export cpp
include("statistics/cpp.jl")
export voice_quality, voice_quality_names, VOICE_QUALITY_NAMES
include("statistics/voice_quality.jl")

# ---------------------------------------------------------------------------------------- #
#                                 features extraction                                      #
# ---------------------------------------------------------------------------------------- #
export FeatureSetup, spectral_features
export get_spectrogram, get_cepstrum, spectral_name, get_winsize, get_winstep, get_preemph
export get_nbands, get_freqrange, get_ncoeffs, get_deltas
export get_delta_length, get_ncontrast, get_spectrals, get_nformants, get_maximum_formant
export get_vad, get_vad_db
export get_min_frames, get_max_length, get_pitch_algo, get_pitchrange, get_pitch_kwargs
export get_voice_quality
export get_jitter, get_shimmer, get_not_measured, get_hnr_not_measured, get_cpp_not_measured
export get_period_range, get_max_period_factor, get_max_amplitude_factor, get_min_pairs
export get_min_correlation, get_lag_range, get_hnr_periods, get_cpp_kwargs
export get_cepstrum_names, get_spectral_names, get_formant_names, get_voice_quality_names
export get_lpc_names
include("feature_setup.jl")
include("spectral_features.jl")

# ---------------------------------------------------------------------------------------- #
#                                   general methods                                        #
# ---------------------------------------------------------------------------------------- #
# general
export get_data, get_setup, get_sr, get_overlap, get_nfft

end
