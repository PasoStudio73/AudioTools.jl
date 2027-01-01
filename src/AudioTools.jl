module AudioTools

# ---------------------------------------------------------------------------------------- #
#                                 audio related packages                                   #
# ---------------------------------------------------------------------------------------- #
using FFTW: plan_rfft, plan_brfft, plan_irfft
import DSP: resample
using DSP: rect, hanning, hamming, cosine, lanczos, triang, bartlett, bartlett_hann,
    blackman, kaiser, gaussian, digitalfilter, Lowpass, FIRWindow
using LinearAlgebra: mul!, dot, LAPACK
using Statistics: mean, std, median, quantile

# codecs for the internal audio loader
using libsndfile_jll: libsndfile
using mpg123_jll: libmpg123

# ---------------------------------------------------------------------------------------- #
#                                     abstract types                                       #
# ---------------------------------------------------------------------------------------- #
abstract type AbstractAudioFile{T<:AbstractFloat} end
abstract type AbstractFrame end

abstract type AbstractSetup{T<:AbstractFloat} end
abstract type AbstractBuffer{T<:AbstractFloat} end
abstract type AbstractResult{T<:AbstractFloat} end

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
#                                         types                                            #
# ---------------------------------------------------------------------------------------- #
# Supported audio container formats, identified by `Symbol`: `:wav`, `:flac`,
# `:ogg` (Vorbis) and `:mp3`. [`detect_format`](@ref) returns one of these from
# a file's extension and magic bytes.
const SUPPORTED_FORMATS = (:wav, :flac, :ogg, :mp3)

# Frames are processed in blocks that share the scratch memory, so that it does not grow
# with the length of the audio.
const LOUDNESS_BLOCK = 256

# A frequency range in Hz, as a tuple `(min, max)` of integers.
const FreqRange = Tuple{Int,Int}

# Lower and upper bound of a FreqRange.
get_low(fr::FreqRange) = fr[1]
get_hi(fr::FreqRange) = fr[2]

# ---------------------------------------------------------------------------------------- #
#                                        modules                                           #
# ---------------------------------------------------------------------------------------- #
export AudioFile, save
export Polyphase, Sinc
# export to_mono, normalize_peak, preemphasis, deemphasis
include("audio/utils.jl")
include("audio/resample.jl")
include("audio/libsndfile.jl")
include("audio/mpg123.jl")
include("audio/audiofile.jl")

export Rect, Hanning, Hamming, Cosine, Lanczos, Triang, Bartlett, BartlettHann
export Blackman, Povey, Point, Bohman, Kaiser, Gauss
include("windows.jl")
include("frames.jl")
include("stft/interface.jl")

export Htk, Slaney, Bark, PraatBark, Erb, LinSpace, LogSpace, Octave
include("stft/utils/scale.jl")
export Bandwidth, Area, NoNorm
include("stft/utils/norm.jl")
export Linear, Warped, Bins
include("stft/utils/domain.jl")
export Power, Magnitude
include("stft/utils/spec_norm.jl")

export Stft
include("stft/stft.jl")

export LinSpec
include("stft/lin_spec.jl")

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

export Loudness, Cochleagram
include("stft/loudness.jl")
include("stft/cochleagram.jl")

export Lpc, lpcc
include("stft/lpc.jl")

export Chroma, ChromaFBank, chroma_fbank #, hz_to_octs
export Tonnetz, SpectralContrast, PolyFeatures
include("features/chroma.jl")

# export jitter, shimmer
# include("praat/jitter.jl")
# include("praat/shimmer.jl")

export Pitch, Rapt, Pyin, Yin, Ncf, Hps, Pef, Shs, Spinet, SpecPeak, PraatAc, PraatCc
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

export speech_mask, syllables, rhythm, intensity_change, spectral_change
include("features/rhythm.jl")
export semitones, pitch_jumps, pitch_dynamics
include("features/pitch_dynamics.jl")

# voice quality statistics
export hnr, formants
include("statistics/hnr.jl")
include("statistics/formants.jl")
export PeriodMarks, period_marks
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
export voice_quality_names, VOICE_QUALITY_NAMES
include("statistics/voice_quality.jl")
export voice_dynamics, VOICE_DYNAMICS
include("features/voice_dynamics.jl")

# ---------------------------------------------------------------------------------------- #
#                                 features extraction                                      #
# ---------------------------------------------------------------------------------------- #
export FeatureSetup, spectral_features
include("feature_setup.jl")
include("spectral_features.jl")

end
