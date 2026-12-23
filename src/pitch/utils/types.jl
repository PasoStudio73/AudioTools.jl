# Pitch analysis: translation of Praat's Sound_to_Pitch.cpp (autocorrelation and
# cross-correlation methods) and Pitch.cpp (Viterbi path finder).
#
# Reference: P. Boersma (1993): "Accurate short-term analysis of the fundamental frequency
# and the harmonics-to-noise ratio of a sampled sound." Proc. Institute of Phonetic
# Sciences 17: 97–110.
#
# The analysis computes in T whatever the setup's float type: the candidates are
# maxima of a sinc-interpolated correlation, located by Brent's method, whose tolerance
# is `sqrt(eps(T))` times the index into the lag buffer (lag + half its length), about
# 0.2% of the period in Float32, as large as the jitter it feeds. The outputs are
# converted to `T` at the end.

# ---------------------------------------------------------------------------------------- #
#                                   periodicity methods                                    #
# ---------------------------------------------------------------------------------------- #
"""
    AcHanning <: AbstractPitchMethod

Autocorrelation with a Hanning window of 3 periods of the pitch floor, Praat's
`To Pitch (ac)` (the default of [`PitchSetup`](@ref)).

See also [`AcGaussian`](@ref), [`CcNormal`](@ref), [`CcAccurate`](@ref).
"""
struct AcHanning <: AbstractPitchMethod end

"""
    AcGaussian <: AbstractPitchMethod

Autocorrelation with a Gaussian window of 6 periods of the pitch floor, Praat's
`To Pitch (ac)` with "very accurate" on, and the method of `To Harmonicity (ac)`.

See also [`AcHanning`](@ref), [`CcNormal`](@ref), [`CcAccurate`](@ref).
"""
struct AcGaussian <: AbstractPitchMethod end

"""
    CcNormal <: AbstractPitchMethod

Forward cross-correlation over 1 period of the pitch floor, Praat's `To Pitch (cc)`.

See also [`CcAccurate`](@ref), [`AcHanning`](@ref), [`AcGaussian`](@ref).
"""
struct CcNormal <: AbstractPitchMethod end

"""
    CcAccurate <: AbstractPitchMethod

Forward cross-correlation with a deeper sinc interpolation of the peaks, Praat's
`To Pitch (cc)` with "very accurate" on, and the method of `To Harmonicity (cc)`.

See also [`CcNormal`](@ref), [`AcHanning`](@ref), [`AcGaussian`](@ref).
"""
struct CcAccurate <: AbstractPitchMethod end

# periods of the pitch floor in the nominal analysis window
@inline periods_per_window(::Union{Type{AcHanning},Type{AcGaussian}}) = 3
@inline periods_per_window(::Union{Type{CcNormal},Type{CcAccurate}}) = 1
# the Gaussian window is physically twice as long as the nominal window
@inline window_factor(::Type{AcGaussian}) = 2
@inline window_factor(::Type{M}) where {M<:AbstractPitchMethod} = 1
# peak refinement of the candidates
@inline brent_peak(::Union{Type{AcHanning},Type{CcNormal}}) = SincPeak{70}()
@inline brent_peak(::Union{Type{AcGaussian},Type{CcAccurate}}) = SincPeak{700}()
# part of the window over which the correlation is computed and interpolated
@inline interpolation_depth(::Type{AcHanning}) = 0.5
@inline interpolation_depth(::Type{AcGaussian}) = 0.25
@inline interpolation_depth(::Union{Type{CcNormal},Type{CcAccurate}}) = 1.0
# duration of the sound needed per frame: the cross-correlation reaches one longest period
# beyond the window
@inline framing_duration(
    ::Union{Type{AcHanning},Type{AcGaussian}}, ::Int, dt_window::T
) where {T<:AbstractFloat} = dt_window
@inline framing_duration(
    ::Union{Type{CcNormal},Type{CcAccurate}}, pitch_low::Int, dt_window::T
) where {T<:AbstractFloat} = 1.0 / pitch_low + dt_window
# Praat refines only the voiced candidates of the Hanning method; for the others every
# candidate after the first (the unvoiced one) is refined
@inline refine_candidate(::Type{AcHanning}, frequency::T) where {T<:AbstractFloat} = frequency > 0.0
@inline refine_candidate(::Type{M}, ::T) where {T<:AbstractFloat,M<:AbstractPitchMethod} = true