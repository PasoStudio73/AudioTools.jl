# ---------------------------------------------------------------------------------------- #
#                                    frequency scales                                      #
# ---------------------------------------------------------------------------------------- #
# Scale types are singletons passed as a type (`Htk`, not `Htk()`), like the window,
# rectifier and DCT types. Every scale defines a pair of scalar maps:
#   warp(S, f)   Hz → scale units
#   unwarp(S, m) scale units → Hz, the inverse of `warp`
# and `band_edges` places the bands from them: evenly spaced in scale units,
# mapped back to Hz. Broadcast the maps over arrays: `warp.(Htk, freqs)`.
#
# The freqrange convention depends on the scale:
#   Htk, Slaney, Bark,       freqrange gives the two outer band edges
#   PraatBark, Erb
#   LinSpace, LogSpace       freqrange gives the first and last band centre (audioFlux),
#                            the outer edges are one band step beyond
#   Octave                   only the low end is used (rounded to the nearest bin)
#
# LinSpace, LogSpace, Erb and Octave follow audioFlux's
# src/filterbank/auditory_filterBank.c (MIT licence, Copyright (c) 2023 libAudioFlux).

"""
    Htk <: AbstractScale

HTK mel scale, `m = 2595 log10(1 + f/700)` (MATLAB's `"oshaughnessy"`, librosa's
`htk=True`). The frequency range gives the outer band edges.
"""
struct Htk <: AbstractScale end

"""
    Slaney <: AbstractScale

Slaney's mel scale (Auditory Toolbox): linear below 1 kHz, `m = 3f/200`, and
logarithmic above, `m = 15 + 27 ln(f/1000) / ln(6.4)`. librosa's default and
MATLAB's `"slaney"`. The frequency range gives the outer band edges.
"""
struct Slaney <: AbstractScale end

"""
    Bark <: AbstractScale

Traunmüller's bark scale, `z = 26.81f/(1960 + f) - 0.53`, with the corrections
`z + 0.15(2 - z)` below 2 bark and `z + 0.22(z - 20.1)` above 20.1 bark
(MATLAB's `hz2bark`). Used by [`BarkSpec`](@ref). The frequency range gives the
outer band edges.
"""
struct Bark <: AbstractScale end

"""
    PraatBark <: AbstractScale

Praat's (Schroeder's) bark scale, `z = 7 asinh(f/650)` (`NUMhertzToBark`), used by
[`Loudness`](@ref) and [`excitation_praat`](@ref). The frequency range gives the
outer band edges.
"""
struct PraatBark <: AbstractScale end

"""
    Erb <: AbstractScale

Glasberg–Moore ERB-rate scale, `e = 21.3654 log10(1 + 0.004368f)` (audioFlux `ERB`).
It places triangular or window-shaped bands; [`ErbSpec`](@ref) uses gammatone
filters instead. The frequency range gives the outer band edges.
"""
struct Erb <: AbstractScale end

"""
    LinSpace <: AbstractScale

Linearly spaced bands (audioFlux `LINSPACE`). The frequency range gives the first
and last band *centre*; the outer edges are one band step beyond. Needs at least
2 bands.
"""
struct LinSpace <: AbstractScale end

"""
    LogSpace <: AbstractScale

Geometrically spaced bands, evenly spaced in `log2(f/440)` (audioFlux `LOG`). The
frequency range gives the first and last band *centre*; the outer edges are one
band step beyond. Needs a positive low frequency and at least 2 bands.
"""
struct LogSpace <: AbstractScale end

"""
    Octave{B} <: AbstractScale

Musical scale with `B` bands per octave anchored on 440 Hz, `m = B log2(f/440)`
(audioFlux `OCTAVE`, the grid of a constant-Q transform; `Octave` alone: `B = 12`,
semitones). The low end of the frequency range is rounded to the nearest bin and
`nbands` consecutive bins follow; the high end is ignored. `B` must be an integer
in `4:48`, and the low frequency positive.

```julia
fb = auditory_fbank(16000; scale=Octave, freqrange=(55, 8000), nbands=84)      # semitones
fb = auditory_fbank(16000; scale=Octave{24}, freqrange=(55, 8000), nbands=96)  # quarter
```
"""
struct Octave{B} <: AbstractScale end

# ---------------------------------------------------------------------------------------- #
#                                   warp and unwarp                                        #
# ---------------------------------------------------------------------------------------- #
# Scalar maps between Hz and scale units. They keep the float type of their argument
# (constants are converted to it), so `warp.(Htk, x)` of a Vector{Float32} is a
# Vector{Float32}. An integer argument is converted to Float64.
warp(S::Type{<:AbstractScale}, f::Integer) = warp(S, float(f))
unwarp(S::Type{<:AbstractScale}, m::Integer) = unwarp(S, float(m))

warp(::Type{Htk}, f::T) where {T<:AbstractFloat} = 2595 * log10(1 + f / 700)
unwarp(::Type{Htk}, m::T) where {T<:AbstractFloat} = 700 * (exp10(m / 2595) - 1)

# linear part 3f/200 below 1 kHz (= 15 mel), logarithmic with step ln(6.4)/27 above
warp(::Type{Slaney}, f::T) where {T<:AbstractFloat} =
    f < 1000 ? 3f / 200 : 15 + log(f / 1000) / T(log(6.4) / 27)
unwarp(::Type{Slaney}, m::T) where {T<:AbstractFloat} =
    m < 15 ? 200m / 3 : 1000 * exp(T(log(6.4) / 27) * (m - 15))

function warp(::Type{Bark}, f::T) where {T<:AbstractFloat}
    z = T(26.81) * f / (1960 + f) - T(0.53)
    z < 2 && return z + T(0.15) * (2 - z)
    z > T(20.1) && return z + T(0.22) * (z - T(20.1))
    return z
end
function unwarp(::Type{Bark}, z::T) where {T<:AbstractFloat}
    # undo the corrections: below 2 bark z = 0.85z₀ + 0.3, above 20.1 z = 1.22z₀ - 4.422
    z = z < 2 ? (z - T(0.3)) / T(0.85) : z > T(20.1) ? (z + T(4.422)) / T(1.22) : z
    return 1960 * (z + T(0.53)) / (T(26.28) - z)
end

# Praat's NUMhertzToBark (asinh written out, as Praat) and NUMbarkToHertz
function warp(::Type{PraatBark}, f::T) where {T<:AbstractFloat}
    r = f / 650
    return 7 * log(r + sqrt(1 + r * r))
end
unwarp(::Type{PraatBark}, z::T) where {T<:AbstractFloat} = 650 * sinh(z / 7)

warp(::Type{Erb}, f::T) where {T<:AbstractFloat} = T(21.3654) * log10(1 + T(0.004368) * f)
unwarp(::Type{Erb}, e::T) where {T<:AbstractFloat} =
    (exp10(e / T(21.3654)) - 1) / T(0.004368)

warp(::Type{LinSpace}, f::T) where {T<:AbstractFloat} = f
unwarp(::Type{LinSpace}, f::T) where {T<:AbstractFloat} = f

warp(::Type{LogSpace}, f::T) where {T<:AbstractFloat} = log2(f / 440)
unwarp(::Type{LogSpace}, m::T) where {T<:AbstractFloat} = 440 * exp2(m)

# bare `Octave`: 12 bins per octave
warp(::Type{Octave}, f::T) where {T<:AbstractFloat} = warp(Octave{12}, f)
unwarp(::Type{Octave}, m::T) where {T<:AbstractFloat} = unwarp(Octave{12}, m)
warp(::Type{Octave{B}}, f::T) where {B,T<:AbstractFloat} = B * log2(f / 440)
unwarp(::Type{Octave{B}}, m::T) where {B,T<:AbstractFloat} = 440 * exp2(m / B)

# ---------------------------------------------------------------------------------------- #
#                                       band edges                                         #
# ---------------------------------------------------------------------------------------- #
# band_edges(S, T, freqrange, nbands) -> Vector{T}
# The nbands + 2 band edges in Hz: edge k+1 is the centre of band k, edges k and k+2
# its lower and upper limits. Computed in Float64, returned as T.

# outer edges given (Htk, Slaney, Bark, PraatBark, Erb): nbands + 2 points evenly spaced in
# scale units between the two ends of the range
function band_edges(
    S::Type{<:AbstractScale},
    ::Type{T},
    hz::FreqRange,
    nbands::Int
) where {T<:AbstractFloat}
    nbands ≥ 1 || throw(ArgumentError("nbands must be ≥ 1, got $nbands"))
    lo, hi = warp(S, get_low(hz)), warp(S, get_hi(hz))
    return T[unwarp(S, m) for m in range(lo, hi; length=nbands + 2)]
end

# first and last centre given (LinSpace, LogSpace): the range is extended by one
# band step on each side
function band_edges(
    S::Type{<:Union{LinSpace,LogSpace}},
    ::Type{T},
    hz::FreqRange,
    nbands::Int
) where {T<:AbstractFloat}
    nbands ≥ 2 || throw(ArgumentError("$(nameof(S)) needs at least 2 bands, got $nbands"))
    S === LogSpace && get_low(hz) ≤ 0 && throw(ArgumentError(
        "LogSpace needs a positive low frequency, got $(get_low(hz))"))
    lo, hi = warp(S, get_low(hz)), warp(S, get_hi(hz))
    step = (hi - lo) / (nbands - 1)
    return T[unwarp(S, m) for m in range(lo - step, hi + step; length=nbands + 2)]
end

# Octave: consecutive bins from the one nearest to the low end, minus one for the
# lower edge of the first band
band_edges(::Type{Octave}, ::Type{T}, hz::FreqRange, nbands::Int) where {T<:AbstractFloat} =
    band_edges(Octave{12}, T, hz, nbands)

function band_edges(
    S::Type{Octave{B}},
    ::Type{T},
    hz::FreqRange,
    nbands::Int
) where {B,T<:AbstractFloat}
    B isa Integer && 4 ≤ B ≤ 48 || throw(ArgumentError(
        "Octave{B} needs an integer B in 4:48, got $B"))
    get_low(hz) > 0 || throw(ArgumentError(
        "Octave needs a positive low frequency, got $(get_low(hz))"))
    nbands ≥ 1 || throw(ArgumentError("nbands must be ≥ 1, got $nbands"))
    first = round(warp(S, get_low(hz))) - 1
    return T[unwarp(S, first + k) for k in 0:nbands+1]
end
