# ---------------------------------------------------------------------------------------- #
#                         scale convertions                          #
# ---------------------------------------------------------------------------------------- #
struct Htk <: AbstractScale end
struct Slaney <: AbstractScale end
struct Bark <: AbstractScale end
struct Erb <: AbstractScale end
struct LinSpace <: AbstractScale end
struct LogSpace <: AbstractScale end
struct Octave{b} <: AbstractScale end

# ---------------------------------------------------------------------------------------- #
#                         scale convertions functions                          #
# ---------------------------------------------------------------------------------------- #
"""
    htk

Mel scale of HTK, `2595 log10(1 + f/700)` (MATLAB's `"oshaughnessy"`).
Pass as `scale=htk` to [`auditory_fbank`](@ref) or [`MelSpec`](@ref).
`htk(T, freqrange, nbands)` returns the `nbands + 2` band edges in Hz;
`htk(hz)` maps frequencies to mel.
"""
function band_edges(
    ::Type{Htk},
    ::Type{T},
    hz::FreqRange,
    nbands::Int
) where {T<:AbstractFloat}
    melrange = @. 2595 * log10(1 + T.(hz) / 700)
    melvec = LinRange(get_low(melrange), get_hi(melrange), nbands + 2)  
    return @. 700 * (exp10(melvec / 2595) - 1)
end

"""
    slaney

Slaney's mel scale (linear below 1 kHz, logarithmic above; librosa's
default, MATLAB's `"slaney"`). Pass as `scale=slaney`. Same call forms as
[`htk`](@ref).
"""
function band_edges(
    ::Type{Slaney},
    ::Type{T},
    hz::FreqRange,
    nbands::Int
) where {T<:AbstractFloat}
    lin_step = T(200 / 3)
    cp_mel = T(1000 / lin_step)
    logstep = T(log(6.4) / 27)
    hz_T = T.(hz)
    melrange = @. ifelse(hz_T < 1000, hz_T / lin_step,
        log(hz_T * T(0.001)) / logstep + cp_mel)
    melvec = LinRange(get_low(melrange), get_hi(melrange), nbands + 2)
    return @. ifelse(melvec < cp_mel, melvec * lin_step,
        1000 * exp(logstep * (melvec - cp_mel)))
end

"""
    bark

Traunmüller's bark scale with the corrections below 2 and above 20.1 bark
(MATLAB's `"bark"`). Used by [`BarkSpec`](@ref); same call forms as [`htk`](@ref).
"""
function band_edges(
    ::Type{Bark},
    ::Type{T},
    hz::FreqRange,
    nbands::Int
) where {T<:AbstractFloat}
    bark_val = @. 26.81 * hz / (1960 + hz) - 0.53
    barkrange = map(x -> x < 2 ?
        0.85 * x + 0.3 :
        x > 20.1 ?
            1.22 * x - 4.422 :
            x, bark_val
    )
    barkvec = LinRange(get_low(barkrange), get_hi(barkrange), nbands + 2)
    # inverse of the Traunmüller corrections: (x - 0.3)/0.85 below 2 bark,
    # (x + 4.422)/1.22 above 20.1 bark
    bark2 = map(x -> x < 2 ?
        (x - 0.3) / 0.85 :
        x > 20.1 ?
            (x + 0.22 * 20.1) / 1.22 :
            x, barkvec
    )
    return @. T(1960 * (bark2 + 0.53) / (26.28 - bark2))
end

# The four scales below follow audioFlux (src/filterbank/auditory_filterBank.c).
# For `linspace`, `octave` and `logspace` the frequency range gives the first
# and last band *centre* (audioFlux's convention); the two outer edges are one
# band step beyond. For `erb` the range gives the outer edges like `htk`.

"""
    erb

Glasberg–Moore ERB-rate scale `21.3654 log10(1 + 0.004368 f)` used to place
triangular (or window-shaped) filters (audioFlux `ERB`). Pass as `scale=erb`.
[`ErbSpec`](@ref) uses gammatone filters instead; this scale gives the
triangular variant. Same call forms as [`htk`](@ref).
"""
function band_edges(
    ::Type{Erb},
    ::Type{T},
    hz::FreqRange,
    nbands::Int
) where {T<:AbstractFloat}
    a = T(21.3654)
    erbrange = @. a * log10(1 + T(hz) * T(0.004368))
    erbvec = LinRange(get_low(erbrange), get_hi(erbrange), nbands + 2)
    return @. (exp10(erbvec / a) - 1) / T(0.004368)
end

"""
    linspace

Linearly spaced band centres between the two ends of the frequency range
(audioFlux `LINSPACE`). Pass as `scale=linspace` to [`auditory_fbank`](@ref)
or [`MelSpec`](@ref). Same call forms as [`htk`](@ref).
"""
function band_edges(
    ::Type{LinSpace},
    ::Type{T},
    hz::FreqRange,
    nbands::Int
) where {T<:AbstractFloat}
    lo, hi = T(get_low(hz)), T(get_hi(hz))
    nbands ≥ 2 || throw(ArgumentError("linspace needs at least 2 bands"))
    step = (hi - lo) / (nbands - 1)
    return collect(LinRange(lo - step, hi + step, nbands + 2))
end

"""
    logspace

Geometrically spaced band centres between the two ends of the frequency
range (audioFlux `LOG`). Pass as `scale=logspace`. Same call forms as
[`htk`](@ref).
"""
function band_edges(
    ::Type{LogSpace},
    ::Type{T},
    hz::FreqRange,
    nbands::Int
) where {T<:AbstractFloat}
    get_low(hz) > 0 || throw(ArgumentError("the logspace scale needs a positive low frequency"))
    nbands ≥ 2 || throw(ArgumentError("logspace needs at least 2 bands"))
    lo, hi = log2(get_low(hz) / 440), log2(get_hi(hz) / 440)
    step = (hi - lo) / (nbands - 1)
    return T[440 * 2.0^v for v in LinRange(lo - step, hi + step, nbands + 2)]
end

"""
    octave

Musical scale with `bins_per_octave` bands per octave anchored on 440 Hz
(audioFlux `OCTAVE`, the grid of a constant-Q transform): the low end of the
frequency range is rounded to the nearest bin and `nbands` consecutive bins
follow; the high end is ignored. Pass as `scale=octave` together with the
`bins_per_octave` keyword of [`auditory_fbank`](@ref).
"""
function band_edges(
    ::Type{Octave},
    type::Type{T},
    hz::FreqRange,
    nbands::Int
) where {T<:AbstractFloat}
    band_edges(Octave{12}, type, hz, nbands)
end
function band_edges(
    ::Type{Octave{B}},
    ::Type{T},
    hz::FreqRange,
    nbands::Int
) where {B,T<:AbstractFloat}
    get_low(hz) > 0 || throw(ArgumentError("the octave scale needs a positive low frequency"))
    4 ≤ B ≤ 48 || throw(ArgumentError("B must be in 4:48, got $B"))
    b = B
    low = round(b * log2(get_low(hz) / 440)) - 1
    return T[440 * 2.0^((low + k) / b) for k in 0:nbands+1]
end





# these functions are exclusively used in case of `domain = :warped`
@inline warp(::Type{Htk}, hz::AbstractVector{T}) where {T<:AbstractFloat} =
    @. 2595 * log10(1 + hz / 700)

function warp(::Type{Slaney}, hz::AbstractVector{T}) where {T<:AbstractFloat}
    lin_step = 200 / 3
    return @. ifelse(hz < 1000, hz / lin_step,
        log(hz * 0.001) / (log(6.4) / 27) + (1000 / lin_step))  
end

@inline warp(::Type{Bark}, hz::AbstractVector{T}) where {T<:AbstractFloat} =
    @. 26.81 * hz / (1960 + hz) - 0.53


@inline warp(::Type{LinSpace}, hz::AbstractVector{T}) where {T<:AbstractFloat} = hz


@inline warp(::Type{Erb}, hz::AbstractVector{T}) where {T<:AbstractFloat} = @. 21.3654 * log10(1 + hz * 0.004368)

@inline warp(::Type{Octave}, hz::AbstractVector{T}) where {T<:AbstractFloat} = warp{Octave{12}, hz}
@inline warp(::Type{Octave{B}}, hz::AbstractVector{T}) where {B,T<:AbstractFloat} = @. B * log2(hz / 440)


@inline warp(::Type{LogSpace}, hz::AbstractVector{T}) where {T<:AbstractFloat} = @. log2(hz / 440)