# ---------------------------------------------------------------------------------------- #
#                                 filterbank normalization                                 #
# ---------------------------------------------------------------------------------------- #
# Normalization types are singletons passed as a type (`Area`, not `Area()`),
# like the window, scale, rectifier and DCT types. Each one defines
#   norm_weights(N, filterbank, bw) -> Vector: the divisor of every band
# and `normalize!` divides every row (band) of the filterbank by its weight.
# The spectral bandwidth descriptor is `BandwidthSpec`, so `Bandwidth` is free here.

"""
    Bandwidth <: AbstractNormalization

Divides every band by half its bandwidth, the distance between its lower and upper
edges. A triangle of peak 1 then has unit area in Hz, so wide high-frequency bands
do not collect more energy than narrow low ones. MATLAB `Normalization="bandwidth"`
(the `designAuditoryFilterBank` default), librosa `norm="slaney"`.
"""
struct Bandwidth <: AbstractNormalization end

"""
    Area <: AbstractNormalization

Divides every band by its area, the sum of its weights, so that every band sums
to 1 over the frequency grid. MATLAB `Normalization="area"`.
"""
struct Area <: AbstractNormalization end

"""
    NoNorm <: AbstractNormalization

No normalization: every band keeps a peak of 1. MATLAB `Normalization="none"`,
librosa `norm=None`.
"""
struct NoNorm <: AbstractNormalization end

# ---------------------------------------------------------------------------------------- #
#                                      normalize!                                          #
# ---------------------------------------------------------------------------------------- #
# norm_weights(N, filterbank, bw) -> Vector{T}, one divisor per band
# `filterbank` is `nbands x nbins`, `bw` the bandwidth of every band in Hz
@inline norm_weights(
    ::Type{Bandwidth},
    ::AbstractMatrix{T},
    bw::AbstractVector{T}
) where {T<:AbstractFloat} =
    bw ./ 2
@inline norm_weights(
    ::Type{Area},
    filterbank::AbstractMatrix{T},
    ::AbstractVector{T}
) where {T<:AbstractFloat} =
    vec(sum(filterbank; dims=2))

"""
    normalize!(N::Type{<:AbstractNormalization}, filterbank::AbstractMatrix, bw::AbstractVector)
        -> filterbank

Normalize the `nbands x nbins` `filterbank` in place with [`Bandwidth`](@ref),
[`Area`](@ref) or [`NoNorm`](@ref); `bw` is the bandwidth of every band in Hz.
A band whose weight is zero (an empty band) is left unchanged instead of
becoming `NaN`.

Throws a `DimensionMismatch` if `bw` does not have one entry per band.
"""
@inline normalize!(
    ::Type{NoNorm},
    filterbank::AbstractMatrix{T},
    ::AbstractVector{T}
) where {T<:AbstractFloat} =
    filterbank

function normalize!(
    N::Type{<:AbstractNormalization},
    filterbank::AbstractMatrix{T},
    bw::AbstractVector{T}
) where {T<:AbstractFloat}
    length(bw) == size(filterbank, 1) || throw(DimensionMismatch(
        "bw has $(length(bw)) entries but the filterbank has $(size(filterbank, 1)) bands"))
    w = norm_weights(N, filterbank, bw)
    # w is a column: band k (row k) is divided by w[k]; a zero weight divides by 1
    @. filterbank /= ifelse(iszero(w), one(T), w)
    return filterbank
end
