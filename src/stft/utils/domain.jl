# ---------------------------------------------------------------------------------------- #
#                                 filterbank design domain                                 #
# ---------------------------------------------------------------------------------------- #
# Domain types are singletons passed as a type (`Warped`, not `Warped()`), like the
# window, scale and normalization types. The domain chooses how the bands are drawn
# between their edges; the edges and centres themselves come from the scale and are
# the same in every domain.
#   Linear, Warped   triangles on the exact edge frequencies, straight in Hz or in
#                    scale units: `design_axis(D, S, f)` maps the frequencies `f`
#                    (Hz) to that axis
#   Bins             any window, drawn on the grid bins nearest to the edges

"""
    Linear <: AbstractDomain

Triangular bands designed in Hz: every band rises linearly in frequency from its
lower edge to its centre and falls linearly to its upper edge. MATLAB
`FilterBankDesignDomain="linear"` (the default), librosa and HTK mel filterbanks.
"""
struct Linear <: AbstractDomain end

"""
    Warped <: AbstractDomain

Triangular bands designed in the units of the scale (mel, bark, ...): every band is
a straight-line triangle in those units, so in Hz its sides are curved. MATLAB
`FilterBankDesignDomain="warped"`.
"""
struct Warped <: AbstractDomain end

"""
    Bins <: AbstractDomain

Bands drawn on the grid bins nearest to their edges, as audioFlux does: band `k`
takes the rising half of a symmetric window from the bin nearest its lower edge to
the bin nearest its centre, and the falling half from there to the bin nearest its
upper edge. Any window shape works: `Bartlett` gives audioFlux's `ETSI` triangles,
`Hanning`, `Hamming`, `Blackman`, `Bohman`, `Kaiser`, `Gauss` its window styles,
`Rect` flat bands and `Point` a single bin per band.

Unlike [`Linear`](@ref), the band shape follows the bin indices, not the exact edge
frequencies: on a coarse grid neighbouring bands can share their edge bins exactly.
"""
struct Bins <: AbstractDomain end

# design_axis(D, S, f) -> AbstractVector: frequencies `f` in Hz mapped to the axis on
# which the bands of domain D are linear; `Linear` returns `f` itself, without copying
@inline design_axis(
    ::Type{Linear},
    ::Type{<:AbstractScale},
    f::AbstractVector{T}
) where {T<:AbstractFloat} = f
@inline design_axis(
    ::Type{Warped},
    S::Type{<:AbstractScale},
    f::AbstractVector{T}
) where {T<:AbstractFloat} = warp.(S, f)

# ---------------------------------------------------------------------------------------- #
#                                      band design                                         #
# ---------------------------------------------------------------------------------------- #
# Both return the `nbands x length(grid)` filterbank for the `nbands + 2` band `edges`
# (Hz), evaluated on the ascending frequency `grid` (Hz).

# Triangular bands on the exact edge frequencies (MATLAB designAuditoryFilterBank,
# librosa): band k rises from edges[k] to 1 at edges[k+1] and falls to edges[k+2],
# linearly on the axis of the domain D (Hz for Linear, scale units for Warped).
function _triangles(
    D::Type{<:AbstractDomain},
    S::Type{<:AbstractScale},
    edges::AbstractVector{T},
    grid::AbstractVector{T}
) where {T<:AbstractFloat}
    nbands, nbins = length(edges) - 2, length(grid)
    # p[k]: first grid bin above edge k. `warp` is increasing, so the bins are the same
    # on every axis: find them in Hz. An inner edge at the top of the grid (a last band
    # centred on sr/2, as LinSpace and LogSpace give for freqrange = (.., sr÷2)) has
    # none: its rise then runs to the last bin.
    p = [searchsortedlast(grid, e) + 1 for e in edges]
    p[end] = min(p[end], nbins)

    e = design_axis(D, S, edges)
    x = design_axis(D, S, grid)
    filterbank = zeros(T, nbands, nbins)
    @inbounds for k in 1:nbands
        for j in p[k]:p[k+1]-1      # rising side
            filterbank[k, j] = (x[j] - e[k]) / (e[k+1] - e[k])
        end
        for j in p[k+1]:p[k+2]-1    # falling side
            filterbank[k, j] = (e[k+2] - x[j]) / (e[k+2] - e[k+1])
        end
    end
    return filterbank
end

# Window-shaped bands on the grid bins nearest to the edges (audioFlux styles).
function _window_bands(
    window::Type{<:AbstractWindow},
    edges::AbstractVector{T},
    grid::AbstractVector{T}
) where {T<:AbstractFloat}
    bins = _nearest_bins(grid, edges)
    filterbank = zeros(T, length(edges) - 2, length(grid))
    for k in axes(filterbank, 1)
        _window_band!(filterbank, k, window, bins[k], bins[k+1], bins[k+2])
    end
    return filterbank
end

# design_bands(D, S, window, edges, grid): the filterbank of domain D
# Linear and Warped draw triangles only; Bins takes any window
function design_bands(
    D::Type{<:Union{Linear,Warped}},
    S::Type{<:AbstractScale},
    window::Type{<:AbstractWindow},
    edges::AbstractVector{T},
    grid::AbstractVector{T}
) where {T<:AbstractFloat}
    window === Bartlett || throw(ArgumentError(
        "the $(nameof(D)) domain designs triangular bands (window=Bartlett), " *
        "got $window; use domain=Bins for other window shapes"))
    return _triangles(D, S, edges, grid)
end

design_bands(
    ::Type{Bins},
    ::Type{<:AbstractScale},
    window::Type{<:AbstractWindow},
    edges::AbstractVector{T},
    grid::AbstractVector{T}
) where {T<:AbstractFloat} = _window_bands(window, edges, grid)

