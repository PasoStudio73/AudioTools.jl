# ---------------------------------------------------------------------------------------- #
#                                  filterbank design domain                                #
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
