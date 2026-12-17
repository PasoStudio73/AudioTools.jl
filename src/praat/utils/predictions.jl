# ---------------------------------------------------------------------------------------- #
#                         linear prediction and polynomial roots                           #
# ---------------------------------------------------------------------------------------- #
# Praat's `Sampled_getValueAtX`: value at `x` of a sampled function whose undefined samples
# are `NaN`, linearly interpolated from the nearest sample towards its neighbour.
function sampled_value_at(
    values::AbstractVector{T},
    axis::SampledAxis{T},
    x::T;
    interpolate::Bool=true
) where {T<:AbstractFloat}
    (x < axis.xmin || x > axis.xmax) && return T(NaN)
    n = axis.nx
    if !interpolate
        i = round_tie_up(x_to_index(axis, x))
        return 1 ≤ i ≤ n ? values[i] : T(NaN)
    end
    index_real = x_to_index(axis, x)
    left = floor(Int, index_real)
    phase = index_real - left
    if phase < 0.5
        near, far = left, left + 1
    else
        near, far = left + 1, left
        phase = one(T) - phase
    end
    (near < 1 || near > n) && return T(NaN)
    nv = values[near]
    isnan(nv) && return T(NaN)
    (far < 1 || far > n) && return nv
    fv = values[far]
    isnan(fv) && return nv

    return nv + phase * (fv - nv)
end