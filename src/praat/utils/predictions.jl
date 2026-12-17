# ---------------------------------------------------------------------------------------- #
#                         linear prediction and polynomial roots                           #
# ---------------------------------------------------------------------------------------- #
# Praat's `Sampled_getValueAtX`: value at `x` of a sampled function whose undefined samples
# are `NaN`, linearly interpolated from the nearest sample towards its neighbour.
function sampled_value_at(
    values::AbstractVector{T},
    a::SampledAxis{T},
    x::T;
    interpolate::Bool=true
) where {T<:AbstractFloat}
    (x < a.xmin || x > a.xmax) && return NaN
    n = a.nx
    if !interpolate
        i = round_tie_up(x_to_index(a, x))
        return 1 <= i <= n ? Float64(values[i]) : NaN
    end
    index_real = x_to_index(a, x)
    left = floor(Int, index_real)
    phase = index_real - left
    if phase < 0.5
        near, far = left, left + 1
    else
        near, far = left + 1, left
        phase = 1.0 - phase
    end
    (near < 1 || near > n) && return NaN
    nv = Float64(values[near])
    isnan(nv) && return NaN
    (far < 1 || far > n) && return nv
    fv = Float64(values[far])
    isnan(fv) && return nv
    return nv + phase * (fv - nv)
end