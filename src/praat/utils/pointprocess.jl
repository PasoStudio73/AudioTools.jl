# ---------------------------------------------------------------------------------------- #
#                                       PointProcess                                       #
# ---------------------------------------------------------------------------------------- #
# A sorted sequence of time points (s), e.g. glottal closure instants as returned by
# [`to_pointprocess_cc`](@ref). Fields: `xmin`, `xmax` (time domain) and `t` (the points).
struct PointProcess{T<:AbstractFloat}
    xmin::T
    xmax::T
    t::Vector{T}

    function PointProcess(
        ::Type{T},
        xmin::Real,
        xmax::Real,
        t::Vector{<:Real},
    ) where {T<:AbstractFloat}
        new{T}(
            xmin,
            xmax,
            t
        )
    end
end

PointProcess(xmin::T, xmax::T) where {T<:AbstractFloat} = PointProcess(T, xmin, xmax, T[])

Base.length(pp::PointProcess) = length(pp.t)

function Base.show(io::IO, pp::PointProcess)
    print(io, "PointProcess(", length(pp), " points in [", pp.xmin, ", ", pp.xmax, "] s)")
end

# Praat's PointProcess_getLowIndex: index of the last point ≤ t (0 if none).
function _low_index(t::Vector{T}, data::Real) where {T<:AbstractFloat}
    n = length(t)
    (n == 0 || data < t[1]) && return 0
    data ≥ t[n] && return n
    return searchsortedlast(t, data)
end

# Praat's PointProcess_getHighIndex: index of the first point ≥ t (n+1 if none).
function _high_index(t::Vector{T}, data::Real) where {T<:AbstractFloat}
    n = length(t)
    n == 0 && return 0
    data ≤ t[1] && return 1
    data > t[n] && return n + 1
    return searchsortedfirst(t, data)
end

"Insert `t` keeping the points sorted; an exact duplicate is not added (Praat's `PointProcess_addPoint`)."
function add_point!(pp::PointProcess{T}, t::T) where {T<:AbstractFloat}
    isnan(t) && throw(ArgumentError("cannot add a point at an undefined time"))
    pts = pp.t
    if isempty(pts) || t ≥ pts[end]
        push!(pts, t)
    else
        left = _low_index(pts, t)
        if left == 0 || pts[left] != t
            insert!(pts, left + 1, t)
        end
    end
    return pp
end

function _autowindow(pp::PointProcess, tmin, tmax)
    tmin ≥ tmax ? (pp.xmin, pp.xmax) : (tmin, tmax)
end

_window_points(pp::PointProcess, tmin, tmax) = (_high_index(pp.t, tmin), _low_index(pp.t, tmax))

# ---------------------------------------------------------------------------------------- #
#                              pulse detection: sound & pitch                              #
# ---------------------------------------------------------------------------------------- #
# Praat's Pitch_getVoicedIntervalAfter; `pv` holds pitch values with NaN for unvoiced frames.
function _voiced_interval_after(
    axis::SampledAxis{T},
    pv::Vector{T},
    after::T
) where {T<:AbstractFloat}
    n = axis.nx
    ileft = x_to_high_index(axis, after)
    ileft > n && return false, zero(T), zero(T)
    ileft = max(ileft, 1)
    while ileft ≤ n && isnan(pv[ileft])
        ileft += 1
    end
    ileft > n && return false, zero(T), zero(T)
    iright = ileft
    while iright ≤ n && !isnan(pv[iright])
        iright += 1
    end
    iright -= 1
    tleft = index_to_x(axis, ileft) - 0.5 * axis.dx
    tright = index_to_x(axis, iright) + 0.5 * axis.dx
    tleft ≥ axis.xmax - 0.5 * axis.dx && return false, zero(T), zero(T)
    tleft = max(tleft, axis.xmin)
    tright = min(tright, axis.xmax)
    tright ≤ after && return false, zero(T), zero(T)
    return true, tleft, tright
end

# Praat's findExtremum_3 for a mono signal, including both maxima and minima:
# real-valued index (1-based within data[i0:i0+n-1]) of the largest absolute extremum.
function _find_extremum_3(
    data::Vector{T},
    i0::Int,
    n::Int
) where {T<:AbstractFloat}
    n ≤ 0 && return zero(T)
    n == 1 && return one(T)
    if n == 2
        xl = abs(data[i0])
        xr = abs(data[i0+1])
        return xl > xr ? one(T) : xl < xr ? T(2) : T(1.5)
    end
    imin = 1
    imax = 1
    minimum = maximum = data[i0]
    @inbounds for i in 2:n
        v = data[i0+i-1]
        if v < minimum
            minimum = v; imin = i
        end
        if v > maximum
            maximum = v; imax = i
        end
    end
    minimum == maximum && return T(0.5 * (n + 1.0))
    iextr = abs(minimum) > abs(maximum) ? imin : imax
    iextr == 1 && return one(T)
    iextr == n && return n
    vm = data[i0+iextr-1]; vl = data[i0+iextr-2]; vr = data[i0+iextr]
    return T(iextr + 0.5 * (vr - vl) / (2 * vm - vl - vr))
end

function _sound_find_extremum(
    data::Vector{T},
    a::SampledAxis{T},
    tmin::T,
    tmax::T
) where {T<:AbstractFloat}
    imin = max(1, x_to_low_index(a, tmin))
    imax = min(x_to_high_index(a, tmax), a.nx)
    iext = _find_extremum_3(data, imin, imax - imin + 1)
    return iext != 0.0 ?
        a.x1 + (imin - one(T) + iext - one(T)) * a.dx :
        T(0.5) * (tmin + tmax)
end

# Praat's Sound_findMaximumCorrelation; returns (correlation, tout, peak).
function _sound_find_maximum_correlation(
    data::Vector{T},
    a::SampledAxis{T},
    t1::T,
    window_length::T,
    tmin2::T,
    tmax2::T,
) where {T<:AbstractFloat}
    maximum_correlation = T(-1.0)
    r1_best = T(NaN)
    r3_best = T(NaN)
    ir = T(NaN)
    r1 = zero(T)
    r2 = zero(T)
    r3 = zero(T)
    peak = zero(T)
    half = T(0.5) * window_length
    ileft1 = x_to_nearest_index(a, t1 - half)
    iright1 = x_to_nearest_index(a, t1 + half)
    ileft2min = x_to_low_index(a, tmin2 - half)
    ileft2max = x_to_high_index(a, tmax2 - half)
    nx = a.nx

    
    @inbounds for ileft2 in ileft2min:ileft2max
        norm1 = 0.0; norm2 = 0.0; product = 0.0
        local_peak = 0.0
        i2 = ileft2
        for i1 in ileft1:iright1
            if 1 ≤ i1 ≤ nx && 1 ≤ i2 ≤ nx
                amp1 = data[i1]; amp2 = data[i2]
                norm1 += amp1 * amp1
                norm2 += amp2 * amp2
                product += amp1 * amp2
                local_peak = max(local_peak, abs(amp2))
            end
            i2 += 1
        end
        r1 = r2
        r2 = r3
        r3 = (norm1 == 0.0 || norm2 == 0.0) ? 0.0 : product / sqrt(norm1 * norm2)
        if r2 > maximum_correlation && r2 ≥ r1 && r2 ≥ r3
            r1_best = r1
            maximum_correlation = T(r2)
            r3_best = r3
            ir = ileft2 - 1
            peak = local_peak
        end
    end

    if maximum_correlation > -1.0
        interpolated = T(NaN)
        d2r = 2.0 * maximum_correlation - r1_best - r3_best
        if d2r != 0.0
            dr = 0.5 * (r3_best - r1_best)
            interpolated = maximum_correlation + 0.5 * dr * dr / d2r
            ir += dr / d2r
        end
        peak_time = t1 + (ir - ileft1) * a.dx
        if peak_time ≥ tmin2 && peak_time ≤ tmax2
            tout = peak_time
            isnan(interpolated) || (maximum_correlation = T(interpolated))
        else
            middle_distance = sqrt(max(0.0, (tmin2 - t1) * (tmax2 - t1)))
            tout = tmin2 < t1 ? t1 - middle_distance : t1 + middle_distance
            r3 > maximum_correlation && (maximum_correlation = T(r3))
        end
    end

    return maximum_correlation, T(tout), peak
end

# ---------------------------------------------------------------------------------------- #
#                                       statistics                                         #
# ---------------------------------------------------------------------------------------- #
"""
    mean_period(pp; tmin=0, tmax=0, shortest_period=1e-4, longest_period=0.02, max_period_factor=1.3)

Mean duration (s) of the qualifying periods (Praat's `PointProcess: Get mean period...`).
"""
function mean_period(
    pp::PointProcess{T};
    tmin::T,
    tmax::T,
    shortest_period::T,
    longest_period::T,
    max_period_factor::T
) where {T<:AbstractFloat}
    tmin, tmax = _autowindow(pp, tmin, tmax)
    first, last = _window_points(pp, tmin, tmax)
    n = 0; s = 0.0
    for i in first:last-1
        if _is_period(pp.t, i, shortest_period, longest_period, max_period_factor)
            n += 1
            s += pp.t[i+1] - pp.t[i]
        end
    end
    return n > 0 ? s / n : NaN
end

function _is_period(
    t::Vector{T},
    ileft::Int,
    pmin::T,
    pmax::T,
    maxfactor::T
) where {T<:AbstractFloat}
    n = length(t)
    iright = ileft + 1
    (ileft < 1 || iright > n) && return false
    pmin == pmax && return true
    interval = t[iright] - t[ileft]
    (interval ≤ 0.0 || interval < pmin || interval > pmax) && return false
    (isnan(maxfactor) || maxfactor < 1.0) && return true
    prev = ileft ≤ 1 ? NaN : t[ileft] - t[ileft-1]
    next = iright ≥ n ? NaN : t[iright+1] - t[iright]
    pf = !isnan(prev) && prev > 0 ? interval / prev : NaN
    nf = !isnan(next) && next > 0 ? interval / next : NaN
    isnan(pf) && isnan(nf) && return true
    !isnan(pf) && pf > 0 && pf < 1 && (pf = 1 / pf)
    !isnan(nf) && nf > 0 && nf < 1 && (nf = 1 / nf)
    (!isnan(pf) && pf > maxfactor && !isnan(nf) && nf > maxfactor) && return false
    return true
end

# ---------------------------------------------------------------------------------------- #
#                                      point process                                       #
# ---------------------------------------------------------------------------------------- #
"""
    to_pointprocess_cc(data, sr, pitch::Pitch) -> PointProcess

Glottal pulse (period) detection by waveform cross-correlation, guided by a pitch contour
(Praat's `Sound & Pitch: To PointProcess (cc)`). For every voiced interval, the first pulse
is the absolute extremum near the interval's middle; further pulses are found to the left
and right by maximizing the correlation with the previous period.
"""
function to_pointprocess_cc(
    data::AbstractVector{T},
    sr::Int,
    pitch::Pitch{T}
) where {T<:AbstractFloat}
    axis = SampledAxis(T, length(data), sr)
    pa = _pitch_axis(pitch)
    pv = pitch_values(pitch)
    f0_at(t) = sampled_value_at(pv, pa, t)
    pp = PointProcess(axis.xmin, axis.xmax)
    global_peak = isempty(data) ? zero(T) : maximum(abs, data)
    t = pitch.xmin
    added_right = -1e308
    while true
        ok, tleft, tright = _voiced_interval_after(pa, pv, t)
        ok || break
        tmiddle = T(0.5 * (tleft + tright))
        f0middle = f0_at(tmiddle)
        isnan(f0middle) && break
        tmax = _sound_find_extremum(
            data,
            axis,
            tmiddle - T(0.5) / f0middle,
            tmiddle + T(0.5) / f0middle
        )
        add_point!(pp, tmax)
        tsave = tmax

        while true
            f0 = f0_at(tmax)
            isnan(f0) && break
            correlation, tmax, peak = _sound_find_maximum_correlation(
                data,
                axis,
                tmax,
                one(T) / f0,
                tmax - T(1.25) / f0,
                tmax - T(0.8) / f0
            )
            correlation == -1.0 && (tmax -= 1.0 / f0)
            if tmax < tleft
                if correlation > 0.7 && peak > 0.023333 * global_peak && tmax - added_right > 0.8 / f0
                    add_point!(pp, tmax)
                end
                break
            end
            if correlation > 0.3 && (peak == 0.0 || peak > 0.01 * global_peak)
                tmax - added_right > 0.8 / f0 && add_point!(pp, tmax)
            end
        end
        tmax = tsave

        while true
            f0 = f0_at(tmax)
            isnan(f0) && break
            correlation, tmax, peak = _sound_find_maximum_correlation(
                data,
                axis,
                tmax,
                one(T) / f0,
                tmax + T(0.8) / f0,
                tmax + T(1.25) / f0
            )
            correlation == -1.0 && (tmax += 1.0 / f0)
            if tmax > tright
                if correlation > 0.7 && peak > 0.023333 * global_peak
                    add_point!(pp, tmax)
                    added_right = tmax
                end
                break
            end
            if correlation > 0.3 && (peak == 0.0 || peak > 0.01 * global_peak)
                add_point!(pp, tmax)
                added_right = tmax
            end
        end
        t = T(tright)
    end
    return pp
end