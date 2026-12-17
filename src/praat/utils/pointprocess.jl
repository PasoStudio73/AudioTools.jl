# ---------------------------------------------------------------------------------------- #
#                                       PointProcess                                       #
# ---------------------------------------------------------------------------------------- #
# A sorted sequence of time points (s), e.g. glottal closure instants as returned by
# [`to_pointprocess_cc`](@ref). Fields: `xmin`, `xmax` (time domain) and `t` (the points).
struct PointProcess
    xmin::Float64
    xmax::Float64
    t::Vector{Float64}
end

PointProcess(xmin::Real, xmax::Real) = PointProcess(Float64(xmin), Float64(xmax), Float64[])

Base.length(pp::PointProcess) = length(pp.t)

function Base.show(io::IO, pp::PointProcess)
    print(io, "PointProcess(", length(pp), " points in [", pp.xmin, ", ", pp.xmax, "] s)")
end

# Praat's PointProcess_getLowIndex: index of the last point <= t (0 if none).
function _low_index(t::Vector{Float64}, data::Real)
    n = length(t)
    (n == 0 || data < t[1]) && return 0
    data >= t[n] && return n
    return searchsortedlast(t, data)
end

# Praat's PointProcess_getHighIndex: index of the first point >= t (n+1 if none).
function _high_index(t::Vector{Float64}, data::Real)
    n = length(t)
    n == 0 && return 0
    data <= t[1] && return 1
    data > t[n] && return n + 1
    return searchsortedfirst(t, data)
end

"Insert `t` keeping the points sorted; an exact duplicate is not added (Praat's `PointProcess_addPoint`)."
function add_point!(pp::PointProcess, t::Real)
    isnan(t) && throw(ArgumentError("cannot add a point at an undefined time"))
    pts = pp.t
    if isempty(pts) || t >= pts[end]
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
    tmin >= tmax ? (pp.xmin, pp.xmax) : (Float64(tmin), Float64(tmax))
end

_window_points(pp::PointProcess, tmin, tmax) = (_high_index(pp.t, tmin), _low_index(pp.t, tmax))

# ---------------------------------------------------------------------------------------- #
#                              pulse detection: sound & pitch                              #
# ---------------------------------------------------------------------------------------- #
# Praat's Pitch_getVoicedIntervalAfter; `pv` holds pitch values with NaN for unvoiced frames.
function _voiced_interval_after(pa::SampledAxis, pv::Vector{Float64}, after::Float64)
    n = pa.nx
    ileft = x_to_high_index(pa, after)
    ileft > n && return false, 0.0, 0.0
    ileft = max(ileft, 1)
    while ileft <= n && isnan(pv[ileft])
        ileft += 1
    end
    ileft > n && return false, 0.0, 0.0
    iright = ileft
    while iright <= n && !isnan(pv[iright])
        iright += 1
    end
    iright -= 1
    tleft = index_to_x(pa, ileft) - 0.5 * pa.dx
    tright = index_to_x(pa, iright) + 0.5 * pa.dx
    tleft >= pa.xmax - 0.5 * pa.dx && return false, 0.0, 0.0
    tleft = max(tleft, pa.xmin)
    tright = min(tright, pa.xmax)
    tright <= after && return false, 0.0, 0.0
    return true, tleft, tright
end

# Praat's findExtremum_3 for a mono signal, including both maxima and minima:
# real-valued index (1-based within data[i0:i0+n-1]) of the largest absolute extremum.
function _find_extremum_3(data::Vector{Float64}, i0::Int, n::Int)
    n <= 0 && return 0.0
    n == 1 && return 1.0
    if n == 2
        xl = abs(data[i0]); xr = abs(data[i0+1])
        return xl > xr ? 1.0 : xl < xr ? 2.0 : 1.5
    end
    imin = 1; imax = 1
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
    minimum == maximum && return 0.5 * (n + 1.0)
    iextr = abs(minimum) > abs(maximum) ? imin : imax
    iextr == 1 && return 1.0
    iextr == n && return Float64(n)
    vm = data[i0+iextr-1]; vl = data[i0+iextr-2]; vr = data[i0+iextr]
    return iextr + 0.5 * (vr - vl) / (2 * vm - vl - vr)
end

function _sound_find_extremum(data::Vector{Float64}, a::SampledAxis, tmin::Float64, tmax::Float64)
    imin = max(1, x_to_low_index(a, tmin))
    imax = min(x_to_high_index(a, tmax), a.nx)
    iext = _find_extremum_3(data, imin, imax - imin + 1)
    return iext != 0.0 ? a.x1 + (imin - 1 + iext - 1) * a.dx : 0.5 * (tmin + tmax)
end

# Praat's Sound_findMaximumCorrelation; returns (correlation, tout, peak).
function _sound_find_maximum_correlation(data::Vector{Float64}, a::SampledAxis, t1::Float64, window_length::Float64,
                                         tmin2::Float64, tmax2::Float64, tout::Float64)
    maximum_correlation = -1.0
    r1_best = NaN; r3_best = NaN; ir = NaN
    r1 = 0.0; r2 = 0.0; r3 = 0.0
    peak = 0.0
    half = 0.5 * window_length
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
            if 1 <= i1 <= nx && 1 <= i2 <= nx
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
        if r2 > maximum_correlation && r2 >= r1 && r2 >= r3
            r1_best = r1
            maximum_correlation = r2
            r3_best = r3
            ir = Float64(ileft2 - 1)
            peak = local_peak
        end
    end
    if maximum_correlation > -1.0
        interpolated = NaN
        d2r = 2.0 * maximum_correlation - r1_best - r3_best
        if d2r != 0.0
            dr = 0.5 * (r3_best - r1_best)
            interpolated = maximum_correlation + 0.5 * dr * dr / d2r
            ir += dr / d2r
        end
        peak_time = t1 + (ir - ileft1) * a.dx
        if peak_time >= tmin2 && peak_time <= tmax2
            tout = peak_time
            isnan(interpolated) || (maximum_correlation = interpolated)
        else
            middle_distance = sqrt(max(0.0, (tmin2 - t1) * (tmax2 - t1)))
            tout = tmin2 < t1 ? t1 - middle_distance : t1 + middle_distance
            r3 > maximum_correlation && (maximum_correlation = r3)
        end
    end
    return maximum_correlation, tout, peak
end

# ---------------------------------------------------------------------------------------- #
#                                       statistics                                         #
# ---------------------------------------------------------------------------------------- #
"""
    mean_period(pp; tmin=0, tmax=0, shortest_period=1e-4, longest_period=0.02, max_period_factor=1.3)

Mean duration (s) of the qualifying periods (Praat's `PointProcess: Get mean period...`).
"""
function mean_period(pp::PointProcess; tmin::Real = 0.0, tmax::Real = 0.0, shortest_period::Real = 1e-4,
                     longest_period::Real = 0.02, max_period_factor::Real = 1.3)
    tmin, tmax = _autowindow(pp, tmin, tmax)
    first, last = _window_points(pp, tmin, tmax)
    n = 0; s = 0.0
    for i in first:last-1
        if _is_period(pp.t, i, Float64(shortest_period), Float64(longest_period), Float64(max_period_factor))
            n += 1
            s += pp.t[i+1] - pp.t[i]
        end
    end
    return n > 0 ? s / n : NaN
end

function _is_period(t::Vector{Float64}, ileft::Int, pmin::Float64, pmax::Float64, maxfactor::Float64)
    n = length(t)
    iright = ileft + 1
    (ileft < 1 || iright > n) && return false
    pmin == pmax && return true
    interval = t[iright] - t[ileft]
    (interval <= 0.0 || interval < pmin || interval > pmax) && return false
    (isnan(maxfactor) || maxfactor < 1.0) && return true
    prev = ileft <= 1 ? NaN : t[ileft] - t[ileft-1]
    next = iright >= n ? NaN : t[iright+1] - t[iright]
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
    pitch::Pitch
) where {T<:AbstractFloat}
    xs = Vector{Float64}(data)
    a = SampledAxis(T, length(data), sr)
    pa = _pitch_axis(pitch)
    pv = pitch_values(pitch)
    f0_at(t) = sampled_value_at(pv, pa, t)
    pp = PointProcess(a.xmin, a.xmax)
    global_peak = isempty(xs) ? 0.0 : maximum(abs, xs)
    t = pitch.xmin
    added_right = -1e308
    while true
        ok, tleft, tright = _voiced_interval_after(pa, pv, t)
        ok || break
        tmiddle = 0.5 * (tleft + tright)
        f0middle = f0_at(tmiddle)
        isnan(f0middle) && break
        tmax = _sound_find_extremum(xs, a, tmiddle - 0.5 / f0middle, tmiddle + 0.5 / f0middle)
        add_point!(pp, tmax)
        tsave = tmax
        while true
            f0 = f0_at(tmax)
            isnan(f0) && break
            correlation, tmax, peak = _sound_find_maximum_correlation(xs, a, tmax, 1.0 / f0,
                                                                      tmax - 1.25 / f0, tmax - 0.8 / f0, tmax)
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
            correlation, tmax, peak = _sound_find_maximum_correlation(xs, a, tmax, 1.0 / f0,
                                                                      tmax + 0.8 / f0, tmax + 1.25 / f0, tmax)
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
        t = tright
    end
    return pp
end