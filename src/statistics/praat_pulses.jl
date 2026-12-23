# ---------------------------------------------------------------------------------------- #
#                                 praat glottal pulses                                     #
# ---------------------------------------------------------------------------------------- #
# Glottal pulses of a `Pitch`, the shared input of [`jitter_praat`](@ref) and
# [`shimmer_praat`](@ref): a translation of Praat's `Sound & Pitch: To PointProcess (cc)`
# (Pitch_to_PointProcess.cpp), ported from JuliaPraat (voice.jl, utils/sampled.jl).
#
# Pulse times are kept in Float64 whatever the signal type: jitter is a difference of
# consecutive periods, a few microseconds, and Float32 times near 1 s are only resolved
# to 6e-8 s.

# ---------------------------------------------------------------------------------------- #
#                                  sampled time axis                                       #
# ---------------------------------------------------------------------------------------- #
# A regularly sampled axis (Praat's `Sampled`): `nx` samples of step `dx`, sample `i`
# centred at `x1 + (i - 1) dx`, domain `[xmin, xmax]`.
struct _PrAxis
    nx::Int
    dx::Float64
    x1::Float64
    xmin::Float64
    xmax::Float64
end

# Axis of a sound of `n` samples at `sr` Hz starting at time 0 (Praat's convention: sample
# `i` is centred at `(i - 0.5) / sr`).
_pr_sound_axis(n::Int, sr::Real) = _PrAxis(n, 1 / sr, 0.5 / sr, 0.0, n / sr)

@inline _pr_index_to_x(a::_PrAxis, i) = a.x1 + (i - 1) * a.dx
@inline _pr_x_to_index(a::_PrAxis, x) = (x - a.x1) / a.dx + 1.0
@inline _pr_low_index(a::_PrAxis, x) = floor(Int, _pr_x_to_index(a, x))
@inline _pr_high_index(a::_PrAxis, x) = ceil(Int, _pr_x_to_index(a, x))
# Praat's Melder_iround: round half up
@inline _pr_nearest_index(a::_PrAxis, x) = floor(Int, _pr_x_to_index(a, x) + 0.5)

# Praat's Sampled_getWindowSamples: the samples whose centres lie in [xmin, xmax].
@inline function _pr_window_samples(a::_PrAxis, xmin, xmax)
    imin = max(1, _pr_high_index(a, xmin))
    imax = min(a.nx, _pr_low_index(a, xmax))
    return imin, imax, imax - imin + 1
end

# Praat's Sampled_getValueAtX with linear interpolation: the value at `x` of a sampled
# function whose undefined samples are NaN, from the nearest sample towards its neighbour.
function _pr_value_at(values::Vector{Float64}, a::_PrAxis, x::Float64)
    (x < a.xmin || x > a.xmax) && return NaN
    n = a.nx
    index_real = _pr_x_to_index(a, x)
    left = floor(Int, index_real)
    phase = index_real - left
    if phase < 0.5
        near, far = left, left + 1
    else
        near, far = left + 1, left
        phase = 1.0 - phase
    end
    (near < 1 || near > n) && return NaN
    near_value = values[near]
    isnan(near_value) && return NaN
    (far < 1 || far > n) && return near_value
    far_value = values[far]
    isnan(far_value) && return near_value
    return near_value + phase * (far_value - near_value)
end

# ---------------------------------------------------------------------------------------- #
#                                   pulse detection                                        #
# ---------------------------------------------------------------------------------------- #
# Praat's PointProcess_addPoint on sorted times: append at or after the last point,
# otherwise insert, skipping exact duplicates.
function _pr_add_point!(times::Vector{Float64}, t::Float64)
    if isempty(times) || t ≥ times[end]
        push!(times, t)
    else
        left = searchsortedlast(times, t)
        (left == 0 || times[left] != t) && insert!(times, left + 1, t)
    end
    return times
end

# Praat's Pitch_getVoicedIntervalAfter: the next voiced interval after `after`;
# `f0` holds NaN for the unvoiced frames. Returns (found, tleft, tright).
function _pr_voiced_interval_after(pa::_PrAxis, f0::Vector{Float64}, after::Float64)
    n = pa.nx
    ileft = _pr_high_index(pa, after)
    ileft > n && return false, 0.0, 0.0
    ileft = max(ileft, 1)
    while ileft ≤ n && isnan(f0[ileft])
        ileft += 1
    end
    ileft > n && return false, 0.0, 0.0
    iright = ileft
    while iright ≤ n && !isnan(f0[iright])
        iright += 1
    end
    iright -= 1
    tleft = _pr_index_to_x(pa, ileft) - 0.5 * pa.dx
    tright = _pr_index_to_x(pa, iright) + 0.5 * pa.dx
    tleft ≥ pa.xmax - 0.5 * pa.dx && return false, 0.0, 0.0
    tleft = max(tleft, pa.xmin)
    tright = min(tright, pa.xmax)
    tright ≤ after && return false, 0.0, 0.0
    return true, tleft, tright
end

# Praat's findExtremum_3 for a mono signal, maxima and minima alike: the real-valued index
# (1-based within x[i0:i0+n-1]) of the largest absolute extremum, parabolically refined.
function _pr_find_extremum(x::Vector{Float64}, i0::Int, n::Int)
    n ≤ 0 && return 0.0
    n == 1 && return 1.0
    if n == 2
        xl = abs(x[i0])
        xr = abs(x[i0+1])
        return xl > xr ? 1.0 : xl < xr ? 2.0 : 1.5
    end
    imin = imax = 1
    vmin = vmax = x[i0]
    @inbounds for i in 2:n
        v = x[i0+i-1]
        v < vmin && ((vmin, imin) = (v, i))
        v > vmax && ((vmax, imax) = (v, i))
    end
    vmin == vmax && return 0.5 * (n + 1.0)
    iextr = abs(vmin) > abs(vmax) ? imin : imax
    iextr == 1 && return 1.0
    iextr == n && return Float64(n)
    vm = x[i0+iextr-1]
    vl = x[i0+iextr-2]
    vr = x[i0+iextr]
    return iextr + 0.5 * (vr - vl) / (2 * vm - vl - vr)
end

# Time of the largest absolute extremum of the sound between `tmin` and `tmax`.
function _pr_sound_extremum(x::Vector{Float64}, a::_PrAxis, tmin::Float64, tmax::Float64)
    imin = max(1, _pr_low_index(a, tmin))
    imax = min(_pr_high_index(a, tmax), a.nx)
    iext = _pr_find_extremum(x, imin, imax - imin + 1)
    return iext != 0.0 ? a.x1 + (imin - 1 + iext - 1) * a.dx : 0.5 * (tmin + tmax)
end

# Praat's Sound_findMaximumCorrelation: the best match, starting between `tmin2` and
# `tmax2`, of the window of `window_length` s centred at `t1`. Returns
# (correlation, time, peak), with `tout` as the time when there is no maximum.
function _pr_max_correlation(x::Vector{Float64}, a::_PrAxis, t1::Float64,
    window_length::Float64, tmin2::Float64, tmax2::Float64, tout::Float64)
    maximum_correlation = -1.0
    r1_best = r3_best = ir = NaN
    r1 = r2 = r3 = 0.0
    peak = 0.0
    half = 0.5 * window_length
    ileft1 = _pr_nearest_index(a, t1 - half)
    iright1 = _pr_nearest_index(a, t1 + half)
    ileft2min = _pr_low_index(a, tmin2 - half)
    ileft2max = _pr_high_index(a, tmax2 - half)
    nx = a.nx
    # correlation at every candidate shift; (r1, r2, r3) slide over three neighbours
    @inbounds for ileft2 in ileft2min:ileft2max
        norm1 = norm2 = product = local_peak = 0.0
        i2 = ileft2
        for i1 in ileft1:iright1
            if 1 ≤ i1 ≤ nx && 1 ≤ i2 ≤ nx
                amp1 = x[i1]
                amp2 = x[i2]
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
            maximum_correlation = r2
            r3_best = r3
            ir = Float64(ileft2 - 1)
            peak = local_peak
        end
    end
    # parabolic refinement of the best shift
    if maximum_correlation > -1.0
        interpolated = NaN
        d2r = 2.0 * maximum_correlation - r1_best - r3_best
        if d2r != 0.0
            dr = 0.5 * (r3_best - r1_best)
            interpolated = maximum_correlation + 0.5 * dr * dr / d2r
            ir += dr / d2r
        end
        peak_time = t1 + (ir - ileft1) * a.dx
        if peak_time ≥ tmin2 && peak_time ≤ tmax2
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

# Praat's Sound_Pitch_to_PointProcess_cc: the pulse times (s) of `x` at `sr` Hz, guided
# by the pitch frames of axis `pa` with f0 `f0` (NaN where unvoiced).
function _pr_pulses_cc(x::Vector{Float64}, sr::Float64, pa::_PrAxis, f0::Vector{Float64})
    a = _pr_sound_axis(length(x), sr)
    f0_at(t) = _pr_value_at(f0, pa, t)
    times = Float64[]
    global_peak = maximum(abs, x; init=0.0)
    t = pa.xmin
    added_right = -1e308
    while true
        found, tleft, tright = _pr_voiced_interval_after(pa, f0, t)
        found || break
        # the first pulse: the absolute extremum of the period around the middle
        tmiddle = 0.5 * (tleft + tright)
        f0middle = f0_at(tmiddle)
        isnan(f0middle) && break
        tmax = _pr_sound_extremum(x, a, tmiddle - 0.5 / f0middle, tmiddle + 0.5 / f0middle)
        _pr_add_point!(times, tmax)
        tsave = tmax
        # pulses to the left, each one period before the previous
        while true
            f = f0_at(tmax)
            isnan(f) && break
            correlation, tmax, peak = _pr_max_correlation(x, a, tmax, 1.0 / f,
                tmax - 1.25 / f, tmax - 0.8 / f, tmax)
            correlation == -1.0 && (tmax -= 1.0 / f)
            if tmax < tleft
                if correlation > 0.7 && peak > 0.023333 * global_peak &&
                   tmax - added_right > 0.8 / f
                    _pr_add_point!(times, tmax)
                end
                break
            end
            if correlation > 0.3 && (peak == 0.0 || peak > 0.01 * global_peak)
                tmax - added_right > 0.8 / f && _pr_add_point!(times, tmax)
            end
        end
        # pulses to the right
        tmax = tsave
        while true
            f = f0_at(tmax)
            isnan(f) && break
            correlation, tmax, peak = _pr_max_correlation(x, a, tmax, 1.0 / f,
                tmax + 0.8 / f, tmax + 1.25 / f, tmax)
            correlation == -1.0 && (tmax += 1.0 / f)
            if tmax > tright
                if correlation > 0.7 && peak > 0.023333 * global_peak
                    _pr_add_point!(times, tmax)
                    added_right = tmax
                end
                break
            end
            if correlation > 0.3 && (peak == 0.0 || peak > 0.01 * global_peak)
                _pr_add_point!(times, tmax)
                added_right = tmax
            end
        end
        t = tright
    end
    return times
end

"""
    praat_pulses(data, pitch::Pitch) -> Vector{Float64}

Glottal pulse times in seconds of `data`, guided by `pitch` (a [`Pitch`](@ref) of `data`,
from any algorithm): a translation of Praat's `Sound & Pitch: To PointProcess (cc)`.
In every voiced stretch of the track the first pulse is the largest absolute extremum
of the period around the middle; further pulses are found to both sides, each one
period away, by maximizing the cross-correlation with the previous period.

The track enters Praat's algorithm as a pitch contour: frame `k` is centred on sample
`1 + (k - 1) * winstep`, i.e. at `((k - 1) * winstep + 0.5) / sr` s (Praat centres
sample `i` at `(i - 0.5) / sr`); unvoiced frames, and f0 at or above `pitchrange[2]`,
are unvoiced, and f0 is linearly interpolated between frames.

Times follow Praat's convention (sample `i` at `(i - 0.5) / sr`) and are kept in
Float64. They feed [`jitter_praat`](@ref) and [`shimmer_praat`](@ref).

# References
- P. Boersma and D. Weenink, *Praat: doing phonetics by computer*,
  `Sound & Pitch: To PointProcess (cc)`.
"""
function praat_pulses(data::AbstractVector{<:Real}, pitch::Pitch)
    isempty(data) && return Float64[]
    setup = pitch.setup
    sr::Int, winstep::Int = setup.sr, setup.winstep
    ceiling = Float64(setup.pitchrange[2])
    pa = _PrAxis(length(pitch), winstep / sr, 0.5 / sr, 0.0, length(data) / sr)
    f0 = Float64[0 < v < ceiling ? Float64(v) : NaN for v in get_f0(pitch)]
    return _pr_pulses_cc(convert(Vector{Float64}, data), Float64(sr), pa, f0)
end

praat_pulses(audio::AudioFile, pitch::Pitch) = praat_pulses(get_data(audio), pitch)

# Period range (s) of a pitch track as Praat's voice report takes it:
# from 0.8 / fmax to 1.25 / fmin.
praat_period_range(p::Pitch) =
    (0.8 / p.setup.pitchrange[2], 1.25 / p.setup.pitchrange[1])

# ---------------------------------------------------------------------------------------- #
#                                  period qualification                                    #
# ---------------------------------------------------------------------------------------- #
@inline _pr_ratio(p1, p2) = p1 > p2 ? p1 / p2 : p2 / p1
@inline _pr_in_range(p, pmin, pmax) = p ≥ pmin && p ≤ pmax

# Argument checks of the Praat perturbation measures.
function _check_praat_args(period_range, max_period_factor)
    0 ≤ period_range[1] ≤ period_range[2] || throw(ArgumentError("period_range must " *
        "satisfy 0 ≤ period_range[1] ≤ period_range[2] (seconds), got $period_range"))
    isfinite(max_period_factor) || throw(ArgumentError("max_period_factor must be " *
        "finite, got $max_period_factor"))
    return nothing
end
