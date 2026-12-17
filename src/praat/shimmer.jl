# ---------------------------------------------------------------------------
# Shimmer (AmplitudeTier.cpp)
# ---------------------------------------------------------------------------

"""
    Shimmer

Shimmer measures (see Praat's `Voice 3. Shimmer`): `local` (relative), `local_dB` (dB),
`apq3`, `apq5`, `apq11` and `dda` (`= 3 × apq3`). Undefined measures are `NaN`.
"""
struct Shimmer
    local_::Float64
    local_dB::Float64
    apq3::Float64
    apq5::Float64
    apq11::Float64
    dda::Float64
end

function Base.getproperty(s::Shimmer, n::Symbol)
    n === :local && return getfield(s, :local_)
    return getfield(s, n)
end
Base.propertynames(::Shimmer) = (:local, :local_dB, :apq3, :apq5, :apq11, :dda)

# Praat's Sound_getHannWindowedRms (mono).
function _hann_windowed_rms(data::Vector{Float64}, a::SampledAxis, tmid::Float64, wl::Float64, wr::Float64)
    imin, imax, n = window_samples(a, tmid - wl, tmid + wr)
    n < 3 && return NaN
    ss = 0.0; ws = 0.0
    @inbounds for i in imin:imax
        t = a.x1 + (i - 1) * a.dx
        width = t < tmid ? wl : wr
        w = 0.5 + 0.5 * cos(π * (t - tmid) / width)
        v = data[i] * w
        ss += v * v
        ws += w * w
    end
    return sqrt(ss / ws)
end

# Praat's PointProcess_Sound_to_AmplitudeTier_period: (times, amplitudes) per qualifying pulse.
function _amplitude_tier_period(pp::PointProcess, data::Vector{Float64}, a::SampledAxis, tmin, tmax, pmin, pmax, maxfactor)
    first, last = _window_points(pp, tmin, tmax)
    times = Float64[]; amps = Float64[]
    last - first + 1 < 3 && return times, amps, false
    t = pp.t
    for i in first+1:last-1
        p1 = t[i] - t[i-1]; p2 = t[i+1] - t[i]
        if pmin == pmax || (_inrange(p1, pmin, pmax) && _inrange(p2, pmin, pmax) && _ratio(p1, p2) <= maxfactor)
            peak = _hann_windowed_rms(data, a, t[i], 0.2 * p1, 0.2 * p2)
            if !isnan(peak) && peak > 0
                push!(times, t[i]); push!(amps, peak)
            end
        end
    end
    return times, amps, true
end

function _shimmer_denominator(a::Vector{Float64})
    n = length(a)
    n < 2 && return NaN
    return sum(@view a[1:n-1]) / (n - 1)
end

function _shimmer_local(t, a, pmin, pmax, maxaf)
    n = 0; num = 0.0; db = 0.0
    @inbounds for i in 2:length(t)
        p = t[i] - t[i-1]
        if pmin == pmax || _inrange(p, pmin, pmax)
            a1 = a[i-1]; a2 = a[i]
            if _ratio(a1, a2) <= maxaf
                num += abs(a1 - a2)
                db += abs(log10(a1 / a2))
                n += 1
            end
        end
    end
    n < 1 && return NaN, NaN
    d = _shimmer_denominator(a)
    return (d == 0 ? NaN : (num / n) / d), 20.0 * db / n
end

# Generic apqK (K = 2h + 1 points): |a_mid - mean of K neighbours| over the mean amplitude.
function _shimmer_apq(t, a, h::Int, pmin, pmax, maxaf)
    n = length(t)
    np = 0; num = 0.0
    @inbounds for i in h+1:n-h
        ok = true
        for k in i-h+1:i+h
            p = t[k] - t[k-1]
            if !(pmin == pmax || _inrange(p, pmin, pmax))
                ok = false; break
            end
        end
        ok || continue
        for k in i-h+1:i+h
            if _ratio(a[k-1], a[k]) > maxaf
                ok = false; break
            end
        end
        ok || continue
        s = 0.0
        for k in i-h:i+h
            s += a[k]
        end
        num += abs(a[i] - s / (2h + 1))
        np += 1
    end
    np < 1 && return NaN
    d = _shimmer_denominator(a)
    return d == 0 ? NaN : (num / np) / d
end

"""
    shimmer(pp::PointProcess, data, sr; tmin=0, tmax=0, shortest_period=1e-4,
            longest_period=0.02, max_period_factor=1.3, max_amplitude_factor=1.6) -> Shimmer

All shimmer measures of the sound `data` (sampling frequency `sr`) at the pulses `pp`
(Praat's `Sound & PointProcess: Get shimmer (...)`). The amplitude of each pulse is the
RMS of a Hann window spanning 20 % of the adjacent periods on each side.
"""
function shimmer(
    pp::PointProcess,
    data::AbstractVector{T},
    sr::Real;
    tmin::Real = 0.0,
    tmax::Real = 0.0,
    shortest_period::Real = 1e-4,
    longest_period::Real = 0.02,
    max_period_factor::Real = 1.3,
    max_amplitude_factor::Real = 1.6
) where {T<:AbstractFloat}
    a = a = SampledAxis(T, length(data), sr)
    tmin, tmax = _autowindow(pp, tmin, tmax)
    pmin = Float64(shortest_period); pmax = Float64(longest_period)
    mf = Float64(max_period_factor); maf = Float64(max_amplitude_factor)
    times, amps, enough = _amplitude_tier_period(pp, data, a, tmin, tmax, pmin, pmax, mf)
    enough || return Shimmer(NaN, NaN, NaN, NaN, NaN, NaN)
    loc, locdb = _shimmer_local(times, amps, pmin, pmax, maf)
    apq3 = _shimmer_apq(times, amps, 1, pmin, pmax, maf)
    apq5 = _shimmer_apq(times, amps, 2, pmin, pmax, maf)
    apq11 = _shimmer_apq(times, amps, 5, pmin, pmax, maf)
    return Shimmer(loc, locdb, apq3, apq5, apq11, 3.0 * apq3)
end