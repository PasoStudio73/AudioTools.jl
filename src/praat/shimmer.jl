struct ShimmerSetup{T<:AbstractFloat}
    sr::Int
    tmin::T
    tmax::T
    shortest_period::T
    longest_period::T
    max_period_factor::T
    max_amplitude_factor::T

    function ShimmerSetup{T}(
        sr::Int;
        tmin::Real=0.0,
        tmax::Real=0.0,
        shortest_period::Real=1e-4,
        longest_period::Real=0.02,
        max_period_factor::Real=1.3,
        max_amplitude_factor::Real=1.6
    ) where {T<:AbstractFloat}
        new{T}(
            sr,
            tmin,
            tmax,
            shortest_period,
            longest_period,
            max_period_factor,
            max_amplitude_factor
        )
    end
end
# ---------------------------------------------------------------------------
# Shimmer (AmplitudeTier.cpp)
# ---------------------------------------------------------------------------

"""
    Shimmer

Shimmer measures (see Praat's `Voice 3. Shimmer`): `local` (relative), `local_dB` (dB),
`apq3`, `apq5`, `apq11` and `dda` (`= 3 × apq3`). Undefined measures are `NaN`.
"""
struct Shimmer{T<:AbstractFloat}
    local_::T
    local_dB::T
    apq3::T
    apq5::T
    apq11::T
    dda::T

    function Shimmer{T}(
        local_::Real,
        local_dB::Real,
        apq3::Real,
        apq5::Real,
        apq11::Real,
        dda::Real
    ) where {T<:AbstractFloat}
        new(
            local_,
            local_dB,
            apq3,
            apq5,
            apq11,
            dda
        )
    end
end

function Base.getproperty(s::Shimmer, n::Symbol)
    n === :local && return getfield(s, :local_)
    return getfield(s, n)
end
Base.propertynames(::Shimmer) = (:local, :local_dB, :apq3, :apq5, :apq11, :dda)

# Praat's Sound_getHannWindowedRms (mono).
function _hann_windowed_rms(
    data::Vector{T},
    a::SampledAxis{T},
    tmid::T,
    wl::T,
    wr::T
) where {T<:AbstractFloat}
    imin, imax, n = window_samples(a, tmid - wl, tmid + wr)
    n < 3 && return tNaN(T)
    ss = 0.0; ws = 0.0
    @inbounds for i in imin:imax
        t = a.x1 + (i - 1) * a.dx
        width = t < tmid ? wl : wr
        w = 0.5 + 0.5 * cos(π * (t - tmid) / width)
        v = data[i] * w
        ss += v * v
        ws += w * w
    end
    return T(sqrt(ss / ws))
end

# Praat's PointProcess_Sound_to_AmplitudeTier_period: (times, amplitudes) per qualifying pulse.
function _amplitude_tier_period(
    pp::PointProcess,
    data::Vector{T},
    a::SampledAxis{T},
    tmin::T,
    tmax::T,
    pmin::T,
    pmax::T,
    maxfactor::T
) where {T<:AbstractFloat}
    first, last = _window_points(pp, tmin, tmax)
    times = Float64[]; amps = Float64[]
    last - first + 1 < 3 && return times, amps, false
    t = pp.t
    for i in first+1:last-1
        p1 = t[i] - t[i-1]; p2 = t[i+1] - t[i]
        if pmin == pmax || (_inrange(p1, pmin, pmax) && _inrange(p2, pmin, pmax) && _ratio(p1, p2) <= maxfactor)
            peak = _hann_windowed_rms(data, a, t[i], T(0.2) * p1, T(0.2) * p2)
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
    sr::Int;
    kwargs...
) where {T<:AbstractFloat}
    setup = ShimmerSetup{T}(sr; kwargs...)
    tmin, tmax = setup.tmin, setup.tmax
    axis = SampledAxis(T, length(data), sr)
    tmin, tmax = _autowindow(pp, tmin, tmax)
    pmin = setup.shortest_period
    pmax = setup.longest_period
    mf = setup.max_period_factor
    maf = setup.max_amplitude_factor
    times, amps, enough = _amplitude_tier_period(pp, data, axis, tmin, tmax, pmin, pmax, mf)
    enough || return Shimmer(tNaN(T), tNaN(T), tNaN(T), tNaN(T), tNaN(T), tNaN(T))
    loc, locdb = _shimmer_local(times, amps, pmin, pmax, maf)
    apq3 = _shimmer_apq(times, amps, 1, pmin, pmax, maf)
    apq5 = _shimmer_apq(times, amps, 2, pmin, pmax, maf)
    apq11 = _shimmer_apq(times, amps, 5, pmin, pmax, maf)

    return Shimmer{T}(loc, locdb, apq3, apq5, apq11, 3.0 * apq3)
end