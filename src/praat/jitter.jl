struct JitterSetup{T<:AbstractFloat}
    tmin::T
    tmax::T
    shortest_period::T
    longest_period::T
    max_period_factor::T

    function JitterSetup{T}(;
        tmin::Real=0.0,
        tmax::Real=0.0,
        shortest_period::Real=1e-4,
        longest_period::Real=0.02,
        max_period_factor::Real=1.3
    ) where {T<:AbstractFloat}
        new{T}(
            tmin,
            tmax,
            shortest_period,
            longest_period,
            max_period_factor
        )
    end
end
# ---------------------------------------------------------------------------
# Jitter (VoiceAnalysis.cpp)
# ---------------------------------------------------------------------------

@inline _ratio(p1, p2) = p1 > p2 ? p1 / p2 : p2 / p1
@inline _inrange(p, pmin, pmax) = p >= pmin && p <= pmax

"""
    Jitter

Jitter measures of a point process (see Praat's `Voice 2. Jitter`):
`local` (relative), `local_absolute` (s), `rap`, `ppq5` and `ddp` (`= 3 × rap`).
Undefined measures are `NaN`.
"""
struct Jitter
    local_::Float64
    local_absolute::Float64
    rap::Float64
    ppq5::Float64
    ddp::Float64
end

function Base.getproperty(j::Jitter, s::Symbol)
    s === :local && return getfield(j, :local_)
    return getfield(j, s)
end
Base.propertynames(::Jitter) = (:local, :local_absolute, :rap, :ppq5, :ddp)

function _jitter_sum_local(t, first, last, pmin, pmax, maxfactor)
    nperiods = last - first
    s = 0.0
    @inbounds for i in first+1:last-1
        p1 = t[i] - t[i-1]; p2 = t[i+1] - t[i]
        if pmin == pmax || (_inrange(p1, pmin, pmax) && _inrange(p2, pmin, pmax) && _ratio(p1, p2) <= maxfactor)
            s += abs(p1 - p2)
        else
            nperiods -= 1
        end
    end
    return s, nperiods
end

function _jitter_rap(t, first, last, pmin, pmax, maxfactor)
    nperiods = last - first
    nperiods < 3 && return NaN, nperiods
    s = 0.0
    @inbounds for i in first+2:last-1
        p1 = t[i-1] - t[i-2]; p2 = t[i] - t[i-1]; p3 = t[i+1] - t[i]
        if pmin == pmax || (_inrange(p1, pmin, pmax) && _inrange(p2, pmin, pmax) && _inrange(p3, pmin, pmax) &&
                            _ratio(p1, p2) <= maxfactor && _ratio(p2, p3) <= maxfactor)
            s += abs(p2 - (p1 + p2 + p3) / 3.0)
        else
            nperiods -= 1
        end
    end
    nperiods < 3 && return NaN, nperiods
    return s / (nperiods - 2), nperiods
end

function _jitter_ppq5(t, first, last, pmin, pmax, maxfactor)
    nperiods = last - first
    nperiods < 5 && return NaN
    s = 0.0
    @inbounds for i in first+5:last
        p1 = t[i-4] - t[i-5]; p2 = t[i-3] - t[i-4]; p3 = t[i-2] - t[i-3]; p4 = t[i-1] - t[i-2]; p5 = t[i] - t[i-1]
        if pmin == pmax || (_inrange(p1, pmin, pmax) && _inrange(p2, pmin, pmax) && _inrange(p3, pmin, pmax) &&
                            _inrange(p4, pmin, pmax) && _inrange(p5, pmin, pmax) &&
                            _ratio(p1, p2) <= maxfactor && _ratio(p2, p3) <= maxfactor &&
                            _ratio(p3, p4) <= maxfactor && _ratio(p4, p5) <= maxfactor)
            s += abs(p3 - (p1 + p2 + p3 + p4 + p5) / 5.0)
        else
            nperiods -= 1
        end
    end
    nperiods < 5 && return NaN
    return s / (nperiods - 4)
end

"""
    jitter(pp::PointProcess; tmin=0, tmax=0, shortest_period=1e-4, longest_period=0.02,
           max_period_factor=1.3) -> Jitter

All jitter measures of the point process between `tmin` and `tmax` (`tmin >= tmax`: whole
domain), with Praat's period criteria (`PointProcess: Get jitter (...)`).
"""
function jitter(
    pp::PointProcess{T};
    kwargs...
) where {T<:AbstractFloat}
    setup = JitterSetup{T}(; kwargs...)
    tmin, tmax = _autowindow(pp, setup.tmin, setup.tmax)
    pmin = setup.shortest_period
    pmax = setup.longest_period
    mf = setup.max_period_factor
    first, last = _window_points(pp, tmin, tmax)
    t = pp.t
    mp = mean_period(pp; tmin = tmin, tmax = tmax, shortest_period = pmin, longest_period = pmax, max_period_factor = mf)
    local_abs = NaN
    if last - first >= 2
        s, np = _jitter_sum_local(t, first, last, pmin, pmax, mf)
        np >= 2 && (local_abs = s / (np - 1))
    end
    rap_abs, _ = _jitter_rap(t, first, last, pmin, pmax, mf)
    rap = rap_abs / mp
    ppq5 = _jitter_ppq5(t, first, last, pmin, pmax, mf) / mp
    return Jitter(local_abs / mp, local_abs, rap, ppq5, 3.0 * rap)
end