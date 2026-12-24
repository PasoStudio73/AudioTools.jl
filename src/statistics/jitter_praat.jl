# ---------------------------------------------------------------------------------------- #
#                                      praat jitter                                        #
# ---------------------------------------------------------------------------------------- #
# Praat's jitter measures (PointProcess.cpp, VoiceAnalysis.cpp) on the glottal pulses of
# [`praat_pulses`](@ref), ported from JuliaPraat (voice.jl). Unlike [`jitter`](@ref),
# which measures every voiced stretch on its own period marks, these follow Praat
# exactly: one value over the whole signal, from Praat's own pulses.

# Praat's PointProcess_isPeriod: whether the interval after point `i` is a period.
# `pmin == pmax` disables the length criterion, `maxfactor < 1` the ratio criterion.
function _pr_is_period(times::Vector{Float64}, i::Int, pmin::Float64, pmax::Float64,
    maxfactor::Float64)
    n = length(times)
    j = i + 1
    (i < 1 || j > n) && return false
    pmin == pmax && return true
    interval = times[j] - times[i]
    (interval ≤ 0.0 || interval < pmin || interval > pmax) && return false
    maxfactor < 1.0 && return true
    prev = i ≤ 1 ? NaN : times[i] - times[i-1]
    next = j ≥ n ? NaN : times[j+1] - times[j]
    prev_factor = !isnan(prev) && prev > 0 ? interval / prev : NaN
    next_factor = !isnan(next) && next > 0 ? interval / next : NaN
    isnan(prev_factor) && isnan(next_factor) && return true
    !isnan(prev_factor) && prev_factor > 0 && prev_factor < 1 &&
        (prev_factor = 1 / prev_factor)
    !isnan(next_factor) && next_factor > 0 && next_factor < 1 &&
        (next_factor = 1 / next_factor)
    (!isnan(prev_factor) && prev_factor > maxfactor &&
     !isnan(next_factor) && next_factor > maxfactor) && return false
    return true
end

# Praat's PointProcess_getMeanPeriod: mean of the qualifying periods (NaN if none).
function _pr_mean_period(times::Vector{Float64}, pmin::Float64, pmax::Float64,
    maxfactor::Float64)
    n = 0
    total = 0.0
    for i in 1:length(times)-1
        if _pr_is_period(times, i, pmin, pmax, maxfactor)
            total += times[i+1] - times[i]
            n += 1
        end
    end
    return n > 0 ? total / n : NaN
end

# Absolute local jitter: mean |p1 - p2| over the qualifying consecutive pairs (NaN with
# fewer than two periods counted).
function _pr_jitter_local(times::Vector{Float64}, pmin::Float64, pmax::Float64,
    maxfactor::Float64)
    n = length(times)
    n ≥ 3 || return NaN
    nperiods = n - 1
    total = 0.0
    @inbounds for i in 2:n-1
        p1 = times[i] - times[i-1]
        p2 = times[i+1] - times[i]
        if pmin == pmax || (_pr_in_range(p1, pmin, pmax) && _pr_in_range(p2, pmin, pmax) &&
                            _pr_ratio(p1, p2) ≤ maxfactor)
            total += abs(p1 - p2)
        else
            nperiods -= 1
        end
    end
    return nperiods ≥ 2 ? total / (nperiods - 1) : NaN
end

# Absolute period perturbation quotient of K = 2h + 1 periods (h = 1: RAP, h = 2: PPQ5):
# mean |p_mid - mean of the K periods| over the qualifying windows, as Praat counts them.
function _pr_jitter_quotient(times::Vector{Float64}, h::Int, pmin::Float64, pmax::Float64,
    maxfactor::Float64)
    K = 2h + 1
    nperiods = length(times) - 1
    nperiods < K && return NaN
    total = 0.0
    @inbounds for i in K+1:length(times)
        # periods p_1 … p_K end at points i-K+1 … i
        ok = true
        s = 0.0
        for k in 1:K
            p = times[i-K+k] - times[i-K+k-1]
            s += p
            if pmin != pmax
                ok &= _pr_in_range(p, pmin, pmax)
                if k > 1
                    pprev = times[i-K+k-1] - times[i-K+k-2]
                    ok &= _pr_ratio(pprev, p) ≤ maxfactor
                end
            end
        end
        if ok
            pmid = times[i-h] - times[i-h-1]
            total += abs(pmid - s / K)
        else
            nperiods -= 1
        end
    end
    nperiods < K && return NaN
    return total / (nperiods - K + 1)
end

"""
    jitter_praat(pulses::Vector{Float64}; kind=:local, period_range=(0.0001, 0.02),
                 max_period_factor=1.3) -> Float64
    jitter_praat(data, pitch::Pitch; kind=:local, period_range=(0.8 / fmax, 1.25 / fmin),
                 max_period_factor=1.3) -> Float64

Praat's jitter (`PointProcess: Get jitter (...)`, manual page "Voice 2. Jitter") over
the whole signal, from the glottal pulse times `pulses` (s, sorted) of
[`praat_pulses`](@ref), or computed from `data` and `pitch` (any algorithm). With `T[i]`
the qualifying periods (`kind` as in [`JITTER_KINDS`](@ref)):

| `kind`      | Praat name           | value                                                 |
|:------------|:---------------------|:------------------------------------------------------|
| `:local`    | Jitter (local)       | `⟨abs(T[i+1] - T[i])⟩ / ⟨T⟩`, a fraction (0.01 = 1 %) |
| `:absolute` | Jitter (local, abs.) | `⟨abs(T[i+1] - T[i])⟩`, in seconds                    |
| `:rap`      | Jitter (rap)         | `⟨abs(T[i] - mean(T[i-1:i+1]))⟩ / ⟨T⟩`                |
| `:ppq5`     | Jitter (ppq5)        | `⟨abs(T[i] - mean(T[i-2:i+2]))⟩ / ⟨T⟩`                |
| `:ddp`      | Jitter (ddp)         | `3 × :rap`                                            |

A window of consecutive periods counts when every period lies in `period_range` (s)
and every two consecutive periods differ by at most `max_period_factor`;
`period_range[1] == period_range[2]` accepts every interval. `⟨T⟩` is Praat's mean
period, of the periods in range that are not more than `max_period_factor` longer or
shorter than both neighbours. Undefined values (too few periods) are `NaN`.

The pulse method defaults to Praat's period floor and ceiling, `(0.0001, 0.02)` s; the
`Pitch` method takes the range of Praat's voice report from the pitch range of the
track, `(0.8 / fmax, 1.25 / fmin)`.

See also [`jitter`](@ref), the per-stretch measure on [`period_marks`](@ref).

# References
- P. Boersma and D. Weenink, *Praat: doing phonetics by computer*, manual page
  "Voice 2. Jitter".
"""
function jitter_praat(
    pulses::Vector{Float64};
    kind::Symbol=:local,
    period_range::Tuple{Real,Real}=(0.0001, 0.02),
    max_period_factor::Real=1.3
)
    _check_praat_args(period_range, max_period_factor)
    pmin, pmax = Float64(period_range[1]), Float64(period_range[2])
    mpf = Float64(max_period_factor)
    kind === :absolute && return _pr_jitter_local(pulses, pmin, pmax, mpf)
    num = kind === :local ? _pr_jitter_local(pulses, pmin, pmax, mpf) :
          kind === :rap ? _pr_jitter_quotient(pulses, 1, pmin, pmax, mpf) :
          kind === :ppq5 ? _pr_jitter_quotient(pulses, 2, pmin, pmax, mpf) :
          kind === :ddp ? 3.0 * _pr_jitter_quotient(pulses, 1, pmin, pmax, mpf) :
          throw(ArgumentError("unknown jitter kind :$kind, expected one of $JITTER_KINDS"))
    return num / _pr_mean_period(pulses, pmin, pmax, mpf)
end

function jitter_praat(
    data::AbstractVector{<:Real},
    pitch::Pitch;
    period_range::Tuple{Real,Real}=praat_period_range(pitch),
    kwargs...
)
    return jitter_praat(praat_pulses(data, pitch); period_range, kwargs...)
end

jitter_praat(audio::AudioFile, pitch::Pitch; kwargs...) =
    jitter_praat(get_data(audio), pitch; kwargs...)
