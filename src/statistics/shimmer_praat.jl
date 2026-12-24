# ---------------------------------------------------------------------------------------- #
#                                     praat shimmer                                        #
# ---------------------------------------------------------------------------------------- #
# Praat's shimmer measures (VoiceAnalysis.cpp, AmplitudeTier.cpp) on the glottal pulses of
# [`praat_pulses`](@ref), ported from JuliaPraat (voice.jl). Unlike [`shimmer`](@ref),
# which measures every voiced stretch on its own period marks and peak amplitudes, these
# follow Praat exactly: one value over the whole signal, from Praat's own pulses and
# Hann-windowed RMS amplitudes.

# Praat's Sound_getHannWindowedRms (mono): RMS around `tmid` with a Hann window that
# reaches `wl` s to the left and `wr` s to the right.
function _pr_hann_rms(x::Vector{Float64}, a::_PrAxis, tmid::Float64, wl::Float64,
    wr::Float64)
    imin, imax, n = _pr_window_samples(a, tmid - wl, tmid + wr)
    n < 3 && return NaN
    sum_squares = sum_weights = 0.0
    @inbounds for i in imin:imax
        t = a.x1 + (i - 1) * a.dx
        width = t < tmid ? wl : wr
        w = 0.5 + 0.5 * cos(π * (t - tmid) / width)
        v = x[i] * w
        sum_squares += v * v
        sum_weights += w * w
    end
    return sqrt(sum_squares / sum_weights)
end

# Praat's PointProcess_Sound_to_AmplitudeTier_period: (times, amplitudes, enough) of the
# pulses whose periods on both sides qualify, the amplitude being the RMS of a Hann window
# over 20 % of each adjacent period; `enough` is false with fewer than 3 pulses.
function _pr_amplitude_tier(pulses::Vector{Float64}, x::Vector{Float64}, a::_PrAxis,
    pmin::Float64, pmax::Float64, maxfactor::Float64)
    times = Float64[]
    amplitudes = Float64[]
    n = length(pulses)
    n < 3 && return times, amplitudes, false
    t = pulses
    for i in 2:n-1
        p1 = t[i] - t[i-1]
        p2 = t[i+1] - t[i]
        if pmin == pmax || (_pr_in_range(p1, pmin, pmax) && _pr_in_range(p2, pmin, pmax) &&
                            _pr_ratio(p1, p2) ≤ maxfactor)
            peak = _pr_hann_rms(x, a, t[i], 0.2 * p1, 0.2 * p2)
            if !isnan(peak) && peak > 0
                push!(times, t[i])
                push!(amplitudes, peak)
            end
        end
    end
    return times, amplitudes, true
end

# The mean amplitude the shimmer measures are relative to (all but the last pulse).
function _pr_shimmer_denominator(amplitudes::Vector{Float64})
    n = length(amplitudes)
    n < 2 && return NaN
    return sum(@view amplitudes[1:n-1]) / (n - 1)
end

# Local shimmer, relative and in dB, over the consecutive pairs that qualify.
function _pr_shimmer_local(times::Vector{Float64}, amplitudes::Vector{Float64},
    pmin::Float64, pmax::Float64, maxaf::Float64)
    n = 0
    total = total_db = 0.0
    @inbounds for i in 2:length(times)
        p = times[i] - times[i-1]
        if pmin == pmax || _pr_in_range(p, pmin, pmax)
            a1 = amplitudes[i-1]
            a2 = amplitudes[i]
            if _pr_ratio(a1, a2) ≤ maxaf
                total += abs(a1 - a2)
                total_db += abs(log10(a1 / a2))
                n += 1
            end
        end
    end
    n < 1 && return NaN, NaN
    d = _pr_shimmer_denominator(amplitudes)
    return (d == 0 ? NaN : (total / n) / d), 20.0 * total_db / n
end

# APQ of K = 2h + 1 points: mean |a_mid - mean of the K amplitudes| over the mean amplitude.
function _pr_shimmer_apq(times::Vector{Float64}, amplitudes::Vector{Float64}, h::Int,
    pmin::Float64, pmax::Float64, maxaf::Float64)
    n = length(times)
    np = 0
    total = 0.0
    @inbounds for i in h+1:n-h
        # every period and every amplitude ratio in the window must qualify
        ok = true
        for k in i-h+1:i+h
            p = times[k] - times[k-1]
            if !(pmin == pmax || _pr_in_range(p, pmin, pmax)) ||
               _pr_ratio(amplitudes[k-1], amplitudes[k]) > maxaf
                ok = false
                break
            end
        end
        ok || continue
        s = 0.0
        for k in i-h:i+h
            s += amplitudes[k]
        end
        total += abs(amplitudes[i] - s / (2h + 1))
        np += 1
    end
    np < 1 && return NaN
    d = _pr_shimmer_denominator(amplitudes)
    return d == 0 ? NaN : (total / np) / d
end

"""
    shimmer_praat(data, sr::Int, pulses::Vector{Float64}; kind=:local,
                  period_range=(0.0001, 0.02), max_period_factor=1.3,
                  max_amplitude_factor=1.6) -> Float64
    shimmer_praat(data, pitch::Pitch; kind=:local, period_range=(0.8 / fmax, 1.25 / fmin),
                  max_period_factor=1.3, max_amplitude_factor=1.6) -> Float64

Praat's shimmer (`Sound & PointProcess: Get shimmer (...)`, manual page
"Voice 3. Shimmer") of `data` (sample rate `sr`) over the whole signal, at the glottal
pulse times `pulses` (s) of [`praat_pulses`](@ref), or computed from `data` and `pitch`
(any algorithm).

The amplitude of a pulse is the RMS of `data` under a Hann window reaching 20 % of the
adjacent period on each side; only pulses whose two adjacent periods lie in
`period_range` (s) and differ by at most `max_period_factor` get one. With `A[i]` those
amplitudes (`kind` as in [`SHIMMER_KINDS`](@ref)):

| `kind`   | Praat name           | value                                                   |
|:---------|:---------------------|:--------------------------------------------------------|
| `:local` | Shimmer (local)      | `⟨abs(A[i+1] - A[i])⟩ / ⟨A⟩`, a fraction (0.01 = 1 %)   |
| `:db`    | Shimmer (local, dB)  | `⟨abs(20 log10(A[i+1] / A[i]))⟩`, in dB                 |
| `:apq3`  | Shimmer (apq3)       | `⟨abs(A[i] - mean(A[i-1:i+1]))⟩ / ⟨A⟩`                  |
| `:apq5`  | Shimmer (apq5)       | `⟨abs(A[i] - mean(A[i-2:i+2]))⟩ / ⟨A⟩`                  |
| `:apq11` | Shimmer (apq11)      | `⟨abs(A[i] - mean(A[i-5:i+5]))⟩ / ⟨A⟩`                  |
| `:dda`   | Shimmer (dda)        | `3 × :apq3`                                             |

A window counts when every period between its pulses lies in `period_range` and every
two consecutive amplitudes differ by at most `max_amplitude_factor`. `⟨A⟩` is the mean
of all amplitudes but the last, as in Praat. Undefined values (fewer than 3 pulses, no
qualifying window) are `NaN`.

The pulse method defaults to Praat's period floor and ceiling, `(0.0001, 0.02)` s; the
`Pitch` method takes the range of Praat's voice report from the pitch range of the
track, `(0.8 / fmax, 1.25 / fmin)`.

See also [`shimmer`](@ref), the per-stretch measure on [`period_marks`](@ref).

# References
- P. Boersma and D. Weenink, *Praat: doing phonetics by computer*, manual page
  "Voice 3. Shimmer".
"""
function shimmer_praat(
    data::AbstractVector{<:Real},
    sr::Int,
    pulses::Vector{Float64};
    kind::Symbol=:local,
    period_range::Tuple{Real,Real}=(0.0001, 0.02),
    max_period_factor::Real=1.3,
    max_amplitude_factor::Real=1.6
)
    _check_praat_args(period_range, max_period_factor)
    isfinite(max_amplitude_factor) || throw(ArgumentError("max_amplitude_factor must " *
        "be finite, got $max_amplitude_factor"))
    kind in SHIMMER_KINDS || throw(ArgumentError("unknown shimmer kind :$kind, " *
        "expected one of $SHIMMER_KINDS"))
    sr > 0 || throw(ArgumentError("sampling rate sr must be positive, got $sr"))
    pmin, pmax = Float64(period_range[1]), Float64(period_range[2])
    maxaf = Float64(max_amplitude_factor)

    x = convert(Vector{Float64}, data)
    a = _pr_sound_axis(length(x), sr)
    times, amplitudes, enough = _pr_amplitude_tier(pulses, x, a, pmin, pmax,
        Float64(max_period_factor))
    enough || return NaN
    kind === :local && return _pr_shimmer_local(times, amplitudes, pmin, pmax, maxaf)[1]
    kind === :db && return _pr_shimmer_local(times, amplitudes, pmin, pmax, maxaf)[2]
    kind === :apq3 && return _pr_shimmer_apq(times, amplitudes, 1, pmin, pmax, maxaf)
    kind === :apq5 && return _pr_shimmer_apq(times, amplitudes, 2, pmin, pmax, maxaf)
    kind === :apq11 && return _pr_shimmer_apq(times, amplitudes, 5, pmin, pmax, maxaf)
    return 3.0 * _pr_shimmer_apq(times, amplitudes, 1, pmin, pmax, maxaf)   # :dda
end

function shimmer_praat(
    data::AbstractVector{<:Real},
    pitch::Pitch;
    period_range::Tuple{Real,Real}=praat_period_range(pitch),
    kwargs...
)
    sr::Int = pitch.setup.sr
    return shimmer_praat(data, sr, praat_pulses(data, pitch); period_range, kwargs...)
end

shimmer_praat(audio::AudioFile, pitch::Pitch; kwargs...) =
    shimmer_praat(get_data(audio), pitch; kwargs...)
