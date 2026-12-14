# ---------------------------------------------------------------------------------------- #
#                                         jitter                                           #
# ---------------------------------------------------------------------------------------- #
# Cycle-to-cycle variation of the glottal period, after Praat's definitions
# (Praat manual, "Voice 2. Jitter").

"""
    JITTER_KINDS

The jitter measures [`jitter`](@ref) computes, selected with `kind`:
`:local`, `:absolute`, `:rap`, `:ppq5`, `:ddp`.
"""
const JITTER_KINDS = (:local, :absolute, :rap, :ppq5, :ddp)

# (mode, half-width, relative, in seconds) of every kind
function _jitter_spec(kind::Symbol)
    kind === :local && return _PAIR, 0, true, false
    kind === :absolute && return _PAIR, 0, false, true
    kind === :rap && return _QUOTIENT, 1, true, false
    kind === :ppq5 && return _QUOTIENT, 2, true, false
    kind === :ddp && return _SECOND, 1, true, false
    throw(ArgumentError("unknown jitter kind :$kind, expected one of $JITTER_KINDS"))
end

# sums of the jitter terms of one stretch
function _jitter_acc(m::PeriodMarks, mode::Int, h::Int, pmin::Float64, pmax::Float64,
    max_period_factor::Float64, used::BitVector)
    periods = diff(m.pos)
    vok, pok = _period_masks(periods, pmin * m.sr, pmax * m.sr, max_period_factor)
    s, ns, su, nu = _perturbation_sums(periods, vok, pok, mode, h, used)
    return _PerturbAcc(s, ns, su, nu)
end

"""
    jitter(marks::AbstractVector{PeriodMarks}; kind=:local, period_range=(0.0001, 0.02),
           max_period_factor=1.3, min_pairs=3, pooled=false) -> Vector{Float64}
    jitter(m::PeriodMarks; kwargs...) -> Float64
    jitter(data, pitch::PitchTrack; kind=:local, period_range, max_period_factor=1.3,
           min_pairs=3, pooled=false, min_correlation=0.45, lag_range=(0.8, 1.2))
        -> Vector{Float64}

Jitter, the cycle-to-cycle variation of the glottal period, of every voiced stretch,
from the period marks of [`period_marks`](@ref) (computed from `data` and `pitch`, or
given). With `T[i]` the length of period `i`, the measures (`kind`) follow Praat:

| `kind`      | Praat name           | value                                                       |
|:------------|:---------------------|:------------------------------------------------------------|
| `:local`    | Jitter (local)       | `⟨abs(T[i+1] - T[i])⟩ / ⟨T⟩`, a fraction (0.01 = 1 %)       |
| `:absolute` | Jitter (local, abs.) | `⟨abs(T[i+1] - T[i])⟩`, in seconds                          |
| `:rap`      | Jitter (rap)         | `⟨abs(T[i] - mean(T[i-1:i+1]))⟩ / ⟨T⟩`                      |
| `:ppq5`     | Jitter (ppq5)        | `⟨abs(T[i] - mean(T[i-2:i+2]))⟩ / ⟨T⟩`                      |
| `:ddp`      | Jitter (ddp)         | `⟨abs(T[i+1] - 2T[i] + T[i-1])⟩ / ⟨T⟩`, i.e. `3 × :rap`     |

`⟨·⟩` is the mean over the windows of consecutive periods that can be used: every
period in the window lies in `period_range` (seconds) and every two consecutive periods
differ by at most `max_period_factor` (the longer over the shorter, `1.3` as in Praat);
larger jumps are tracking errors, not jitter. `⟨T⟩` is the mean of the periods that take
part in at least one of those windows.

A stretch gives a value only with at least `min_pairs` usable windows (pairs of periods
for `:local` and `:absolute`); stretches with fewer are left out, so the result can be
empty. With `pooled = true` the windows of all stretches are averaged together, as Praat
measures a whole selection, and the result has one value (or none).

The `PitchTrack` method computes the marks with `min_correlation` and `lag_range`
(see [`period_marks`](@ref)) and takes `period_range` from the pitch range of the
track, `(1 / fmax, 1 / fmin)`; the `PeriodMarks` methods default to Praat's period
floor and ceiling, `(0.0001, 0.02)` s.

# References
- P. Boersma and D. Weenink, *Praat: doing phonetics by computer*, manual page
  "Voice 2. Jitter".
- Y. Koike (1973), "Application of some acoustic measures for the evaluation of
  laryngeal dysfunction", *Studia Phonologica* 7 (RAP).
"""
function jitter(
    marks::AbstractVector{PeriodMarks};
    kind::Symbol=:local,
    period_range::Tuple{Real,Real}=(0.0001, 0.02),
    max_period_factor::Real=1.3,
    min_pairs::Int=3,
    pooled::Bool=false
)
    _check_perturbation_args(period_range, max_period_factor, min_pairs)
    mode, h, relative, seconds = _jitter_spec(kind)
    pmin, pmax = Float64(period_range[1]), Float64(period_range[2])
    mpf = Float64(max_period_factor)
    used = BitVector()
    measure = m -> _jitter_acc(m, mode, h, pmin, pmax, mpf, used)
    return _per_stretch(measure, marks, relative, seconds, min_pairs, pooled)
end

function jitter(m::PeriodMarks; kwargs...)
    v = jitter([m]; kwargs...)
    return isempty(v) ? NaN : only(v)
end

function jitter(
    data::AbstractVector{<:Real},
    pitch::PitchTrack;
    period_range::Tuple{Real,Real}=_track_period_range(pitch),
    min_correlation::Real=0.45,
    lag_range::Tuple{Real,Real}=(0.8, 1.2),
    kwargs...
)
    marks = period_marks(data, pitch; min_correlation, lag_range)
    return jitter(marks; period_range, kwargs...)
end

jitter(audio::AudioFile, pitch::PitchTrack; kwargs...) =
    jitter(get_data(audio), pitch; kwargs...)
