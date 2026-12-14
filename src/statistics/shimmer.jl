# ---------------------------------------------------------------------------------------- #
#                                        shimmer                                           #
# ---------------------------------------------------------------------------------------- #
# Cycle-to-cycle variation of the peak amplitude of the glottal periods, after Praat's
# definitions (Praat manual, "Voice 3. Shimmer").

"""
    SHIMMER_KINDS

The shimmer measures [`shimmer`](@ref) computes, selected with `kind`:
`:local`, `:db`, `:apq3`, `:apq5`, `:apq11`, `:dda`.
"""
const SHIMMER_KINDS = (:local, :db, :apq3, :apq5, :apq11, :dda)

# (mode, half-width, relative) of every kind
function _shimmer_spec(kind::Symbol)
    kind === :local && return _PAIR, 0, true
    kind === :db && return _PAIR_DB, 0, false
    kind === :apq3 && return _QUOTIENT, 1, true
    kind === :apq5 && return _QUOTIENT, 2, true
    kind === :apq11 && return _QUOTIENT, 5, true
    kind === :dda && return _SECOND, 1, true
    throw(ArgumentError("unknown shimmer kind :$kind, expected one of $SHIMMER_KINDS"))
end

# sums of the shimmer terms of one stretch: the amplitude of period i is the peak
# amplitude at the mark that starts it; a period is usable when its length is in range
# and its amplitude positive, two consecutive ones when both their lengths and their
# amplitudes are within the maximum factors
function _shimmer_acc(m::PeriodMarks, mode::Int, h::Int, pmin::Float64, pmax::Float64,
    max_period_factor::Float64, max_amplitude_factor::Float64, used::BitVector)
    periods = diff(m.pos)
    np = length(periods)
    amp = m.amp[1:np]
    vok, pok = _period_masks(periods, pmin * m.sr, pmax * m.sr, max_period_factor)
    @inbounds for i in 1:np
        vok[i] &= amp[i] > 0
    end
    @inbounds for i in 1:np-1
        A1, A2 = amp[i], amp[i+1]
        pok[i] &= max(A1, A2) <= max_amplitude_factor * min(A1, A2)
    end
    s, ns, su, nu = _perturbation_sums(amp, vok, pok, mode, h, used)
    return _PerturbAcc(s, ns, su, nu)
end

"""
    shimmer(marks::AbstractVector{PeriodMarks}; kind=:local, period_range=(0.0001, 0.02),
            max_period_factor=1.3, max_amplitude_factor=1.6, min_pairs=3,
            pooled=false) -> Vector{Float64}
    shimmer(m::PeriodMarks; kwargs...) -> Float64
    shimmer(data, pitch::PitchTrack; kind=:local, period_range, max_period_factor=1.3,
            max_amplitude_factor=1.6, min_pairs=3, pooled=false, min_correlation=0.45,
            lag_range=(0.8, 1.2)) -> Vector{Float64}

Shimmer, the cycle-to-cycle variation of the peak amplitude of the glottal periods, of
every voiced stretch, from the period marks of [`period_marks`](@ref) (computed from
`data` and `pitch`, or given). With `A[i]` the peak amplitude of period `i` (the
amplitude of the mark that starts it), the measures (`kind`) follow Praat:

| `kind`   | Praat name         | value                                                       |
|:---------|:-------------------|:------------------------------------------------------------|
| `:local` | Shimmer (local)    | `⟨abs(A[i+1] - A[i])⟩ / ⟨A⟩`, a fraction (0.01 = 1 %)       |
| `:db`    | Shimmer (local, dB)| `⟨abs(20 log10(A[i+1] / A[i]))⟩`, in dB                     |
| `:apq3`  | Shimmer (apq3)     | `⟨abs(A[i] - mean(A[i-1:i+1]))⟩ / ⟨A⟩`                      |
| `:apq5`  | Shimmer (apq5)     | `⟨abs(A[i] - mean(A[i-2:i+2]))⟩ / ⟨A⟩`                      |
| `:apq11` | Shimmer (apq11)    | `⟨abs(A[i] - mean(A[i-5:i+5]))⟩ / ⟨A⟩`                      |
| `:dda`   | Shimmer (dda)      | `⟨abs(A[i+1] - 2A[i] + A[i-1])⟩ / ⟨A⟩`, i.e. `3 × :apq3`    |

`⟨·⟩` is the mean over the windows of consecutive periods that can be used: every
period in the window lies in `period_range` (seconds) and has a positive amplitude, and
every two consecutive periods differ in length by at most `max_period_factor` (`1.3`)
and in amplitude by at most `max_amplitude_factor` (`1.6`), the larger over the smaller,
as in Praat. `⟨A⟩` is the mean amplitude of the periods that take part in at least one
of those windows.

A stretch gives a value only with at least `min_pairs` usable windows; stretches with
fewer are left out, so the result can be empty. With `pooled = true` the windows of all
stretches are averaged together, as Praat measures a whole selection, and the result
has one value (or none).

The `PitchTrack` method computes the marks with `min_correlation` and `lag_range`
(see [`period_marks`](@ref)) and takes `period_range` from the pitch range of the
track, `(1 / fmax, 1 / fmin)`; the `PeriodMarks` methods default to Praat's period
floor and ceiling, `(0.0001, 0.02)` s.

Praat takes the amplitude of a period as the peak of the signal between its two
pulses; here it is the peak within half a period of the mark that starts it, which
waveform-matched marks place on the main peak of the cycle.

# References
- P. Boersma and D. Weenink, *Praat: doing phonetics by computer*, manual page
  "Voice 3. Shimmer".
"""
function shimmer(
    marks::AbstractVector{PeriodMarks};
    kind::Symbol=:local,
    period_range::Tuple{Real,Real}=(0.0001, 0.02),
    max_period_factor::Real=1.3,
    max_amplitude_factor::Real=1.6,
    min_pairs::Int=3,
    pooled::Bool=false
)
    _check_perturbation_args(period_range, max_period_factor, min_pairs)
    max_amplitude_factor >= 1 || throw(ArgumentError("max_amplitude_factor must be " *
        "≥ 1, got $max_amplitude_factor"))
    mode, h, relative = _shimmer_spec(kind)
    pmin, pmax = Float64(period_range[1]), Float64(period_range[2])
    mpf, maf = Float64(max_period_factor), Float64(max_amplitude_factor)
    used = BitVector()
    measure = m -> _shimmer_acc(m, mode, h, pmin, pmax, mpf, maf, used)
    return _per_stretch(measure, marks, relative, false, min_pairs, pooled)
end

function shimmer(m::PeriodMarks; kwargs...)
    v = shimmer([m]; kwargs...)
    return isempty(v) ? NaN : only(v)
end

function shimmer(
    data::AbstractVector{<:Real},
    pitch::PitchTrack;
    period_range::Tuple{Real,Real}=_track_period_range(pitch),
    min_correlation::Real=0.45,
    lag_range::Tuple{Real,Real}=(0.8, 1.2),
    kwargs...
)
    marks = period_marks(data, pitch; min_correlation, lag_range)
    return shimmer(marks; period_range, kwargs...)
end

shimmer(audio::AudioFile, pitch::PitchTrack; kwargs...) =
    shimmer(get_data(audio), pitch; kwargs...)
