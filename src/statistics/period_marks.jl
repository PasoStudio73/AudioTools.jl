# ---------------------------------------------------------------------------------------- #
#                                      period marks                                        #
# ---------------------------------------------------------------------------------------- #
# Cycle-level glottal period marks of the voiced stretches of a `PitchTrack`, the shared
# input of [`jitter`](@ref) and [`shimmer`](@ref).

"""
    PeriodMarks

Glottal period marks of one voiced stretch, as returned by [`period_marks`](@ref).

Fields:
* `pos::Vector{Float64}`: sub-sample positions of the marks in the signal (sample `1`
  is the first sample), increasing; `diff(pos)` are the lengths of consecutive periods
  in samples.
* `amp::Vector{Float64}`: peak amplitude of the period around every mark, on the
  polarity of the signal whose peaks are larger (so always `≥ 0` on voiced speech).
* `sr::Int`: sample rate in Hz, to turn periods into seconds.

`length(m)` is the number of marks, `m.pos` and `m.amp` have that length; a stretch
with `n` marks has `n - 1` periods.
"""
struct PeriodMarks
    pos::Vector{Float64}
    amp::Vector{Float64}
    sr::Int
end

Base.length(m::PeriodMarks) = length(m.pos)

"""
    get_periods(m::PeriodMarks) -> Vector{Float64}

Lengths in seconds of the periods between consecutive marks, `diff(m.pos) ./ m.sr`.
"""
get_periods(m::PeriodMarks) = diff(m.pos) ./ m.sr

function Base.show(io::IO, m::PeriodMarks)
    print(io, "PeriodMarks($(length(m)) marks, sr=$(m.sr) Hz)")
end

# Runs of consecutive `true` values of `voiced`, as index ranges.
function _voiced_stretches(voiced::AbstractVector{Bool})
    runs = UnitRange{Int}[]
    k = 1
    n = length(voiced)
    while k <= n
        if voiced[k]
            j = k
            while j < n && voiced[j+1]
                j += 1
            end
            push!(runs, k:j)
            k = j + 1
        else
            k += 1
        end
    end
    return runs
end

# Sub-sample position and height of the peak of y at index i, from the parabola through
# y[i-1], y[i], y[i+1]; the sample itself where that parabola has no maximum.
@inline function _refine_peak(y::AbstractVector, i::Int)
    1 < i < length(y) || return Float64(i), Float64(y[i])
    a, b, c = Float64(y[i-1]), Float64(y[i]), Float64(y[i+1])
    d = a - 2b + c
    d < 0 || return Float64(i), b
    δ = 0.5 * (a - c) / d
    return i + δ, b - 0.25 * (a - c) * δ
end

# Normalized cross-correlation of the windows y[a-h:a+h] and y[b-h:b+h].
@inline function _window_correlation(y::AbstractVector, a::Int, b::Int, h::Int)
    sab = saa = sbb = 0.0
    @inbounds for i in -h:h
        u, v = Float64(y[a+i]), Float64(y[b+i])
        sab += u * v; saa += u * u; sbb += v * v
    end
    d = sqrt(saa * sbb)
    return d > 0 ? sab / d : 0.0
end

# The period that follows (dir = +1) or precedes (dir = -1) the mark at sample t of y,
# whose local period is about P samples: the lag L in [lag_lo P, lag_hi P] whose window of
# one period, centred on t + dir * L, best matches the one centred on t. Returns the
# integer lag and the lag refined by parabolic interpolation of the correlation, or
# `nothing` when the windows would leave y or the best correlation is below
# `min_corr` (the next cycle does not repeat this one).
function _next_period(
    y::AbstractVector,
    t::Int,
    P::Float64,
    dir::Int,
    lag_lo::Float64,
    lag_hi::Float64,
    min_corr::Float64,
    r::Vector{Float64}
)
    h = max(1, round(Int, P / 2))
    Lmin = max(2, ceil(Int, lag_lo * P))
    Lmax = max(Lmin, floor(Int, lag_hi * P))
    far = t + dir * (Lmax + 1)
    (t - h >= 1 && t + h <= length(y) && far - h >= 1 && far + h <= length(y)) ||
        return nothing
    # lags Lmin-1 .. Lmax+1, so that the best one in Lmin..Lmax has both neighbours
    resize!(r, Lmax - Lmin + 3)
    for (i, L) in enumerate(Lmin-1:Lmax+1)
        r[i] = _window_correlation(y, t, t + dir * L, h)
    end
    j = argmax(view(r, 2:length(r)-1)) + 1
    r[j] >= min_corr || return nothing
    a, b, c = r[j-1], r[j], r[j+1]
    d = a - 2b + c
    L = Lmin - 2 + j
    return L, d < 0 ? L + 0.5 * (a - c) / d : Float64(L)
end

# Height of the largest peak of y within h samples of t, refined by parabolic interpolation.
function _peak_height(y::AbstractVector, t::Int, h::Int)
    a, b = max(1, t - h), min(length(y), t + h)
    return _refine_peak(y, a - 1 + argmax(view(y, a:b)))[2]
end

# Local period in samples at sample t (1-based within the stretch starting at sample lo)
# of a stretch of frames `frames`, from the f0 of the nearest frame.
@inline function _local_period(
    f0::AbstractVector,
    sr::Int,
    winstep::Int,
    lo::Int,
    frames::UnitRange{Int},
    t::Int
)
    k = clamp(round(Int, (lo + t - 2) / winstep) + 1, first(frames), last(frames))
    return sr / Float64(f0[k])
end

"""
    period_marks(data, pitch::PitchTrack; min_correlation=0.45,
                 lag_range=(0.8, 1.2)) -> Vector{PeriodMarks}

Glottal period marks of every voiced stretch of `pitch` (a [`PitchTrack`](@ref) of
`data`), one [`PeriodMarks`](@ref) per stretch.

The marks are cycle-level, found by waveform matching in the manner of Praat's
`To PointProcess (periodic, cc)`, guided by the pitch track:
* a stretch of consecutive voiced frames covers the samples within half a hop of their
  centres (frame `k` is centred on sample `1 + (k - 1) * winstep`); the local period at
  a sample is `sr / f0` of the nearest frame of the stretch;
* the signal is taken with the polarity whose peaks are larger, and the first mark is
  its largest peak at least half the longest period away from the stretch ends;
* from every mark, the next one (and, going backwards, the previous one) is one period
  away, the period being the lag between `lag_range[1]` and `lag_range[2]` local
  periods at which one period of waveform around the mark best matches (normalized
  cross-correlation) the waveform that far away, refined to a fraction of a sample by
  parabolic interpolation;
* the chain stops at the ends of the stretch, or where the best match falls below
  `min_correlation` (`0.45`, Praat's default voicing threshold), i.e. where the next
  cycle no longer repeats the current one.

The amplitude of a mark is the height of the largest peak within half a period of it.
Waveform matching measures the period of the whole cycle, so it is not thrown off by
the several similar peaks that formant ringing gives to a cycle, which a peak-picking
measure would jump between.

Stretches too short to hold a mark away from their ends are skipped, so the result may
have fewer entries than the track has voiced stretches.

# References
- P. Boersma and D. Weenink, *Praat: doing phonetics by computer*,
  `Sound: To PointProcess (periodic, cc)`.
"""
function period_marks(
    data::AbstractVector{T},
    pitch::PitchTrack;
    min_correlation::Real=0.45,
    lag_range::Tuple{Real,Real}=(0.8, 1.2)
) where {T<:Real}
    0 < lag_range[1] < 1 < lag_range[2] || throw(ArgumentError("lag_range must satisfy " *
        "0 < lag_range[1] < 1 < lag_range[2], got $lag_range"))
    -1 <= min_correlation <= 1 || throw(ArgumentError("min_correlation must be in " *
        "[-1, 1], got $min_correlation"))
    length(pitch) == 0 && return PeriodMarks[]
    # pitch.setup is abstractly typed: read the scalars once, with concrete types
    setup = pitch.setup
    sr::Int, winstep::Int = setup.sr, setup.winstep
    return _period_marks(data, get_f0(pitch), get_voiced(pitch), sr, winstep,
        Float64(lag_range[1]), Float64(lag_range[2]), Float64(min_correlation))
end

function _period_marks(
    data::AbstractVector{T},
    f0::AbstractVector,
    voiced::AbstractVector{Bool},
    sr::Int,
    winstep::Int,
    lag_lo::Float64,
    lag_hi::Float64,
    min_corr::Float64
) where {T<:Real}
    n = length(data)
    marks = PeriodMarks[]
    r = Float64[]
    for frames in _voiced_stretches(voiced)
        lo = max(1, 1 + (first(frames) - 1) * winstep - winstep ÷ 2)
        hi = min(n, 1 + (last(frames) - 1) * winstep + winstep ÷ 2)
        lo < hi || continue

        x = view(data, lo:hi)
        y = maximum(x) >= -minimum(x) ? Float64.(x) : -Float64.(x)
        m = length(y)

        # start on the largest peak at least half the longest period from either end
        margin = ceil(Int, sr / minimum(view(f0, frames)) / 2) + 1
        m > 2margin || continue
        t0 = margin + argmax(view(y, margin+1:m-margin))

        period(t) = _local_period(f0, sr, winstep, lo, frames, t)
        anchor = [t0]                     # integer mark positions, to winstep from
        pos = [_refine_peak(y, t0)[1]]    # sub-sample mark positions
        while (np = _next_period(y, last(anchor), period(last(anchor)), +1,
            lag_lo, lag_hi, min_corr, r)) !== nothing
            @show anchor
            push!(anchor, last(anchor) + np[1]); push!(pos, last(pos) + np[2])
        end
        while (np = _next_period(y, first(anchor), period(first(anchor)), -1,
            lag_lo, lag_hi, min_corr, r)) !== nothing
            pushfirst!(anchor, first(anchor) - np[1]); pushfirst!(pos, first(pos) - np[2])
        end

        amp = [_peak_height(y, t, max(1, round(Int, period(t) / 2))) for t in anchor]
        push!(marks, PeriodMarks(pos .+ (lo - 1), amp, sr))
    end

    marks2 = PeriodMarks[]
    r = Float64[]

    n = length(data)
    k = [min((i - 1 + winstep ÷ 2) ÷ winstep + 1, length(voiced)) for i in 1:n]

    lo, hi = 1, length(voiced)
    frames = lo:hi

    mask = voiced[k]
    voiced_data = data[mask]

    # for frames in _voiced_stretches(voiced)
    #     lo = max(1, 1 + (first(frames) - 1) * winstep - winstep ÷ 2)
    #     hi = min(n, 1 + (last(frames) - 1) * winstep + winstep ÷ 2)
    #     lo < hi || continue

        x = voiced_data
        y = maximum(x) >= -minimum(x) ? Float64.(x) : -Float64.(x)
        m = length(y)

        # start on the largest peak at least half the longest period from either end
        margin = ceil(Int, sr / minimum(view(f0, frames)) / 2) + 1
        # m > 2margin || continue
        t0 = margin + argmax(view(y, margin+1:m-margin))

        period2(t) = _local_period(f0, sr, winstep, lo, frames, t)
        anchor = [t0]                     # integer mark positions, to winstep from
        pos = [_refine_peak(y, t0)[1]]    # sub-sample mark positions
        while (np = _next_period(y, last(anchor), period2(last(anchor)), +1,
            lag_lo, lag_hi, min_corr, r)) !== nothing
            push!(anchor, last(anchor) + np[1]); push!(pos, last(pos) + np[2])
        end
        while (np = _next_period(y, first(anchor), period2(first(anchor)), -1,
            lag_lo, lag_hi, min_corr, r)) !== nothing
            pushfirst!(anchor, first(anchor) - np[1]); pushfirst!(pos, first(pos) - np[2])
        end

        amp = [_peak_height(y, t, max(1, round(Int, period2(t) / 2))) for t in anchor]
        push!(marks2, PeriodMarks(pos .+ (lo - 1), amp, sr))
    # end
    return marks
end
