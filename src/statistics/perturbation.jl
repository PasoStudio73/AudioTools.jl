# ---------------------------------------------------------------------------------------- #
#                           cycle-to-cycle perturbation measures                           #
# ---------------------------------------------------------------------------------------- #
# The machinery shared by [`jitter`](@ref) (perturbation of the period lengths) and
# [`shimmer`](@ref) (perturbation of the period amplitudes), after Praat's definitions.
#
# A measure averages a "term" over windows of consecutive values x[lo:hi]: the absolute
# difference of two neighbours (local), the distance of a value from the mean of its
# 2h + 1 neighbourhood (RAP, PPQ5, APQn), or the absolute second difference (DDP, DDA).
# A window is used only when every value in it is usable (`vok`) and every pair of
# consecutive values in it is usable (`pok`, e.g. two periods that differ by less than
# the maximum period factor): a larger jump is a tracking error, not a perturbation.

# how the term of a window is computed
const _PAIR = 1        # |x[i+1] - x[i]|,                window i:i+1
const _QUOTIENT = 2    # |x[i] - mean(x[i-h:i+h])|,      window i-h:i+h
const _SECOND = 3      # |x[i+1] - 2x[i] + x[i-1]|,      window i-1:i+1
const _PAIR_DB = 4     # |20 log10(x[i+1] / x[i])|,       window i:i+1

# Sum and count of the terms over every usable window of x, and sum and count of the
# values that are part of at least one usable window (the denominator of the relative
# measures). `used` is scratch space of length(x).
function _perturbation_sums(
    x::AbstractVector{Float64},
    vok::AbstractVector{Bool},
    pok::AbstractVector{Bool},
    mode::Int,
    h::Int,
    used::BitVector
)
    n = length(x)
    resize!(used, n)
    fill!(used, false)
    hl, hr = mode == _QUOTIENT ? (h, h) : mode == _SECOND ? (1, 1) : (0, 1)
    s, ns = 0.0, 0
    @inbounds for i in 1+hl:n-hr
        lo, hi = i - hl, i + hr
        ok = true
        for j in lo:hi
            vok[j] || (ok = false; break)
        end
        ok || continue
        for j in lo:hi-1
            pok[j] || (ok = false; break)
        end
        ok || continue
        term = if mode == _PAIR
            abs(x[i+1] - x[i])
        elseif mode == _PAIR_DB
            abs(20 * log10(x[i+1] / x[i]))
        elseif mode == _SECOND
            abs(x[i+1] - 2x[i] + x[i-1])
        else
            m = 0.0
            for j in lo:hi
                m += x[j]
            end
            abs(x[i] - m / (2h + 1))
        end
        s += term; ns += 1
        for j in lo:hi
            used[j] = true
        end
    end
    su, nu = 0.0, 0
    @inbounds for i in 1:n
        used[i] && (su += x[i]; nu += 1)
    end
    return s, ns, su, nu
end

# accumulated sums of one or several stretches
mutable struct _PerturbAcc
    s::Float64
    ns::Int
    su::Float64
    nu::Int
end
_PerturbAcc() = _PerturbAcc(0.0, 0, 0.0, 0)

function _add!(a::_PerturbAcc, (s, ns, su, nu)::Tuple{Float64,Int,Float64,Int})
    a.s += s; a.ns += ns; a.su += su; a.nu += nu
    return a
end

# Final value of a measure from its sums: the mean term, divided by the mean used value
# when `relative`, scaled by `scale`; NaN with fewer than `min_pairs` terms.
@inline function _perturbation_value(a::_PerturbAcc, relative::Bool, scale::Float64,
    min_pairs::Int)
    (a.ns >= min_pairs && a.ns > 0) || return NaN
    v = a.s / a.ns
    relative && (v /= a.su / a.nu)
    return v * scale
end

# usable periods (in samples) and usable pairs of consecutive periods
function _period_masks(periods::Vector{Float64}, pmin::Float64, pmax::Float64,
    max_period_factor::Float64)
    np = length(periods)
    vok = Bool[pmin <= p <= pmax for p in periods]
    pok = Vector{Bool}(undef, max(np - 1, 0))
    @inbounds for i in 1:np-1
        T1, T2 = periods[i], periods[i+1]
        pok[i] = max(T1, T2) <= max_period_factor * min(T1, T2)
    end
    return vok, pok
end

function _check_perturbation_args(period_range, max_period_factor, min_pairs)
    0 <= period_range[1] < period_range[2] || throw(ArgumentError("period_range must " *
        "satisfy 0 ≤ period_range[1] < period_range[2] (seconds), got $period_range"))
    max_period_factor >= 1 || throw(ArgumentError("max_period_factor must be ≥ 1, got " *
        "$max_period_factor"))
    min_pairs >= 1 || throw(ArgumentError("min_pairs must be ≥ 1, got $min_pairs"))
    return nothing
end

# period range in seconds of a pitch track: the periods of its f0 search range
_track_period_range(p::PitchTrack) =
    (1.0 / p.setup.pitchrange[2], 1.0 / p.setup.pitchrange[1])

# Apply `measure(m)::_PerturbAcc` to every stretch: one value per stretch that has
# enough terms (stretches with too few are left out), or with `pooled` a single value
# from the sums over all stretches (empty when too few terms in total). `relative`
# divides by the mean used value, `seconds` divides by the sample rate (samples → s).
function _per_stretch(
    measure::F,
    marks::AbstractVector{PeriodMarks},
    relative::Bool,
    seconds::Bool,
    min_pairs::Int,
    pooled::Bool
) where {F}
    out = Float64[]
    total = _PerturbAcc()
    scale = 1.0
    for m in marks
        a = measure(m)::_PerturbAcc
        scale = seconds ? 1.0 / m.sr : 1.0
        if pooled
            _add!(total, (a.s, a.ns, a.su, a.nu))
        else
            v = _perturbation_value(a, relative, scale, min_pairs)
            isnan(v) || push!(out, v)
        end
    end
    if pooled
        v = _perturbation_value(total, relative, scale, min_pairs)
        isnan(v) || push!(out, v)
    end
    return out
end
