# Shared numerical helpers: index/time conversions, interpolation, peak refinement,
# FFT layout helpers, resampling, Burg LPC, polynomial roots and auditory scales.
# These are translations of the corresponding routines in Praat's `melder/`, `dwsys/` and
# `fon/Sampled.*` sources.

# ---------------------------------------------------------------------------------------- #
#                                    sampled time axis                                     #
# ---------------------------------------------------------------------------------------- #
# Internal description of a regularly sampled axis, equivalent to Praat's `Sampled`
# (number of samples, step, centre of first sample, domain).
struct SampledAxis{T<:AbstractFloat}
    nx::Int
    dx::T
    x1::T
    xmin::T
    xmax::T

    @inline SampledAxis(
        ::Type{T},
        nx::Int,
        dx::Real,
        x1::Real,
        xmin::Real,
        xmax::Real 
    ) where {T<:AbstractFloat} = new{T}(nx, dx, x1, xmin, xmax)

    # Axis of a sound of `n` samples at sampling frequency `sr`,
    # starting at time 0 (Praat convention).
    @inline SampledAxis(::Type{T}, n::Int, sr::Int) where {T<:AbstractFloat} =
        new{T}(n, 1 / sr, 0.5 / sr, 0, n / sr)
end

@inline index_to_x(a::SampledAxis{T}, i::Int) where{T<:AbstractFloat} =
    a.x1 + (i - 1) * a.dx
@inline x_to_index(a::SampledAxis{T}, x::T) where {T<:AbstractFloat} =
    (x - a.x1) / a.dx + 1
@inline x_to_low_index(a::SampledAxis{T}, x::T) where {T<:AbstractFloat} =
    floor(Int, x_to_index(a, x))
@inline x_to_high_index(a::SampledAxis{T}, x::T) where {T<:AbstractFloat} =
    ceil(Int, x_to_index(a, x))
@inline x_to_nearest_index(a::SampledAxis{T}, x::T) where {T<:AbstractFloat} =
    round_tie_up(x_to_index(a, x))

"Praat's `Melder_iround`: round half up."
@inline round_tie_up(x::Real) = floor(Int, x + 0.5)
"Praat's `Melder_iround_tieDown`: round half down."
@inline round_tie_down(x::Real) = ceil(Int, x - 0.5)

# Praat's `Sampled_shortTermAnalysis`: fit as many analysis frames as possible symmetrically
# in the total duration.
function short_term_analysis(
    a::SampledAxis{T},
    window_duration::T,
    time_step::T
)::Tuple{Int,T}  where {T<:AbstractFloat}
    duration = a.dx * a.nx
    window_duration > duration && throw(ArgumentError("the sound ($(duration) s) is " *
        "shorter than the analysis window ($(window_duration) s)"))
    nframes = floor(Int, (duration - window_duration) / time_step) + 1
    mid = a.x1 - a.dx / 2 + duration / 2
    t1 = mid - nframes * time_step / 2 + time_step / 2
    return nframes, t1
end

# Frame centre times `t1 + (i-1)*time_step` for `i = 1:n`
function frame_times(n::Int, time_step::T, t1::T)::Vector{T} where{T<:AbstractFloat}
    return [t1 + (i - 1) * time_step for i in 1:n]
end

"""
    window_samples(axis, xmin, xmax) -> (imin, imax, n)

Praat's `Sampled_getWindowSamples`: indices of the samples whose centres lie within
`[xmin, xmax]`, clipped to the axis.
"""
@inline function window_samples(a::SampledAxis{T}, xmin, xmax) where {T<:AbstractFloat}
    imin = max(1, ceil(Int, x_to_index(a, xmin)))
    imax = min(a.nx, floor(Int, x_to_index(a, xmax)))
    return imin, imax, imax - imin + 1
end

# ---------------------------------------------------------------------------------------- #
#                                       fft helpers                                        #
# ---------------------------------------------------------------------------------------- #
# Smallest power of two `≥ n` (Praat's `Melder_iroundUpToPowerOfTwo`).
nextpow2(n::Int) = n ≤ 1 ? 1 : 1 << (8 * sizeof(Int) - leading_zeros(n - 1))

# ---------------------------------------------------------------------------------------- #
#                           interpolation and peak refinement                              #
# ---------------------------------------------------------------------------------------- #
const NpeakInterpolateNone = 0
const NpeakInterpolateParabolic = 1
const NpeakInterpolateCubic = 2
const NpeakInterpolateSinc70 = 3
const NpeakInterpolateSinc700 = 4

const NvalInterpolateNearest = 0
const NvalInterpolateLinear = 1
const NvalInterpolateCubic = 2
const NvalInterpolateSinc70 = 70
const NvalInterpolateSinc700 = 700

# Praat's `NUM_interpolate_sinc`: windowed-sinc interpolation of the 1-based vector `y`
# at the real index `x` (constant extrapolation outside `[1, length(y)]`).
function interpolate_sinc(
    y::AbstractVector{<:T},
    x::T,
    maxdepth::Int
)::T where {T<:AbstractFloat}
    n = length(y)
    n < 1 && return T(NaN)
    x < 1 && return y[1]
    x > n && return y[n]

    midleft = floor(Int, x)
    midright = midleft + 1
    x == midleft && return y[midleft]

    depth = min(maxdepth, midright - 1, n - midleft)
    depth ≤ NvalInterpolateNearest && return y[floor(Int, x + one(T) / 2)]
    depth == NvalInterpolateLinear &&
        return y[midleft] + (x - midleft) * (y[midright] - y[midleft])

    if depth == NvalInterpolateCubic
        yl = y[midleft]; yr = y[midright]
        dyl = (yr - y[midleft-1]) / 2; dyr = (y[midright+1] - yl) / 2
        fil = x - midleft; fir = midright - x
        return yl * fir + yr * fil - fil * fir * ((dyr - dyl) / 2 + (fil - one(T) / 2) *
            (dyl + dyr - 2 * (yr - yl)))
    end

    left = midright - depth
    right = midleft + depth
    result = zero(T)

    a = π * (x - midleft)
    halfsina = sin(a) / 2
    aa = a / (x - left + 1)
    daa = π / (x - left + 1)
    cosaa, sinaa = cos(aa), sin(aa)
    cosdaa, sindaa = cos(daa), sin(daa)

    @inbounds for ix in midleft:-1:left
        d = halfsina / a * (1 + cosaa)
        result += y[ix] * d
        a += π
        help = cosaa * cosdaa - sinaa * sindaa
        sinaa = cosaa * sindaa + sinaa * cosdaa
        cosaa = help
        halfsina = -halfsina
    end

    a = π * (midright - x)
    halfsina = sin(a) / 2
    aa = a / (right - x + 1)
    daa = π / (right - x + 1)
    cosaa, sinaa = cos(aa), sin(aa)
    cosdaa, sindaa = cos(daa), sin(daa)

    @inbounds for ix in midright:right
        d = halfsina / a * (1 + cosaa)
        result += y[ix] * d
        a += π
        help = cosaa * cosdaa - sinaa * sindaa
        sinaa = cosaa * sindaa + sinaa * cosdaa
        cosaa = help
        halfsina = -halfsina
    end

    return result
end

# Praat's `NUMminimize_brent`: Brent's one-dimensional minimizer on `[a, b]`.
function minimize_brent(
    f::F,
    a::T,
    b::T,
    tol::T
) where {T<:AbstractFloat,F<:Function}
    golden = T((3 - sqrt(5)) / 2)          # 1 - 1/φ
    sqrt_epsilon = sqrt(eps(T))
    itermax = 60
    v = a + golden * (b - a)
    fv = f(v)
    x = v; w = v
    fx = fv; fw = fv
    for _ in 1:itermax
        middle_range = (a + b) / 2
        tol_act = sqrt_epsilon * abs(x) + tol / 3
        range = b - a
        abs(x - middle_range) + range / 2 ≤ 2 * tol_act && return x, fx
        new_step = golden * (x < middle_range ? b - x : a - x)
        if abs(x - w) ≥ tol_act
            t = (x - w) * (fx - fv)
            q = (x - v) * (fx - fw)
            p = (x - v) * q - (x - w) * t
            q = 2 * (q - t)
            if q > 0
                p = -p
            else
                q = -q
            end
            if (abs(p) < abs(new_step * q) &&
                p > q * (a - x + 2 * tol_act) &&
                p < q * (b - x - 2 * tol_act)
            )
                new_step = p / q
            end
        end
        if abs(new_step) < tol_act
            new_step = new_step > 0 ? tol_act : -tol_act
        end
        t = x + new_step
        ft = f(t)
        if ft ≤ fx
            if t < x
                b = x
            else
                a = x
            end
            v = w; w = x; x = t
            fv = fw
            fw = fx
            fx = ft
        else
            if t < x
                a = t
            else
                b = t
            end
            if ft ≤ fw || w == x
                v = w; w = t
                fv = fw
                fw = ft
            elseif ft ≤ fv || v == x || v == w
                v = t; fv = ft
            end
        end
    end
    return x, fx
end

# Praat's `NUMimproveExtremum`: refine a discrete extremum of `y` at index `ixmid` with
# parabolic, cubic or sinc interpolation (`depth` is one of the `NpeakInterpolateNone*`).
function improve_extremum(
    y::AbstractVector{T},
    ixmid::Int,
    depth::Int,
    ismaximum::Bool
)::Tuple{T,T} where {T<:AbstractFloat}
    n = length(y)
    ixmid ≤ 1 && return y[1], one(T)
    ixmid ≥ n && return y[n], T(n)
    depth ≤ NpeakInterpolateNone && return y[ixmid], T(ixmid)

    if depth == NpeakInterpolateParabolic
        dy = (y[ixmid+1] - y[ixmid-1]) / 2
        d2y = 2 * y[ixmid] - y[ixmid-1] - y[ixmid+1]
        return y[ixmid] + dy * dy / d2y / 2, ixmid + dy / d2y
    end

    vdepth =
        depth == NpeakInterpolateCubic ? NvalInterpolateCubic :
        depth == NpeakInterpolateSinc70 ? NvalInterpolateSinc70 :
        NvalInterpolateSinc700
    sgn = ismaximum ? -one(T) : one(T)
    f = x -> sgn * interpolate_sinc(y, x, vdepth)
    xbest, fbest = minimize_brent(f, T(ixmid - 1), T(ixmid + 1), T(1e-10))

    return sgn * fbest, xbest
end

improve_maximum(y, ixmid, depth) = improve_extremum(y, ixmid, depth, true)
improve_minimum(y, ixmid, depth) = improve_extremum(y, ixmid, depth, false)