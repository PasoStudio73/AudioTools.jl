# ---------------------------------------------------------------------------
# Interpolation and peak refinement (NUMinterpol.cpp)
# ---------------------------------------------------------------------------

const NUM_PEAK_INTERPOLATE_NONE = 0
const NUM_PEAK_INTERPOLATE_PARABOLIC = 1
const NUM_PEAK_INTERPOLATE_CUBIC = 2
const NUM_PEAK_INTERPOLATE_SINC70 = 3
const NUM_PEAK_INTERPOLATE_SINC700 = 4

const NUM_VALUE_INTERPOLATE_NEAREST = 0
const NUM_VALUE_INTERPOLATE_LINEAR = 1
const NUM_VALUE_INTERPOLATE_CUBIC = 2
const NUM_VALUE_INTERPOLATE_SINC70 = 70
const NUM_VALUE_INTERPOLATE_SINC700 = 700

# ---------------------------------------------------------------------------
# Sampled time axis
# ---------------------------------------------------------------------------

"""
    SampledAxis(nx, dx, x1, xmin, xmax)

Internal description of a regularly sampled axis, equivalent to Praat's `Sampled`
(number of samples, step, centre of first sample, domain).
"""
struct SampledAxis
    nx::Int
    dx::Float64
    x1::Float64
    xmin::Float64
    xmax::Float64
end

"Axis of a sound of `n` samples at sampling frequency `fs`, starting at time 0 (Praat convention)."
sound_axis(n::Integer, fs::Real) = SampledAxis(n, 1 / fs, 0.5 / fs, 0.0, n / fs)

@inline index_to_x(a::SampledAxis, i) = a.x1 + (i - 1) * a.dx
@inline x_to_index(a::SampledAxis, x) = (x - a.x1) / a.dx + 1.0
@inline x_to_low_index(a::SampledAxis, x) = floor(Int, x_to_index(a, x))
@inline x_to_high_index(a::SampledAxis, x) = ceil(Int, x_to_index(a, x))
@inline x_to_nearest_index(a::SampledAxis, x) = round_tie_up(x_to_index(a, x))

"Praat's `Melder_iround`: round half up."
@inline round_tie_up(x::Real) = floor(Int, x + 0.5)
"Praat's `Melder_iround_tieDown`: round half down."
@inline round_tie_down(x::Real) = ceil(Int, x - 0.5)

"""
    window_samples(axis, xmin, xmax) -> (imin, imax, n)

Praat's `Sampled_getWindowSamples`: indices of the samples whose centres lie within
`[xmin, xmax]`, clipped to the axis.
"""
@inline function window_samples(a::SampledAxis, xmin, xmax)
    imin = max(1, x_to_high_index(a, xmin))
    imax = min(a.nx, x_to_low_index(a, xmax))
    return imin, imax, imax - imin + 1
end

"""
    short_term_analysis(axis, window_duration, time_step) -> (nframes, t1)

Praat's `Sampled_shortTermAnalysis`: fit as many analysis frames as possible symmetrically
in the total duration.
"""
function short_term_analysis(a::SampledAxis, window_duration::Real, time_step::Real)
    duration = a.dx * a.nx
    window_duration > duration &&
        throw(ArgumentError("the sound ($(duration) s) is shorter than the analysis window ($(window_duration) s)"))
    nframes = floor(Int, (duration - window_duration) / time_step) + 1
    mid = a.x1 - 0.5 * a.dx + 0.5 * duration
    t1 = mid - 0.5 * (nframes * time_step) + 0.5 * time_step
    return nframes, t1
end

"Frame centre times `t1 + (i-1)*dt` for `i = 1:n`."
frame_times(n::Integer, dt::Real, t1::Real) = [t1 + (i - 1) * dt for i in 1:n]


"""
    interpolate_sinc(y, x, maxdepth)

Praat's `NUM_interpolate_sinc`: windowed-sinc interpolation of the 1-based vector `y` at the
real index `x` (constant extrapolation outside `[1, length(y)]`).
"""
function interpolate_sinc(y::AbstractVector{<:Real}, x::Real, maxdepth::Integer)
    n = length(y)
    n < 1 && return NaN
    x < 1 && return Float64(y[1])
    x > n && return Float64(y[n])
    midleft = floor(Int, x)
    midright = midleft + 1
    x == midleft && return Float64(y[midleft])
    depth = min(maxdepth, midright - 1, n - midleft)
    depth <= NUM_VALUE_INTERPOLATE_NEAREST && return Float64(y[floor(Int, x + 0.5)])
    depth == NUM_VALUE_INTERPOLATE_LINEAR && return y[midleft] + (x - midleft) * (y[midright] - y[midleft])
    if depth == NUM_VALUE_INTERPOLATE_CUBIC
        yl = y[midleft]; yr = y[midright]
        dyl = 0.5 * (yr - y[midleft-1]); dyr = 0.5 * (y[midright+1] - yl)
        fil = x - midleft; fir = midright - x
        return yl * fir + yr * fil - fil * fir * (0.5 * (dyr - dyl) + (fil - 0.5) * (dyl + dyr - 2 * (yr - yl)))
    end
    left = midright - depth
    right = midleft + depth
    result = 0.0
    a = π * (x - midleft)
    halfsina = 0.5 * sin(a)
    aa = a / (x - left + 1.0)
    daa = π / (x - left + 1.0)
    cosaa, sinaa = cos(aa), sin(aa)
    cosdaa, sindaa = cos(daa), sin(daa)
    @inbounds for ix in midleft:-1:left
        d = halfsina / a * (1.0 + cosaa)
        result += y[ix] * d
        a += π
        help = cosaa * cosdaa - sinaa * sindaa
        sinaa = cosaa * sindaa + sinaa * cosdaa
        cosaa = help
        halfsina = -halfsina
    end
    a = π * (midright - x)
    halfsina = 0.5 * sin(a)
    aa = a / (right - x + 1.0)
    daa = π / (right - x + 1.0)
    cosaa, sinaa = cos(aa), sin(aa)
    cosdaa, sindaa = cos(daa), sin(daa)
    @inbounds for ix in midright:right
        d = halfsina / a * (1.0 + cosaa)
        result += y[ix] * d
        a += π
        help = cosaa * cosdaa - sinaa * sindaa
        sinaa = cosaa * sindaa + sinaa * cosdaa
        cosaa = help
        halfsina = -halfsina
    end
    return result
end

"""
    minimize_brent(f, a, b, tol) -> (xmin, fmin)

Praat's `NUMminimize_brent`: Brent's one-dimensional minimizer on `[a, b]`.
"""
function minimize_brent(f::F, a::Float64, b::Float64, tol::Float64) where {F}
    golden = 1 - 0.6180339887498948482045868343656381177203
    sqrt_epsilon = sqrt(eps(Float64))
    itermax = 60
    v = a + golden * (b - a)
    fv = f(v)
    x = v; w = v
    fx = fv; fw = fv
    for _ in 1:itermax
        middle_range = (a + b) / 2
        tol_act = sqrt_epsilon * abs(x) + tol / 3
        range = b - a
        abs(x - middle_range) + range / 2 <= 2 * tol_act && return x, fx
        new_step = golden * (x < middle_range ? b - x : a - x)
        if abs(x - w) >= tol_act
            t = (x - w) * (fx - fv)
            q = (x - v) * (fx - fw)
            p = (x - v) * q - (x - w) * t
            q = 2 * (q - t)
            if q > 0
                p = -p
            else
                q = -q
            end
            if abs(p) < abs(new_step * q) && p > q * (a - x + 2 * tol_act) && p < q * (b - x - 2 * tol_act)
                new_step = p / q
            end
        end
        if abs(new_step) < tol_act
            new_step = new_step > 0 ? tol_act : -tol_act
        end
        t = x + new_step
        ft = f(t)
        if ft <= fx
            if t < x
                b = x
            else
                a = x
            end
            v = w; w = x; x = t
            fv = fw; fw = fx; fx = ft
        else
            if t < x
                a = t
            else
                b = t
            end
            if ft <= fw || w == x
                v = w; w = t
                fv = fw; fw = ft
            elseif ft <= fv || v == x || v == w
                v = t; fv = ft
            end
        end
    end
    return x, fx
end

"""
    improve_extremum(y, ixmid, depth, ismaximum) -> (value, ix_real)

Praat's `NUMimproveExtremum`: refine a discrete extremum of `y` at index `ixmid` with
parabolic, cubic or sinc interpolation (`depth` is one of the `NUM_PEAK_INTERPOLATE_*`).
"""
function improve_extremum(y::AbstractVector{<:Real}, ixmid::Integer, depth::Integer, ismaximum::Bool)
    n = length(y)
    ixmid <= 1 && return Float64(y[1]), 1.0
    ixmid >= n && return Float64(y[n]), Float64(n)
    depth <= NUM_PEAK_INTERPOLATE_NONE && return Float64(y[ixmid]), Float64(ixmid)
    if depth == NUM_PEAK_INTERPOLATE_PARABOLIC
        dy = 0.5 * (y[ixmid+1] - y[ixmid-1])
        d2y = 2 * y[ixmid] - y[ixmid-1] - y[ixmid+1]
        return y[ixmid] + 0.5 * dy * dy / d2y, ixmid + dy / d2y
    end
    vdepth = depth == NUM_PEAK_INTERPOLATE_CUBIC ? NUM_VALUE_INTERPOLATE_CUBIC :
             depth == NUM_PEAK_INTERPOLATE_SINC70 ? NUM_VALUE_INTERPOLATE_SINC70 :
             NUM_VALUE_INTERPOLATE_SINC700
    sgn = ismaximum ? -1.0 : 1.0
    f = x -> sgn * interpolate_sinc(y, x, vdepth)
    xbest, fbest = minimize_brent(f, Float64(ixmid - 1), Float64(ixmid + 1), 1e-10)
    return sgn * fbest, xbest
end

improve_maximum(y, ixmid, depth) = improve_extremum(y, ixmid, depth, true)
improve_minimum(y, ixmid, depth) = improve_extremum(y, ixmid, depth, false)
