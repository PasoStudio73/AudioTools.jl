# ---------------------------------------------------------------------------------------- #
#                                      interpolation                                       #
# ---------------------------------------------------------------------------------------- #
# Translations of Praat's `melder/NUMinterpol.cpp`. They serve the analyses that compute in
# Float64 (pitch, harmonicity, pulses, formants, resampling): locating an interpolated peak
# of a Float32 function is only accurate to about `sqrt(eps(Float32))`, far from the
# `rtol = 1e-5` the results must keep.

# interpolate_sinc(y, x, maxdepth) -> Float64: Praat's `NUM_interpolate_sinc`, windowed-sinc
# interpolation of `y` at the real index `x`, constant extrapolation outside
# `[1, length(y)]`. Near the edges the depth drops to what is available: depth 0 is the
# nearest sample, 1 linear and 2 cubic interpolation.
function interpolate_sinc(y::AbstractVector{Float64}, x::Float64, maxdepth::Int)
    n = length(y)
    n < 1 && return NaN
    x < 1 && return y[1]
    x > n && return y[n]
    midleft = floor(Int, x)
    midright = midleft + 1
    x == midleft && return y[midleft]
    depth = min(maxdepth, midright - 1, n - midleft)
    depth ≤ 0 && return y[floor(Int, x + 0.5)]
    depth == 1 && return y[midleft] + (x - midleft) * (y[midright] - y[midleft])
    if depth == 2
        yl = y[midleft]
        yr = y[midright]
        dyl = 0.5 * (yr - y[midleft-1])
        dyr = 0.5 * (y[midright+1] - yl)
        fil = x - midleft
        fir = midright - x
        return yl * fir + yr * fil -
               fil * fir * (0.5 * (dyr - dyl) + (fil - 0.5) * (dyl + dyr - 2 * (yr - yl)))
    end
    left = midright - depth
    right = midleft + depth
    # left half: the sinc and its raised-cosine window are advanced by rotation
    # (cos/sin addition formulas), as in Praat, instead of calling sin/cos per sample
    a = π * (x - midleft)
    result = _sinc_half(0.0, y, midleft:-1:left, a, a / (x - left + 1.0),
                        π / (x - left + 1.0))
    # right half, accumulated onto the left one in Praat's order
    a = π * (midright - x)
    return _sinc_half(result, y, midright:right, a, a / (right - x + 1.0),
                      π / (right - x + 1.0))
end

# One half of the windowed-sinc sum of `interpolate_sinc`, added to `result`: `a` is π
# times the distance of the first sample to `x`, `aa` the window's phase there and `daa`
# its step per sample.
@inline function _sinc_half(result::Float64, y::AbstractVector{Float64}, indices,
                            a::Float64, aa::Float64, daa::Float64)
    halfsina = 0.5 * sin(a)
    cosaa, sinaa = cos(aa), sin(aa)
    cosdaa, sindaa = cos(daa), sin(daa)
    @inbounds for ix in indices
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

# minimize_brent(f, a, b, tol) -> (xmin, fmin): Praat's `NUMminimize_brent`, Brent's
# one-dimensional minimization on `[a, b]` (golden section with parabolic steps).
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
        abs(x - middle_range) + range / 2 ≤ 2 * tol_act && return x, fx
        # golden-section step, replaced by a parabolic step when that one is acceptable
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
            if abs(p) < abs(new_step * q) && p > q * (a - x + 2 * tol_act) &&
               p < q * (b - x - 2 * tol_act)
                new_step = p / q
            end
        end
        if abs(new_step) < tol_act
            new_step = new_step > 0 ? tol_act : -tol_act
        end
        t = x + new_step
        ft = f(t)
        # shrink the bracket and update the three best points
        if ft ≤ fx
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
            if ft ≤ fw || w == x
                v = w; w = t
                fv = fw; fw = ft
            elseif ft ≤ fv || v == x || v == w
                v = t; fv = ft
            end
        end
    end
    return x, fx
end

# Peak refinement methods of `improve_extremum` (Praat's `NUM_PEAK_INTERPOLATE_*`).
# parabola through the extremum and its two neighbours
struct ParabolicPeak <: AbstractPeakInterpolation end
# Brent maximization of the sinc interpolation of depth `D` (70 or 700)
struct SincPeak{D} <: AbstractPeakInterpolation end

# improve_extremum(y, ixmid, method, ismaximum) -> (value, ix_real): Praat's
# `NUMimproveExtremum`, refine the discrete extremum of `y` at index `ixmid`.
function improve_extremum(y::AbstractVector{Float64}, ixmid::Int,
                          method::AbstractPeakInterpolation, ismaximum::Bool)
    n = length(y)
    ixmid ≤ 1 && return y[1], 1.0
    ixmid ≥ n && return y[n], Float64(n)
    return _improve_extremum(y, ixmid, method, ismaximum)
end

@inline function _improve_extremum(y::AbstractVector{Float64}, ixmid::Int, ::ParabolicPeak,
                                   ::Bool)
    dy = 0.5 * (y[ixmid+1] - y[ixmid-1])
    d2y = 2 * y[ixmid] - y[ixmid-1] - y[ixmid+1]
    return y[ixmid] + 0.5 * dy * dy / d2y, ixmid + dy / d2y
end

function _improve_extremum(y::AbstractVector{Float64}, ixmid::Int, ::SincPeak{D},
                           ismaximum::Bool) where {D}
    sign = ismaximum ? -1.0 : 1.0
    # Brent minimizes, so a maximum is found as the minimum of the negated interpolation
    xbest, fbest = minimize_brent(x -> sign * interpolate_sinc(y, x, D),
                                  Float64(ixmid - 1), Float64(ixmid + 1), 1e-10)
    return sign * fbest, xbest
end

# quantile_sorted(v, q) -> Float64: Praat's `NUMquantile` on an already sorted vector.
function quantile_sorted(v::AbstractVector{Float64}, q::Real)
    n = length(v)
    n == 0 && return NaN
    n == 1 && return v[1]
    place = q * n + 0.5
    left = clamp(floor(Int, place), 1, n - 1)
    dif = v[left+1] - v[left]
    dif == 0 && return v[left]
    return v[left] + (place - left) * dif
end

# ---------------------------------------------------------------------------------------- #
#                                    special functions                                     #
# ---------------------------------------------------------------------------------------- #

# bessel_i0_f(x): Praat's `NUMbessel_i0_f`, the polynomial approximations 9.8.1 and 9.8.2 of
# Abramowitz & Stegun for the modified Bessel function I₀.
function bessel_i0_f(x::Float64)
    x < 0 && return bessel_i0_f(-x)
    if x < 3.75
        t = (x / 3.75)^2
        return 1.0 + t * (3.5156229 + t * (3.0899424 + t * (1.2067492 + t * (0.2659732 +
               t * (0.0360768 + t * 0.0045813)))))
    end
    t = 3.75 / x
    return exp(x) / sqrt(x) * (0.39894228 + t * (0.01328592 + t * (0.00225319 +
           t * (-0.00157565 + t * (0.00916281 + t * (-0.02057706 + t * (0.02635537 +
           t * (-0.01647633 + t * 0.00392377))))))))
end

# erf_series(x): the error function from the everywhere-positive series
# erf(x) = 2/√π · exp(-x²) · Σ 2ⁿ x²ⁿ⁺¹ / (1·3···(2n+1)), with no cancellation, accurate
# to a few ulps for the moderate arguments used here; erf(-x) = -erf(x).
function erf_series(x::Float64)
    x < 0 && return -erf_series(-x)
    x == 0 && return 0.0
    x > 6.0 && return 1.0
    x2 = x * x
    term = x
    total = x
    n = 0
    while term ≥ 1e-17 * total
        n += 1
        term *= 2x2 / (2n + 1)
        total += term
    end
    return min(1.0, 2.0 / sqrt(π) * exp(-x2) * total)
end

# Praat's `NUMlog2`: `log(x) * log2(e)`, which can differ from `log2(x)` in the last bit
# (for example for x = 8); the SHS and SPINET frequency grids depend on that bit.
@inline praat_log2(x::Real) = log(x) * 1.4426950408889634

# Smallest power of two ≥ n (Praat's `Melder_iroundUpToPowerOfTwo`).
nextpow2(n::Integer) = n ≤ 1 ? 1 : 1 << (8 * sizeof(Int) - leading_zeros(n - 1))

# ---------------------------------------------------------------------------------------- #
#                                 cubic spline interpolation                               #
# ---------------------------------------------------------------------------------------- #
# Praat's `dwsys/NUM2.cpp`, after Numerical Recipes.

# spline_second_derivatives!(y2, x, y, u): Praat's
# `NUMcubicSplineInterpolation_getSecondDerivatives` with natural boundary conditions
# (`yp1 = ypn = 1e30`); `u` is scratch space of length `length(x) - 1`.
function spline_second_derivatives!(y2::AbstractVector{Float64}, x::AbstractVector{Float64},
                                    y::AbstractVector{Float64}, u::AbstractVector{Float64})
    n = length(x)
    y2[1] = u[1] = 0.0
    # decomposition loop of the tridiagonal system
    @inbounds for i in 2:n-1
        sig = (x[i] - x[i-1]) / (x[i+1] - x[i-1])
        p = sig * y2[i-1] + 2.0
        y2[i] = (sig - 1.0) / p
        ui = (y[i+1] - y[i]) / (x[i+1] - x[i]) - (y[i] - y[i-1]) / (x[i] - x[i-1])
        u[i] = (6.0 * ui / (x[i+1] - x[i-1]) - sig * u[i-1]) / p
    end
    y2[n] = 0.0
    # back substitution
    @inbounds for k in n-1:-1:1
        y2[k] = y2[k] * y2[k+1] + u[k]
    end
    return y2
end

# spline_interpolate(x, y, y2, xin): Praat's `NUMcubicSplineInterpolation`, the spline
# through `(x, y)` with second derivatives `y2`, evaluated at `xin`. `x` is sorted
# ascending (the bisection depends on it) with distinct values.
function spline_interpolate(x::AbstractVector{Float64}, y::AbstractVector{Float64},
                            y2::AbstractVector{Float64}, xin::Float64)
    klo = 1
    khi = length(x)
    # bisection for the interval that holds `xin`
    @inbounds while khi - klo > 1
        k = (khi + klo) >> 1
        if x[k] > xin
            khi = k
        else
            klo = k
        end
    end
    @inbounds begin
        h = x[khi] - x[klo]
        a = (x[khi] - xin) / h
        b = (xin - x[klo]) / h
        return a * y[klo] + b * y[khi] +
               ((a^3 - a) * y2[klo] + (b^3 - b) * y2[khi]) * (h * h) / 6.0
    end
end
