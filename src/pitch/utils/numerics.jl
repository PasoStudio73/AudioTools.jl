# ---------------------------------------------------------------------------------------- #
#                                      interpolation                                       #
# ---------------------------------------------------------------------------------------- #
# Translations of Praat's `melder/NUMinterpol.cpp`. They serve the analyses that compute in
# T (pitch, harmonicity, pulses, formants, resampling): locating an interpolated peak
# of a Float32 function is only accurate to about `sqrt(eps(Float32))`, far from the
# `rtol = 1e-5` the results must keep.

# interpolate_sinc(y, data, maxdepth) -> T: Praat's `NUM_interpolate_sinc`, windowed-sinc
# interpolation of `y` at the real index `data`, constant extrapolation outside
# `[1, length(y)]`. Near the edges the depth drops to what is available: depth 0 is the
# nearest sample, 1 linear and 2 cubic interpolation.
function interpolate_sinc(
    y::AbstractVector{T},
    data::T,
    maxdepth::Int
) where {T<:AbstractFloat}
    n = length(y)
    n < 1 && return NaN
    data < 1 && return y[1]
    data > n && return y[n]
    midleft = floor(Int, data)
    midright = midleft + 1
    data == midleft && return y[midleft]
    depth = min(maxdepth, midright - 1, n - midleft)
    depth ≤ 0 && return y[floor(Int, data + 0.5)]
    depth == 1 && return y[midleft] + (data - midleft) * (y[midright] - y[midleft])
    if depth == 2
        yl = y[midleft]
        yr = y[midright]
        dyl = 0.5 * (yr - y[midleft-1])
        dyr = 0.5 * (y[midright+1] - yl)
        fil = data - midleft
        fir = midright - data
        return yl * fir + yr * fil -
               fil * fir * (0.5 * (dyr - dyl) + (fil - 0.5) * (dyl + dyr - 2 * (yr - yl)))
    end
    left = midright - depth
    right = midleft + depth
    # left half: the sinc and its raised-cosine window are advanced by rotation
    # (cos/sin addition formulas), as in Praat, instead of calling sin/cos per sample
    a = T(π * (data - midleft))

    result = _sinc_half(
        zero(T),
        y,
        midleft:-1:left,
        a,
        a / (data - left + one(T)),
        T(π / (data - left + 1.0))
    )
    # right half, accumulated onto the left one in Praat's order
    a = T(π * (midright - data))

    return _sinc_half(
        result,
        y,
        midright:right,
        a,
        a / (right - data + one(T)),
        T(π / (right - data + 1.0))
    )
end

# One half of the windowed-sinc sum of `interpolate_sinc`, added to `result`: `a` is π
# times the distance of the first sample to `data`, `aa` the window's phase there and `daa`
# its step per sample.
@inline function _sinc_half(
    result::T,
    y::AbstractVector{T},
    indices::Union{UnitRange{S},StepRange{S,S}},
    a::T,
    aa::T,
    daa::T
) where {T<:AbstractFloat,S<:Int}
    halfsina = 0.5 * sin(a)
    cosaa, sinaa = cos(aa), sin(aa)
    cosdaa, sindaa = cos(daa), sin(daa)

    @inbounds for ix in indices
        d = halfsina / a * (one(T) + cosaa)
        result += y[ix] * d
        a += π
        help = cosaa * cosdaa - sinaa * sindaa
        sinaa = cosaa * sindaa + sinaa * cosdaa
        cosaa = help
        halfsina = -halfsina
    end

    return T(result)
end

# minimize_brent(f, a, b, tol) -> (xmin, fmin): Praat's `NUMminimize_brent`, Brent's
# one-dimensional minimization on `[a, b]` (golden section with parabolic steps).
function minimize_brent(f::F, a::T, b::T, tol::T) where {T<:AbstractFloat,F}
    golden = T(1 - 0.6180339887498948482045868343656381177203)
    sqrt_epsilon = sqrt(eps(T))
    itermax = 60
    v = a + golden * (b - a)
    fv = f(v)
    data = v; w = v
    fx = fv; fw = fv
    for _ in 1:itermax
        middle_range = (a + b) / 2
        tol_act = sqrt_epsilon * abs(data) + tol / 3
        range = b - a
        abs(data - middle_range) + range / 2 ≤ 2 * tol_act && return data, fx
        # golden-section step, replaced by a parabolic step when that one is acceptable
        new_step = golden * (data < middle_range ? b - data : a - data)
        if abs(data - w) ≥ tol_act
            t = (data - w) * (fx - fv)
            q = (data - v) * (fx - fw)
            p = (data - v) * q - (data - w) * t
            q = 2 * (q - t)
            if q > 0
                p = -p
            else
                q = -q
            end
            if abs(p) < abs(new_step * q) && p > q * (a - data + 2 * tol_act) &&
               p < q * (b - data - 2 * tol_act)
                new_step = p / q
            end
        end
        if abs(new_step) < tol_act
            new_step = new_step > 0 ? tol_act : -tol_act
        end
        t = data + new_step
        ft = f(t)
        # shrink the bracket and update the three best points
        if ft ≤ fx
            if t < data
                b = data
            else
                a = data
            end
            v = w; w = data; data = t
            fv = fw; fw = fx; fx = ft
        else
            if t < data
                a = t
            else
                b = t
            end
            if ft ≤ fw || w == data
                v = w; w = t
                fv = fw; fw = ft
            elseif ft ≤ fv || v == data || v == w
                v = t; fv = ft
            end
        end
    end
    return data, fx
end

# Peak refinement methods of `improve_extremum` (Praat's `NUM_PEAK_INTERPOLATE_*`).
# parabola through the extremum and its two neighbours
struct ParabolicPeak <: AbstractPeakInterpolation end
# Brent maximization of the sinc interpolation of depth `D` (70 or 700)
struct SincPeak{D} <: AbstractPeakInterpolation end

# improve_extremum(y, ixmid, method, ismaximum) -> (value, ix_real): Praat's
# `NUMimproveExtremum`, refine the discrete extremum of `y` at index `ixmid`.
function improve_extremum(
    y::AbstractVector{T},
    ixmid::Int,
    method::AbstractPeakInterpolation,
    ismaximum::Bool
) where {T<:AbstractFloat}
    n = length(y)
    ixmid ≤ 1 && return y[1], one(T)
    ixmid ≥ n && return y[n], T(n)

    return _improve_extremum(y, ixmid, method, ismaximum)
end

@inline function _improve_extremum(
    y::AbstractVector{T},
    ixmid::Int,
    ::ParabolicPeak,
    ::Bool
) where {T<:AbstractFloat}
    dy = 0.5 * (y[ixmid+1] - y[ixmid-1])
    d2y = 2 * y[ixmid] - y[ixmid-1] - y[ixmid+1]

    return y[ixmid] + 0.5 * dy * dy / d2y, ixmid + dy / d2y
end

function _improve_extremum(
    y::AbstractVector{T},
    ixmid::Int,
    ::SincPeak{D},
    ismaximum::Bool
) where {T<:AbstractFloat,D}
    sign = ismaximum ? -one(T) : one(T)
    # Brent minimizes, so a maximum is found as the minimum of the negated interpolation
    xbest, fbest = minimize_brent(
        data -> sign * interpolate_sinc(y, data, D), T(ixmid - 1), T(ixmid + 1), T(1e-10))

    return sign * fbest, xbest
end

# quantile_sorted(v, q) -> T: Praat's `NUMquantile` on an already sorted vector.
function quantile_sorted(v::AbstractVector{T}, q::T) where {T<:AbstractFloat}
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

# bessel_i0_f(data): Praat's `NUMbessel_i0_f`, the polynomial approximations 9.8.1 and 9.8.2 of
# Abramowitz & Stegun for the modified Bessel function I₀.
function bessel_i0_f(data::T) where {T<:AbstractFloat}
    data < 0 && return bessel_i0_f(-data)
    if data < 3.75
        t = (data / 3.75)^2
        return 1.0 + t * (3.5156229 + t * (3.0899424 + t * (1.2067492 + t * (0.2659732 +
               t * (0.0360768 + t * 0.0045813)))))
    end
    t = 3.75 / data
    return exp(data) / sqrt(data) * (0.39894228 + t * (0.01328592 + t * (0.00225319 +
           t * (-0.00157565 + t * (0.00916281 + t * (-0.02057706 + t * (0.02635537 +
           t * (-0.01647633 + t * 0.00392377))))))))
end

# erf_series(data): the error function from the everywhere-positive series
# erf(data) = 2/√π · exp(-x²) · Σ 2ⁿ x²ⁿ⁺¹ / (1·3···(2n+1)), with no cancellation, accurate
# to a few ulps for the moderate arguments used here; erf(-data) = -erf(data).
function erf_series(data::T) where {T<:AbstractFloat}
    data < 0 && return -erf_series(-data)
    data == 0 && return 0.0
    data > 6.0 && return 1.0
    x2 = data * data
    term = data
    total = data
    n = 0
    while term ≥ 1e-17 * total
        n += 1
        term *= 2x2 / (2n + 1)
        total += term
    end
    return min(1.0, 2.0 / sqrt(π) * exp(-x2) * total)
end

# Praat's `NUMlog2`: `log(data) * log2(e)`, which can differ from `log2(data)` in the last bit
# (for example for data = 8); the SHS and SPINET frequency grids depend on that bit.
@inline praat_log2(data::T) where {T<:AbstractFloat} = log(data) * 1.4426950408889634

# Smallest power of two ≥ n (Praat's `Melder_iroundUpToPowerOfTwo`).
nextpow2(n::Integer) = n ≤ 1 ? 1 : 1 << (8 * sizeof(Int) - leading_zeros(n - 1))

# ---------------------------------------------------------------------------------------- #
#                                 cubic spline interpolation                               #
# ---------------------------------------------------------------------------------------- #
# Praat's `dwsys/NUM2.cpp`, after Numerical Recipes.

# spline_second_derivatives!(y2, data, y, u): Praat's
# `NUMcubicSplineInterpolation_getSecondDerivatives` with natural boundary conditions
# (`yp1 = ypn = 1e30`); `u` is scratch space of length `length(data) - 1`.
function spline_second_derivatives!(
    y2::AbstractVector{T},
    data::AbstractVector{T},
    y::AbstractVector{T},
    u::AbstractVector{T}
) where {T<:AbstractFloat}
    n = length(data)
    y2[1] = u[1] = 0.0
    # decomposition loop of the tridiagonal system
    @inbounds for i in 2:n-1
        sig = (data[i] - data[i-1]) / (data[i+1] - data[i-1])
        p = sig * y2[i-1] + 2.0
        y2[i] = (sig - 1.0) / p
        ui = (y[i+1] - y[i]) / (data[i+1] - data[i]) - (y[i] - y[i-1]) / (data[i] - data[i-1])
        u[i] = (6.0 * ui / (data[i+1] - data[i-1]) - sig * u[i-1]) / p
    end
    y2[n] = 0.0
    # back substitution
    @inbounds for k in n-1:-1:1
        y2[k] = y2[k] * y2[k+1] + u[k]
    end
    return y2
end

# spline_interpolate(data, y, y2, xin): Praat's `NUMcubicSplineInterpolation`, the spline
# through `(data, y)` with second derivatives `y2`, evaluated at `xin`. `data` is sorted
# ascending (the bisection depends on it) with distinct values.
function spline_interpolate(
    data::AbstractVector{T},
    y::AbstractVector{T},
    y2::AbstractVector{T},
    xin::T
) where {T<:AbstractFloat}
    klo = 1
    khi = length(data)
    # bisection for the interval that holds `xin`
    @inbounds while khi - klo > 1
        k = (khi + klo) >> 1
        if data[k] > xin
            khi = k
        else
            klo = k
        end
    end
    @inbounds begin
        h = data[khi] - data[klo]
        a = (data[khi] - xin) / h
        b = (xin - data[klo]) / h
        return a * y[klo] + b * y[khi] +
               ((a^3 - a) * y2[klo] + (b^3 - b) * y2[khi]) * (h * h) / 6.0
    end
end
