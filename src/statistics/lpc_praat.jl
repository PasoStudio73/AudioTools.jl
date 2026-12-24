# ---------------------------------------------------------------------------------------- #
#                                        praat lpc                                         #
# ---------------------------------------------------------------------------------------- #
# Praat's linear prediction, `Sound: To LPC (autocorrelation | covariance | burg |
# marple)...` (LPC/Sound_and_LPC.cpp, SoundToLPCWorkspace.cpp) and `LPC & Sound: Filter
# (inverse)`, ported from JuliaPraat (lpc.jl). Burg's method is the one of the formant
# analysis (`_pr_burg!`, formants_praat.jl); the autocorrelation method and the inverse
# filter serve the GNE (gne_praat.jl); the front end `Lpc` (src/stft/lpc.jl) runs the
# same frame methods on the frames of an Stft.
#
# Computed in Float64: the recursions of order 16 on pre-emphasised speech amplify
# rounding by the condition number of the autocorrelation matrix.
#
# Every frame method writes the coefficients a₁ … aₙ of the inverse filter
# A(z) = 1 + Σₖ aₖ z⁻ᵏ into out[1:n] and returns (n, gain): n < order when the recursion
# stopped early, 0 for a silent frame; gain is the prediction-error power.

const _PR_LPC_METHODS = (:autocorrelation, :covariance, :burg, :marple)

_pr_check_lpc_method(method::Symbol) = method in _PR_LPC_METHODS || throw(ArgumentError(
    "method must be one of $(join(repr.(_PR_LPC_METHODS), ", ")), got :$method"))

# Autocorrelation method (Markel & Gray 1976, p. 219): Levinson-Durbin recursion, stopped
# when the error power is no longer positive. `r`, `a`, `rc` (length m + 1) are buffers
# that, as in Praat, are not cleared between frames.
function _pr_lpc_autocorrelation!(out::AbstractVector{Float64}, x::Vector{Float64}, m::Int,
    r::Vector{Float64}, a::Vector{Float64}, rc::Vector{Float64})
    n = length(x)
    @inbounds for i in 1:m+1
        s = 0.0
        for k in 1:n-i+1
            s += x[k] * x[k+i-1]
        end
        r[i] = s
    end
    r[1] == 0.0 && return 0, 0.0
    a[1] = 1.0
    a[2] = rc[1] = -r[2] / r[1]
    gain = r[1] + r[2] * rc[1]
    iend = 1
    @inbounds for i in 2:m
        s = 0.0
        for j in 1:i
            s += r[i-j+2] * a[j]
        end
        rc[i] = -s / gain
        for j in 2:(i ÷ 2 + 1)
            at = a[j] + rc[i] * a[i-j+2]
            a[i-j+2] += rc[i] * a[j]
            a[j] = at
        end
        a[i+1] = rc[i]
        gain += rc[i] * s
        gain ≤ 0.0 && break
        iend += 1
    end
    @inbounds for k in 1:iend
        out[k] = a[k+1]
    end
    return iend, gain
end

# Covariance method (Markel & Gray 1976, p. 221); Markel & Gray's names: `b` the packed
# lower triangle of the orthogonal polynomials (m(m+1)/2), `grc`, `beta` (m), `a` the
# polynomial and `cc` the covariances (m + 1).
function _pr_lpc_covariance!(out::AbstractVector{Float64}, x::Vector{Float64}, m::Int,
    b::Vector{Float64}, grc::Vector{Float64}, beta::Vector{Float64}, a::Vector{Float64},
    cc::Vector{Float64})
    n = length(x)
    fill!(b, 0.0)
    fill!(cc, 0.0)
    gain = 0.0
    c1 = 0.0
    c2 = 0.0
    @inbounds for k in m+1:n
        gain += x[k] * x[k]
        c1 += x[k] * x[k-1]
        c2 += x[k-1] * x[k-1]
    end
    cc[1] = c1
    cc[2] = c2
    gain == 0.0 && return 0, 0.0
    b[1] = 1.0
    beta[1] = cc[2]
    a[1] = 1.0
    a[2] = grc[1] = -cc[1] / cc[2]
    gain += grc[1] * cc[1]
    iend = 1
    @inbounds for i in 2:m
        # the covariances of order i
        for j in 1:i
            cc[i-j+2] = cc[i-j+1] + x[m-i+1] * x[m-i+j] - x[n-i+1] * x[n-i+j]
        end
        s = 0.0
        for j in m+1:n
            s += x[j-i] * x[j]
        end
        cc[1] = s
        # orthogonalize the new polynomial against the previous ones
        b[i*(i+1)÷2] = 1.0
        stop = false
        for j in 1:i-1
            if beta[j] < 0.0
                stop = true
                break
            elseif beta[j] == 0.0
                continue
            end
            s = 0.0
            for k in 1:j
                s += cc[k+1] * b[j*(j-1)÷2+k]
            end
            gam = s / beta[j]
            for k in 1:j
                b[i*(i-1)÷2+k] -= gam * b[j*(j-1)÷2+k]
            end
        end
        stop && break
        s = 0.0
        for j in 1:i
            s += cc[j+1] * b[i*(i-1)÷2+j]
        end
        beta[i] = s
        beta[i] ≤ 0.0 && break
        # the reflection coefficient and the polynomial of order i
        s = 0.0
        for j in 1:i
            s += cc[j] * a[j]
        end
        grc[i] = -s / beta[i]
        for j in 2:i
            a[j] += grc[i] * b[i*(i-1)÷2+j-1]
        end
        a[i+1] = grc[i]
        gain -= grc[i] * grc[i] * beta[i]
        gain ≤ 0.0 && break
        iend += 1
    end
    @inbounds for k in 1:iend
        out[k] = a[k+1]
    end
    return iend, gain
end

# Burg's method: Praat's VECburg of the formant analysis, with the sign flipped to the
# A(z) convention.
function _pr_lpc_burg!(out::AbstractVector{Float64}, x::Vector{Float64}, m::Int,
    b1::Vector{Float64}, b2::Vector{Float64}, aa::Vector{Float64})
    a = view(out, 1:m)
    gain = _pr_burg!(a, x, b1, b2, aa)
    gain > 0.0 || return 0, gain
    a .= .-a
    return m, gain
end

# Marple's least-squares algorithm (Praat's SoundToLPCMarpleWorkspace), stopped by `tol1`
# (error power relative to the frame's) and `tol2` (relative improvement); Marple's names:
# `c`, `d` the forward and backward filters and `r` the autocorrelations (m + 1).
function _pr_lpc_marple!(a::AbstractVector{Float64}, x::Vector{Float64}, mmax::Int,
    c::Vector{Float64}, d::Vector{Float64}, r::Vector{Float64}, tol1::Float64,
    tol2::Float64)
    n = length(x)
    e0 = 0.0
    @inbounds for v in x
        e0 += v * v
    end
    e0 *= 2.0
    e0 == 0.0 && return 0, 0.0
    # order 1
    m = 1
    q1 = 1.0 / e0
    q2 = q1 * x[1]
    q = q1 * x[1] * x[1]
    w = q1 * x[n] * x[n]
    v = q
    u = w
    den = 1.0 - q - w
    q4 = 1.0 / den
    q5 = 1.0 - q
    q6 = 1.0 - w
    h = q2 * x[n]
    s = h
    gain = e0 * den
    q1 = 1.0 / gain
    c[1] = q1 * x[1]
    d[1] = q1 * x[n]
    s1 = 0.0
    @inbounds for k in 1:n-1
        s1 += x[k+1] * x[k]
    end
    r[1] = 2.0 * s1
    a[1] = -q1 * r[1]
    gain *= 1.0 - a[1] * a[1]
    # raise the order up to the maximum or a stopping criterion
    @inbounds while m < mmax
        e_old = gain
        f = x[m+1]
        b = x[n-m]
        for k in 1:m
            f += x[m+1-k] * a[k]
            b += x[n-m+k] * a[k]
        end
        q1 = 1.0 / gain
        q2 = q1 * f
        q3 = q1 * b
        for k in m:-1:1
            c[k+1] = c[k] + q2 * a[k]
            d[k+1] = d[k] * q3 * a[k]   # sic: Praat multiplies here (Marple adds)
        end
        c[1] = q2
        d[1] = q3
        q7 = s * s
        y1 = f * f
        y2 = v * v
        y3 = b * b
        y4 = u * u
        y5 = 2.0 * h * s
        q += y1 * q1 + q4 * (y2 * q6 + q7 * q5 + v * y5)
        w += y3 * q1 + q4 * (y4 * q5 + q7 * q6 + u * y5)
        h = s = u = v = 0.0
        for k in 0:m
            h += x[n-m+k] * c[k+1]
            s += x[n-k] * c[k+1]
            u += x[n-k] * d[k+1]
            v += x[k+1] * c[k+1]
        end
        q5 = 1.0 - q
        q6 = 1.0 - w
        den = q5 * q6 - h * h
        den ≤ 0.0 && break
        q4 = 1.0 / den
        q1 *= q4
        alf = 1.0 / (1.0 + q1 * (y1 * q6 + y3 * q5 + 2.0 * h * f * b))
        gain *= alf
        y5 = h * s
        c1 = q4 * (f * q6 + b * h)
        c2 = q4 * (b * q5 + h * f)
        c3 = q4 * (v * q6 + y5)
        c4 = q4 * (s * q5 + v * h)
        c5 = q4 * (s * q6 + h * u)
        c6 = q4 * (u * q5 + y5)
        for k in 1:m
            a[k] = alf * (a[k] + c1 * c[k+1] + c2 * d[k+1])
        end
        for k in 1:(m ÷ 2 + 1)
            s1 = c[k]
            s2 = d[k]
            s3 = c[m+2-k]
            s4 = d[m+2-k]
            c[k] += c3 * s3 + c4 * s4
            d[k] += c5 * s3 + c6 * s4
            m + 2 - k == k && continue
            c[m+2-k] += c3 * s1 + c4 * s2
            d[m+2-k] += c5 * s1 + c6 * s2
        end
        m += 1
        c1 = x[n+1-m]
        c2 = x[m]
        delta = 0.0
        for k in m-1:-1:1
            r[k+1] = r[k] - x[n+1-k] * c1 - x[k] * c2
            delta += r[k+1] * a[k]
        end
        s1 = 0.0
        for k in 1:n-m
            s1 += x[k+m] * x[k]
        end
        r[1] = 2.0 * s1
        delta += r[1]
        q2 = -delta / gain
        a[m] = q2
        for k in 1:(m ÷ 2)
            s1 = a[k]
            a[k] += q2 * a[m-k]
            k == m - k && continue
            a[m-k] += q2 * s1
        end
        y1 = q2 * q2
        gain *= 1.0 - y1
        y1 ≥ 1.0 && break
        gain < e0 * tol1 && break
        e_old - gain < e_old * tol2 && break
    end
    return m, 0.5 * gain
end

# The frame methods behind one interface: `_pr_lpc_workspace(method, nframe, m)` holds the
# buffers, kept across frames as in Praat; `_pr_lpc_frame!(out, x, m, ws, tol1, tol2)`
# runs the method on the windowed frame `x`.
struct _PrLpcWorkspace{M}
    b1::Vector{Float64}
    b2::Vector{Float64}
    b3::Vector{Float64}
    b4::Vector{Float64}
    b5::Vector{Float64}
end

function _pr_lpc_workspace(method::Symbol, nframe::Int, m::Int)
    _pr_check_lpc_method(method)
    method === :autocorrelation &&
        return _PrLpcWorkspace{:autocorrelation}(zeros(m + 1), zeros(m + 1), zeros(m + 1),
            Float64[], Float64[])
    method === :covariance &&
        return _PrLpcWorkspace{:covariance}(zeros(m * (m + 1) ÷ 2), zeros(m), zeros(m),
            zeros(m + 1), zeros(m + 1))
    method === :burg &&
        return _PrLpcWorkspace{:burg}(zeros(nframe), zeros(nframe), zeros(m + 1),
            Float64[], Float64[])
    return _PrLpcWorkspace{:marple}(zeros(m + 1), zeros(m + 1), zeros(m + 1), Float64[],
        Float64[])
end

_pr_lpc_frame!(out, x, m, w::_PrLpcWorkspace{:autocorrelation}, ::Float64, ::Float64) =
    _pr_lpc_autocorrelation!(out, x, m, w.b1, w.b2, w.b3)
_pr_lpc_frame!(out, x, m, w::_PrLpcWorkspace{:covariance}, ::Float64, ::Float64) =
    _pr_lpc_covariance!(out, x, m, w.b1, w.b2, w.b3, w.b4, w.b5)
_pr_lpc_frame!(out, x, m, w::_PrLpcWorkspace{:burg}, ::Float64, ::Float64) =
    _pr_lpc_burg!(out, x, m, w.b1, w.b2, w.b3)
_pr_lpc_frame!(out, x, m, w::_PrLpcWorkspace{:marple}, tol1::Float64, tol2::Float64) =
    _pr_lpc_marple!(out, x, m, w.b1, w.b2, w.b3, tol1, tol2)

# Praat's Sound_to_LPC frame loop on the (already pre-emphasised) samples `s` on axis
# `a`: frames of twice `window_length` (an odd number of samples, centred on the sample
# nearest to the frame time) every `time_step`, centred in the sound, under Praat's
# GAUSSIAN_2 window. Returns (faxis, coefficients, gain).
function _pr_lpc_track(s::Vector{Float64}, a::_PrAxis, method::Symbol, m::Int,
    window_length::Float64, time_step::Float64, tol1::Float64, tol2::Float64)
    duration = a.dx * a.nx
    nframes = floor(Int, (duration - 2.0 * window_length) / time_step) + 1
    t1 = a.x1 - 0.5 * a.dx + 0.5 * duration - 0.5 * (nframes * time_step) + 0.5 * time_step
    faxis = _PrAxis(nframes, time_step, t1, a.xmin, a.xmax)
    nframe = 2 * floor(Int, window_length / a.dx) + 1
    imid = 0.5 * (nframe + 1)
    edge = exp(-12.0)
    window = [(exp(-48.0 * ((i - imid) / nframe)^2) - edge) / (1.0 - edge)
              for i in 1:nframe]
    frame = Vector{Float64}(undef, nframe)
    ws = _pr_lpc_workspace(method, nframe, m)
    out = zeros(m)
    coefficients = Vector{Vector{Float64}}(undef, nframes)
    gain = Vector{Float64}(undef, nframes)
    for iframe in 1:nframes
        start = _pr_nearest_index(a, _pr_index_to_x(faxis, iframe)) - nframe ÷ 2
        @inbounds for i in 1:nframe
            j = start + i - 1
            frame[i] = (1 ≤ j ≤ a.nx ? s[j] : 0.0) * window[i]
        end
        n, gain[iframe] = _pr_lpc_frame!(out, frame, m, ws, tol1, tol2)
        coefficients[iframe] = out[1:n]
    end
    return (; faxis, coefficients, gain)
end

# Praat's LPC & Sound: Filter (inverse): the residual e[i] = s[i] + Σₖ aₖ s[i-k] of `s`
# (on axis `a`) with the coefficients of the frame (on `faxis`) nearest to each sample;
# samples outside the analysed frames become 0.
function _pr_lpc_inverse_filter(faxis::_PrAxis, coefficients::Vector{Vector{Float64}},
    s::AbstractVector{Float64}, a::_PrAxis)
    flat = Vector{Float64}(s)
    @inbounds for i in eachindex(flat)
        iframe = _pr_nearest_index(faxis, _pr_index_to_x(a, i))
        if iframe < 1 || iframe > faxis.nx
            flat[i] = 0.0
            continue
        end
        c = coefficients[iframe]
        acc = flat[i]
        for k in 1:min(length(c), i - 1)
            acc += c[k] * s[i-k]
        end
        flat[i] = acc
    end
    return flat
end

"""
    lpc_praat(data, sr::Int; method=:autocorrelation, order=16, window_length=0.025,
              time_step=0.005, pre_emphasis_from=50.0, tol1=1e-6, tol2=1e-6)
        -> (time, coefficients, gain, sr, dt)

Praat's linear-prediction analysis of `data` at `sr` Hz (`Sound: To LPC (...)...`).
The sound is pre-emphasised from `pre_emphasis_from` Hz (`Inf` switches it off), cut
every `time_step` s into frames of twice `window_length` s (centred in the sound) under
Praat's Gaussian window, and each frame is fitted with an all-pole model of `order` by
`method`: `:autocorrelation` (Levinson-Durbin), `:covariance`, `:burg` or `:marple`
(stopped early by `tol1` and `tol2`).

Returns a named tuple: `time`, the frame centres in s (sample `i` at `(i - 0.5) / sr`);
`coefficients`, per frame the coefficients `a₁ … aₙ` of the inverse filter
`A(z) = 1 + Σₖ aₖ z⁻ᵏ` (fewer than `order` when the recursion stopped early, none for a
silent frame); `gain`, per frame the prediction-error power; `sr` and `dt`, for
[`lpc_residual_praat`](@ref). Throws an `ArgumentError` when the sound is shorter than
two window lengths or the window holds no more samples than `order`.

# References
- J. D. Markel and A. H. Gray (1976), *Linear Prediction of Speech*, Springer.
- P. Boersma and D. Weenink, *Praat: doing phonetics by computer*, `Sound: To LPC...`.
"""
function lpc_praat(data::AbstractVector{<:Real}, sr::Int;
    method::Symbol=:autocorrelation, order::Int=16, window_length::Real=0.025,
    time_step::Real=0.005, pre_emphasis_from::Real=50.0, tol1::Real=1e-6,
    tol2::Real=1e-6)
    _pr_check_lpc_method(method)
    sr > 0 || throw(ArgumentError("sampling rate sr must be positive, got $sr"))
    isempty(data) && throw(ArgumentError("data must not be empty"))
    all(isfinite, data) || throw(ArgumentError("data must be finite"))
    order ≥ 1 || throw(ArgumentError("order must be at least 1, got $order"))
    window_length > 0 || throw(ArgumentError("window_length must be positive, " *
        "got $window_length"))
    time_step > 0 || throw(ArgumentError("time_step must be positive, got $time_step"))
    isnan(pre_emphasis_from) && throw(ArgumentError("pre_emphasis_from must not be NaN"))
    isfinite(tol1) && isfinite(tol2) || throw(ArgumentError("tol1 and tol2 must be finite"))
    length(data) * (1 / sr) ≥ 2 * window_length || throw(ArgumentError("the sound " *
        "($(length(data) / sr) s) is shorter than two window lengths " *
        "($(2 * window_length) s)"))
    nsamples = floor(Int, 2 * window_length / (1 / sr))
    nsamples > order || throw(ArgumentError("the analysis window holds $nsamples " *
        "samples, too few for prediction order $order"))
    axis = _pr_sound_axis(length(data), sr)
    s = Vector{Float64}(data)
    _pr_pre_emphasize!(s, axis.dx, max(0.0, Float64(pre_emphasis_from)))
    l = _pr_lpc_track(s, axis, method, order, Float64(window_length), Float64(time_step),
        Float64(tol1), Float64(tol2))
    time = [_pr_index_to_x(l.faxis, i) for i in 1:l.faxis.nx]
    return (; time, coefficients=l.coefficients, gain=l.gain, sr, dt=Float64(time_step))
end

lpc_praat(audio::AudioFile; kwargs...) =
    lpc_praat(get_data(audio), get_sr(audio); kwargs...)

"""
    lpc_residual_praat(l, data) -> Vector{Float64}

Inverse filtering of `data` (at the analysis' sampling rate, starting at time 0) with the
LPC `l` from [`lpc_praat`](@ref) (Praat's `LPC & Sound: Filter (inverse)`): every sample
is filtered by `A(z)` of the nearest frame, `e[i] = x[i] + Σₖ aₖ x[i-k]`; the samples
outside the analysed frames become 0. With `data` the analysed sound, it is the
prediction residual (pass the pre-emphasised sound for the residual of the analysis).
"""
function lpc_residual_praat(l::NamedTuple, data::AbstractVector{<:Real})
    isempty(data) && throw(ArgumentError("data must not be empty"))
    all(isfinite, data) || throw(ArgumentError("data must be finite"))
    a = _pr_sound_axis(length(data), l.sr)
    t1 = isempty(l.time) ? 0.0 : l.time[1]
    faxis = _PrAxis(length(l.time), l.dt, t1, a.xmin, a.xmax)
    return _pr_lpc_inverse_filter(faxis, l.coefficients, Vector{Float64}(data), a)
end
