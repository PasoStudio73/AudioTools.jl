# ---------------------------------------------------------------------------------------- #
#                                     praat formants                                       #
# ---------------------------------------------------------------------------------------- #
# Praat's formant analysis, `Sound: To Formant (burg)...` (Sound_to_Formant.cpp), ported
# from JuliaPraat (formant.jl, utils/polynomial.jl, utils/signal.jl, utils/numerics.jl):
# the sound is resampled to twice the formant ceiling, pre-emphasized, cut into
# Gaussian-windowed frames, and the roots of each frame's Burg LPC polynomial give the
# formant frequencies and bandwidths.
#
# Computed in Float64 whatever the signal type: the roots of a 10th-order LPC polynomial
# are ill-conditioned, and Float32 coefficients move them by far more than 1e-5.

# ---------------------------------------------------------------------------------------- #
#                                  resampling (Praat's)                                    #
# ---------------------------------------------------------------------------------------- #
# Translations of Praat's Sound_upsample and Sound_resample. Praat's real FFT packs the
# spectrum as [Re0, Re1, Im1, Re2, Im2, …]: packed index 2b + 1 holds the real part of
# bin b and 2b + 2 its imaginary part, and the tapers are defined on those indices.

# zero samples padded on both sides before filtering in the frequency domain
const _PR_ANTI_TURN_AROUND = 1000

_pr_rfft(x::Vector{Float64}) = plan_rfft(x) * x
_pr_irfft(X::Vector{ComplexF64}, n::Int) = plan_irfft(X, n) * X

# Upsample by two with an FFT low-pass taper over the top 5 % of the packed spectrum.
function _pr_upsample(x::Vector{Float64}, a::_PrAxis)
    anti = _PR_ANTI_TURN_AROUND
    nfft = nextpow(2, a.nx + 2anti)
    new_dx = a.dx / 2
    new_axis = _PrAxis(2a.nx, new_dx, a.x1 - 0.5 * (a.dx - new_dx), a.xmin, a.xmax)
    data = zeros(nfft)
    data[anti+1:anti+a.nx] .= x
    spectrum = _pr_rfft(data)
    imin = floor(Int, nfft * 0.95)
    for b in 1:(nfft ÷ 2 - 1)
        ire = 2b + 1
        iim = 2b + 2
        fre = ire > imin ? (nfft - ire) / (nfft - imin) : 1.0
        fim = iim > imin ? (nfft - iim) / (nfft - imin) : 1.0
        spectrum[b+1] = complex(real(spectrum[b+1]) * fre, imag(spectrum[b+1]) * fim)
    end
    # spectrum of a 2nfft-point signal; the Nyquist bin of the short transform is dropped
    long_spectrum = zeros(ComplexF64, nfft + 1)
    long_spectrum[1:nfft÷2] .= @view spectrum[1:nfft÷2]
    long_signal = _pr_irfft(long_spectrum, 2nfft)
    long_signal .*= 2nfft / nfft
    return long_signal[2anti+1:2anti+new_axis.nx], new_axis
end

# Low-pass filter for downsampling by `upfactor < 1`: zero the packed spectrum from index
# floor(upfactor nfft) up, and the Nyquist bin.
function _pr_antialias(x::Vector{Float64}, a::_PrAxis, upfactor::Float64)
    anti = _PR_ANTI_TURN_AROUND
    nfft = nextpow(2, a.nx + 2anti)
    data = zeros(nfft)
    data[anti+1:anti+a.nx] .= x
    spectrum = _pr_rfft(data)
    k0 = floor(Int, upfactor * nfft)
    for b in 1:(nfft ÷ 2 - 1)
        re = 2b + 1 ≥ k0 ? 0.0 : real(spectrum[b+1])
        im = 2b + 2 ≥ k0 ? 0.0 : imag(spectrum[b+1])
        spectrum[b+1] = complex(re, im)
    end
    spectrum[nfft÷2+1] = 0.0
    return _pr_irfft(spectrum, nfft)[anti+1:anti+a.nx]
end

# One half of the windowed-sinc sum of `_pr_interpolate_sinc`, added to `result`.
@inline function _pr_sinc_half(result::Float64, y::Vector{Float64}, indices, a::Float64,
    aa::Float64, daa::Float64)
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

# Praat's NUM_interpolate_sinc: windowed-sinc interpolation of `y` at the real index `x`,
# constant outside [1, length(y)]; near the edges the depth drops to what is available.
function _pr_interpolate_sinc(y::Vector{Float64}, x::Float64, maxdepth::Int)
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
    a = π * (x - midleft)
    result = _pr_sinc_half(0.0, y, midleft:-1:left, a, a / (x - left + 1.0),
        π / (x - left + 1.0))
    a = π * (midright - x)
    return _pr_sinc_half(result, y, midright:right, a, a / (right - x + 1.0),
        π / (right - x + 1.0))
end

# Praat's Sound_resample: anti-alias filtering (when downsampling), then windowed-sinc
# interpolation of depth `precision`.
function _pr_resample(x::Vector{Float64}, a::_PrAxis, fs_new::Float64, precision::Int)
    upfactor = fs_new * a.dx
    abs(upfactor - 2.0) < 1e-6 && return _pr_upsample(x, a)
    abs(upfactor - 1.0) < 1e-6 && return copy(x), a
    n_new = floor(Int, (a.xmax - a.xmin) * fs_new + 0.5)
    n_new < 1 && throw(ArgumentError("the resampled sound would have no samples"))
    source = upfactor < 1.0 ? _pr_antialias(x, a, upfactor) : x
    new_dx = 1 / fs_new
    new_axis = _PrAxis(n_new, new_dx, 0.5 * (a.xmin + a.xmax - (n_new - 1) * new_dx),
        a.xmin, a.xmax)
    y = Vector{Float64}(undef, n_new)
    @inbounds for i in 1:n_new
        y[i] = _pr_interpolate_sinc(source, _pr_x_to_index(a, _pr_index_to_x(new_axis, i)),
            precision)
    end
    return y, new_axis
end

# Praat's Sound_preEmphasize_inplace, run backwards so every step reads an unmodified sample.
function _pr_pre_emphasize!(x::Vector{Float64}, dx::Float64, frequency::Float64)
    a = exp(-2π * frequency * dx)
    a == 0 && return x
    @inbounds for i in length(x):-1:2
        x[i] -= a * x[i-1]
    end
    return x
end

# Praat's Gaussian analysis window of `n` samples, edge value subtracted, peak 1.
function _pr_gaussian_window(n::Int)
    imid = 0.5 * (n + 1)
    edge = exp(-12.0)
    return [(exp(-48.0 * (i - imid)^2 / (n + 1)^2) - edge) / (1.0 - edge) for i in 1:n]
end

# ---------------------------------------------------------------------------------------- #
#                                 Burg LPC and its roots                                   #
# ---------------------------------------------------------------------------------------- #
# Praat's VECburg: Burg's method for the length(a) linear-prediction coefficients of `x`
# (Praat's sign convention, x[n] ≈ Σ a[k] x[n-k]). `b1`, `b2`, `aa` are scratch space.
# Returns the prediction-error power `n · xms` (Praat's gain); 0 when the frame is
# silent or the recursion breaks down, and then `a` is not a valid filter.
function _pr_burg!(a::AbstractVector{Float64}, x::AbstractVector{Float64},
    b1::Vector{Float64}, b2::Vector{Float64}, aa::Vector{Float64})
    n = length(x)
    m = length(a)
    fill!(a, 0.0)
    if n ≤ 2
        a[1] = -1.0
        g = n == 2 ? 0.5 * (x[1]^2 + x[2]^2) : x[1]^2
        return g ≤ 0.0 ? 0.0 : g * n
    end
    fill!(view(b1, 1:n), 0.0)
    fill!(view(b2, 1:n), 0.0)
    fill!(view(aa, 1:m), 0.0)
    power = 0.0
    @inbounds for j in 1:n
        power += x[j] * x[j]
    end
    power ≤ 0 && return 0.0
    b1[1] = x[1]
    b2[n-1] = x[n]
    @inbounds for j in 2:n-1
        b1[j] = x[j]
        b2[j-1] = x[j]
    end
    xms = power / n
    @inbounds for i in 1:m
        num = 0.0
        denum = 0.0
        for j in 1:n-i
            num += b1[j] * b2[j]
            denum += b1[j] * b1[j] + b2[j] * b2[j]
        end
        denum ≤ 0 && return 0.0
        a[i] = 2.0 * num / denum
        xms *= 1.0 - a[i] * a[i]
        for j in 1:i-1
            a[j] = aa[j] - a[i] * aa[i-j]
        end
        if i < m
            for j in 1:i
                aa[j] = a[j]
            end
            for j in 1:n-i-1
                b1[j] -= aa[i] * b2[j]
                b2[j] = b2[j+1] - aa[i] * b1[j+1]
            end
        end
    end
    return xms ≤ 0.0 ? 0.0 : xms * n
end

# Horner evaluation of p(z) = c[1] + c[2] z + … + c[n] z^(n-1) and of its derivative.
@inline function _pr_poly_eval_deriv(c::Vector{Float64}, z)
    p = c[end] * one(z)
    dp = zero(z)
    @inbounds for i in length(c)-1:-1:1
        dp = dp * z + p
        p = p * z + c[i]
    end
    return p, dp
end

# Newton–Raphson polishing of a root, stopped as soon as |p(z)| stops decreasing
# (Praat's Polynomial_polish_*root).
function _pr_polish_root(c::Vector{Float64}, z::Number, maxit::Int)
    zbest = z
    ymin = 1e308
    for _ in 1:maxit
        y, dy = _pr_poly_eval_deriv(c, z)
        fabsy = abs(y)
        (fabsy > ymin || abs(fabsy - ymin) < eps(Float64)) && return zbest
        ymin = fabsy
        zbest = z
        iszero(dy) && return z
        z -= y / dy
    end
    return z
end

# Praat's Polynomial_to_Roots: roots of c[1] + c[2] z + … + c[n+1] z^n as the eigenvalues
# of the companion (upper Hessenberg) matrix `C`, polished by Newton–Raphson.
function _pr_polynomial_roots!(roots::Vector{ComplexF64}, C::Matrix{Float64},
    Z::Matrix{Float64}, c::Vector{Float64})
    n = length(c) - 1
    fill!(C, 0.0)
    for irow in 1:n
        C[irow, n] = -(c[irow] / c[n+1])
        irow ≥ 2 && (C[irow, irow-1] = 1.0)
    end
    roots .= LAPACK.hseqr!('E', 'N', 1, n, C, Z)[3]
    # conjugate pairs come adjacently (positive imaginary part first): polish the first
    # and set the second to its conjugate
    i = 1
    while i ≤ n
        z = roots[i]
        if imag(z) != 0
            roots[i] = _pr_polish_root(c, z, 80)
            if i < n && imag(z) == -imag(roots[i+1]) && real(z) == real(roots[i+1])
                roots[i+1] = conj(roots[i])
                i += 1
            end
        else
            roots[i] = complex(_pr_polish_root(c, real(z), 80), 0.0)
        end
        i += 1
    end
    return roots
end

# ---------------------------------------------------------------------------------------- #
#                                   formant analysis                                       #
# ---------------------------------------------------------------------------------------- #
# Praat's Sound_to_Formant_burg on the samples `x` at `sr` Hz: (time, frequency,
# bandwidth), the frame centre times (s) and the `max_formants × nframes` matrices.
function _pr_formant_burg(x::Vector{Float64}, sr::Float64, time_step::Float64,
    max_number_of_formants::Float64, maximum_formant::Float64, window_length::Float64,
    pre_emphasis_from::Float64, safety_margin::Float64)
    axis = _pr_sound_axis(length(x), sr)
    # resampled to twice the formant ceiling, unless it is zero or already the Nyquist
    keep = maximum_formant ≤ 0 || abs(maximum_formant / (0.5 * sr) - 1) < 1e-12
    x, axis = keep ? (copy(x), axis) : _pr_resample(x, axis, 2 * maximum_formant, 50)

    dx = axis.dx
    npoles = floor(Int, 2.0 * max_number_of_formants + 0.5)
    dt = time_step > 0 ? time_step : window_length / 4.0
    physical_duration = axis.nx * dx
    nframes = 1 + floor(Int, (physical_duration - 2.0 * window_length) / dt)
    nsamp_window = floor(Int, 2.0 * window_length / dx)
    nsamp_window ≥ npoles + 1 || throw(ArgumentError("the analysis window holds " *
        "$nsamp_window samples, fewer than the LPC order $npoles plus one"))
    halfnsamp_window = nsamp_window ÷ 2
    t1 = axis.x1 + 0.5 * (physical_duration - dx - (nframes - 1) * dt)
    # a sound shorter than the window gives one frame over the whole sound
    if nframes < 1
        nframes = 1
        t1 = axis.x1 + 0.5 * physical_duration
        nsamp_window = axis.nx
    end
    max_formants = (npoles + 1) ÷ 2
    faxis = _PrAxis(nframes, dt, t1, axis.xmin, axis.xmax)

    _pr_pre_emphasize!(x, dx, pre_emphasis_from)
    window = _pr_gaussian_window(nsamp_window)
    nyquist = 0.5 / dx
    frequency = fill(NaN, max_formants, nframes)
    bandwidth = fill(NaN, max_formants, nframes)

    # scratch memory shared by every frame
    frame = zeros(nsamp_window)
    coefficients = zeros(npoles)
    poly = zeros(npoles + 1)
    b1, b2, aa = zeros(nsamp_window), zeros(nsamp_window), zeros(npoles)
    roots = zeros(ComplexF64, npoles)
    C = zeros(npoles, npoles)
    Z = zeros(npoles, npoles)
    fbuf, bbuf, order = zeros(npoles), zeros(npoles), zeros(Int, npoles)

    for iframe in 1:nframes
        t = _pr_index_to_x(faxis, iframe)
        left_sample = _pr_low_index(axis, t)
        start_sample = max(1, left_sample + 1 - halfnsamp_window)
        end_sample = min(axis.nx, left_sample + halfnsamp_window)
        maximum_intensity = 0.0
        @inbounds for i in start_sample:end_sample
            maximum_intensity = max(maximum_intensity, x[i] * x[i])
        end
        maximum_intensity == 0.0 && continue
        # the windowed frame and its LPC coefficients
        len = end_sample - start_sample + 1
        fr = view(frame, 1:len)
        @inbounds for i in 1:len
            fr[i] = x[start_sample+i-1] * window[i]
        end
        _pr_burg!(coefficients, fr, b1, b2, aa)
        # LPC coefficients -> polynomial z^m - a1 z^(m-1) - … - am (ascending powers)
        @inbounds for i in 1:npoles
            poly[i] = -coefficients[npoles-i+1]
        end
        poly[npoles+1] = 1.0
        # every root in the upper half plane, reflected into the unit circle, is a formant
        nf = 0
        for z in _pr_polynomial_roots!(roots, C, Z, poly)
            abs(z) > 1.0 && (z = 1.0 / conj(z))
            imag(z) ≥ 0 || continue
            f = abs(atan(imag(z), real(z))) * nyquist / π
            if f ≥ safety_margin && f ≤ nyquist - safety_margin
                nf += 1
                fbuf[nf] = f
                # Praat's -log(norm(z)), norm being the squared modulus
                bbuf[nf] = -log(abs2(z)) * nyquist / π
            end
        end
        # ascending by frequency (Praat's Formant_sort)
        o = view(order, 1:nf)
        sortperm!(o, view(fbuf, 1:nf))
        for k in 1:min(nf, max_formants)
            frequency[k, iframe] = fbuf[o[k]]
            bandwidth[k, iframe] = bbuf[o[k]]
        end
    end
    time = [t1 + (i - 1) * dt for i in 1:nframes]
    return time, frequency, bandwidth
end

# Praat's Formant: Get value at time (Hertz, linear): formant row `k` of `frequency` on
# frames at `t1 + (i - 1) dt`, linearly interpolated between the two nearest frames,
# NaN outside [xmin, xmax] or where the formant is absent.
function _pr_formant_at(frequency::Matrix{Float64}, k::Int, t1::Float64, dt::Float64,
    xmin::Float64, xmax::Float64, t::Float64)
    (t < xmin || t > xmax) && return NaN
    n = size(frequency, 2)
    index_real = (t - t1) / dt + 1.0
    left = floor(Int, index_real)
    phase = index_real - left
    vl = 1 ≤ left ≤ n ? frequency[k, left] : NaN
    vr = 1 ≤ left + 1 ≤ n ? frequency[k, left+1] : NaN
    isnan(vl) && return phase ≥ 0.5 ? vr : NaN
    isnan(vr) && return phase < 0.5 ? vl : NaN
    return vl + phase * (vr - vl)
end

"""
    formants_praat(data, sr::Int; maximum_formant=5500.0, max_number_of_formants=5.0,
                   window_length=0.025, time_step=0.0, pre_emphasis_from=50.0,
                   safety_margin=50.0) -> (time, frequency, bandwidth)
    formants_praat(data, pitch::Pitch; nformants=3, voiced_only=true, kwargs...)
        -> Matrix{T}

Praat's formant analysis (`Sound: To Formant (burg)...`) of `data` at `sr` Hz. The
sound is resampled to `2 maximum_formant` Hz, pre-emphasized from `pre_emphasis_from` Hz
(+6 dB/octave), and cut into frames every `time_step` s (`0`: `window_length / 4`)
under a Gaussian window physically `2 window_length` s long; each frame is fitted by
Burg's method with `round(2 max_number_of_formants)` coefficients, and every root of the
LPC polynomial above the real axis (reflected into the unit circle) farther than
`safety_margin` Hz from 0 and from the Nyquist frequency is a formant, ascending by
frequency. Praat recommends `maximum_formant = 5000` for adult males, `5500` for adult
females.

The first form returns Praat's own frame grid: `time` (frame centres, s, with sample
`i` at `(i - 0.5) / sr`) and the `max_formants × nframes` matrices `frequency` and
`bandwidth` (Hz), `NaN` where a frame has fewer formants.

The `Pitch` form returns the first `nformants` formant frequencies (Hz) on the frames of
`pitch` (any algorithm), an `nformants × nframes` matrix of the type of `data`, like
[`formants`](@ref): Praat's track is read at the frame centres
(`((k - 1) * winstep + 0.5) / sr` s) by linear interpolation between its frames
(`Formant: Get value at time...`); unvoiced frames, when `voiced_only`, and formants not
found are `NaN`. The `kwargs` are those of the first form.

Unlike [`formants`](@ref) (Burg LPC at the original sample rate, Hamming window, roots
filtered by bandwidth), no root is discarded for its bandwidth: Praat's formants are
simply the lowest roots.

# References
- P. Boersma and D. Weenink, *Praat: doing phonetics by computer*,
  `Sound: To Formant (burg)...`.
"""
function formants_praat(
    data::AbstractVector{<:Real},
    sr::Int;
    maximum_formant::Real=5500.0,
    max_number_of_formants::Real=5.0,
    window_length::Real=0.025,
    time_step::Real=0.0,
    pre_emphasis_from::Real=50.0,
    safety_margin::Real=50.0
)
    sr > 0 || throw(ArgumentError("sampling rate sr must be positive, got $sr"))
    isempty(data) && throw(ArgumentError("data must not be empty"))
    floor(Int, 2 * max_number_of_formants + 0.5) ≥ 1 || throw(ArgumentError(
        "max_number_of_formants must be ≥ 0.5, got $max_number_of_formants"))
    isfinite(maximum_formant) && maximum_formant ≥ 0 || throw(ArgumentError(
        "maximum_formant must be finite and ≥ 0, got $maximum_formant"))
    window_length > 0 || throw(ArgumentError("window_length must be positive, got " *
        "$window_length"))
    time_step ≥ 0 || throw(ArgumentError("time_step must be ≥ 0, got $time_step"))
    time, frequency, bandwidth = _pr_formant_burg(convert(Vector{Float64}, data),
        Float64(sr), Float64(time_step), Float64(max_number_of_formants),
        Float64(maximum_formant), Float64(window_length), Float64(pre_emphasis_from),
        Float64(safety_margin))
    return (; time, frequency, bandwidth)
end

function formants_praat(
    data::AbstractVector{T},
    pitch::Pitch;
    nformants::Int=3,
    voiced_only::Bool=true,
    kwargs...
) where {T<:AbstractFloat}
    nformants ≥ 1 || throw(ArgumentError("nformants must be ≥ 1, got $nformants"))
    setup = pitch.setup
    sr::Int, winstep::Int = setup.sr, setup.winstep
    nframes = length(pitch)
    out = fill(T(NaN), nformants, nframes)
    (nframes == 0 || isempty(data)) && return out
    time, frequency, _ = formants_praat(data, sr; kwargs...)
    t1 = time[1]
    dt = length(time) > 1 ? time[2] - time[1] : 1.0
    xmax = length(data) / sr
    nk = min(nformants, size(frequency, 1))
    voiced = get_voiced(pitch)
    for k in 1:nframes
        (voiced_only && !voiced[k]) && continue
        t = ((k - 1) * winstep + 0.5) / sr
        for j in 1:nk
            out[j, k] = T(_pr_formant_at(frequency, j, t1, dt, 0.0, xmax, t))
        end
    end
    return out
end

formants_praat(audio::AudioFile; kwargs...) =
    formants_praat(get_data(audio), get_sr(audio); kwargs...)
formants_praat(audio::AudioFile, pitch::Pitch; kwargs...) =
    formants_praat(get_data(audio), pitch; kwargs...)
