# ---------------------------------------------------------------------------------------- #
#                                        praat gne                                         #
# ---------------------------------------------------------------------------------------- #
# Praat's glottal-to-noise excitation ratio, `Sound: To Harmonicity (gne)...`
# (Sound_to_Harmonicity_GNE.cpp, after Michaelis, Gramss & Strube 1997), ported from
# JuliaPraat (harmonicity_gne.jl and the autocorrelation LPC of lpc.jl).
#
# Needs the axis helpers of praat_pulses.jl and the resampling and FFT helpers of
# formants_praat.jl.

# sampling frequency, LPC window length and time step of the analysis
const _PR_GNE_SR = 10000.0
const _PR_GNE_LPC_WINDOW = 30e-3
const _PR_GNE_LPC_STEP = 10e-3
const _PR_GNE_LPC_ORDER = 13

# Autocorrelation LPC of one windowed frame (Markel & Gray, p. 219): writes the
# coefficients into out[1:n] and returns n (0 for a silent frame). The Levinson-Durbin
# recursion stops when the error power is no longer positive; `r`, `a`, `rc` (length
# m + 1) are buffers that, as in Praat, are not cleared between frames.
function _pr_lpc_autocorrelation!(out::Vector{Float64}, x::Vector{Float64}, m::Int,
    r::Vector{Float64}, a::Vector{Float64}, rc::Vector{Float64})
    n = length(x)
    @inbounds for i in 1:m+1
        s = 0.0
        for k in 1:n-i+1
            s += x[k] * x[k+i-1]
        end
        r[i] = s
    end
    r[1] == 0.0 && return 0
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
    return iend
end

# Praat's Sound_to_LPC_autocorrelation (no pre-emphasis) followed by LPC & Sound: Filter
# (inverse): the residual e[i] = s[i] + Σₖ aₖ s[i-k] of `s` (on axis `a`), with the
# coefficients of the frame nearest to each sample; samples outside the frames become 0.
function _pr_lpc_flatten(s::Vector{Float64}, a::_PrAxis, m::Int, window_length::Float64,
    time_step::Float64)
    # short-term analysis: frames of twice `window_length`, centred in the sound
    duration = a.dx * a.nx
    nframes = floor(Int, (duration - 2.0 * window_length) / time_step) + 1
    t1 = a.x1 - 0.5 * a.dx + 0.5 * duration - 0.5 * (nframes * time_step) + 0.5 * time_step
    faxis = _PrAxis(nframes, time_step, t1, a.xmin, a.xmax)
    # Praat's GAUSSIAN_2 window over the odd frame
    nframe = 2 * floor(Int, window_length / a.dx) + 1
    imid = 0.5 * (nframe + 1)
    edge = exp(-12.0)
    window = [(exp(-48.0 * ((i - imid) / nframe)^2) - edge) / (1.0 - edge)
              for i in 1:nframe]
    frame = Vector{Float64}(undef, nframe)
    r, buf, rc = zeros(m + 1), zeros(m + 1), zeros(m + 1)
    out = zeros(m)
    coefficients = Vector{Vector{Float64}}(undef, nframes)
    for iframe in 1:nframes
        start = _pr_nearest_index(a, _pr_index_to_x(faxis, iframe)) - nframe ÷ 2
        @inbounds for i in 1:nframe
            j = start + i - 1
            frame[i] = (1 ≤ j ≤ a.nx ? s[j] : 0.0) * window[i]
        end
        n = _pr_lpc_autocorrelation!(out, frame, m, r, buf, rc)
        coefficients[iframe] = out[1:n]
    end
    # inverse filtering
    flat = copy(s)
    @inbounds for i in eachindex(flat)
        iframe = _pr_nearest_index(faxis, _pr_index_to_x(a, i))
        if iframe < 1 || iframe > nframes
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

# Raised-cosine band filter of the bins `spectrum` (bin k at (k - 1) df) into `out`.
function _pr_gne_band!(out::Vector{ComplexF64}, spectrum::Vector{ComplexF64}, df::Float64,
    fmid::Float64, bandwidth::Float64)
    fmin = fmid - 0.5 * bandwidth
    fmax = fmid + 0.5 * bandwidth
    k2 = 2π / bandwidth
    @inbounds for k in eachindex(spectrum)
        f = (k - 1) * df
        out[k] = (f < fmin || f > fmax) ? 0.0im :
                 spectrum[k] * (0.5 + 0.5 * cos(k2 * (f - fmid)))
    end
    return out
end

# Praat's Spectrum_to_Sound of the bins `spectrum` (bin k at (k - 1) df); the band
# spectra have a real last bin, so the sound has 2 (nbins - 1) samples.
function _pr_gne_band_samples(spectrum::Vector{ComplexF64}, df::Float64)
    n = 2 * length(spectrum) - 2
    bins = copy(spectrum)
    bins[1] = complex(real(bins[1]), 0.0)
    bins[end] = complex(real(bins[end]), 0.0)
    samples = _pr_irfft(bins, n)
    samples .*= n * df
    return samples
end

# Largest normalised cross-correlation of two envelopes within lags of ±0.31 ms
# (Sounds_crossCorrelate_short, then Vector_getMaximum without interpolation).
function _pr_gne_max_xcorr(me::AbstractVector{Float64}, thee::AbstractVector{Float64},
    mypower::Float64, thypower::Float64, dt::Float64)
    i1 = ceil(Int, -3.1e-4 / dt)
    i2 = floor(Int, 3.1e-4 / dt)
    factor = (mypower != 0.0 && thypower != 0.0) ?
             1.0 / (sqrt(mypower) * sqrt(thypower)) : 1.0
    nme, nthee = length(me), length(thee)
    best = -Inf
    for di in i1:i2
        acc = 0.0
        @inbounds for i in max(1, 1 - di):min(nme, nthee - di)
            acc += me[i] * thee[i+di]
        end
        best = max(best, acc * factor)
    end
    return best
end

# Praat's Sound_to_Harmonicity_GNE: (gne, band centres, correlation matrix).
function _pr_gne(x::Vector{Float64}, sr::Float64, fmin::Float64, fmax::Float64,
    bandwidth::Float64, step::Float64)
    original = _pr_sound_axis(length(x), sr)
    duration = original.xmax - original.xmin

    # step 1: resample to 10 kHz and remove the mean
    s, a = _pr_resample(x, original, _PR_GNE_SR, 500)
    s .-= sum(s) / length(s)

    # step 2: spectral flattening by 13th-order LPC inverse filtering
    flat = _pr_lpc_flatten(s, a, _PR_GNE_LPC_ORDER, _PR_GNE_LPC_WINDOW, _PR_GNE_LPC_STEP)

    # spectrum of the flattened signal (Sound_to_Spectrum, fast) and of its Hilbert
    # transform
    nfft = nextpow(2, length(flat))
    padded = zeros(nfft)
    copyto!(padded, flat)
    spectrum = _pr_rfft(padded)
    spectrum .*= a.dx
    spectrum[1] = complex(real(spectrum[1]), 0.0)
    spectrum[end] = complex(real(spectrum[end]), 0.0)
    df = 1.0 / (a.dx * nfft)
    hilbert = [complex(imag(z), -real(z)) for z in spectrum]

    # band centres, accumulated by `+=` as in Praat
    centres = Float64[]
    fmid = fmin
    while fmid ≤ fmax
        push!(centres, fmid)
        fmid += step
    end
    nbands = length(centres)

    # step 3: Hilbert envelopes of the bands over the original duration, mean removed
    dt = 1.0 / ((2 * length(spectrum) - 2) * df)
    nenv = 1 + floor(Int, (duration - 0.5 * dt) / dt)
    envelopes = Matrix{Float64}(undef, nenv, nbands)
    band, hband = similar(spectrum), similar(hilbert)
    for (iband, centre) in enumerate(centres)
        _pr_gne_band!(band, spectrum, df, centre, bandwidth)
        _pr_gne_band!(hband, hilbert, df, centre, bandwidth)
        b = _pr_gne_band_samples(band, df)
        h = _pr_gne_band_samples(hband, df)
        env = view(envelopes, :, iband)
        @inbounds for i in 1:nenv
            env[i] = hypot(i ≤ length(b) ? b[i] : 0.0, i ≤ length(h) ? h[i] : 0.0)
        end
        env .-= sum(env) / nenv
    end

    # steps 4-6: largest cross-correlation of the envelopes of distant bands
    correlation = zeros(nbands, nbands)
    power = [sum(abs2, view(envelopes, :, i)) for i in 1:nbands]
    for row in 2:nbands, col in 1:row-1
        abs(row - col) < 0.5 * bandwidth / step && continue
        correlation[row, col] = _pr_gne_max_xcorr(view(envelopes, :, row),
            view(envelopes, :, col), power[row], power[col], dt)
    end
    gne = nbands == 0 ? NaN : maximum(correlation)
    return gne, centres, correlation
end

"""
    gne_praat(data, sr::Int; minimum_frequency=500.0, maximum_frequency=4500.0,
              bandwidth=1000.0, step=80.0) -> (gne, frequency, correlation)

Praat's glottal-to-noise excitation ratio of `data` at `sr` Hz
(`Sound: To Harmonicity (gne)...`, Michaelis et al. 1997). The sound is resampled to
10 kHz and spectrally flattened by 13th-order LPC inverse filtering. Hilbert envelopes are
then taken in bands of `bandwidth` Hz, with centres from `minimum_frequency` to
`maximum_frequency` in steps of `step` Hz. The GNE is the largest cross-correlation
(lags within ±0.31 ms) between the envelopes of two bands at least `bandwidth / 2` apart.
Glottal pulses excite all bands at once, so their envelopes correlate: values near 1 mean a
voice excited by glottal pulses, values near 0 one excited by noise (breathiness,
whisper). Unlike HNR it needs no pitch track.

Returns a named tuple with `gne`, `frequency` (the band centres, Hz) and `correlation`
(Praat's GNE matrix: `correlation[i, j]` for `i > j` and bands far enough apart is the
largest correlation of the envelopes of bands `i` and `j`; the other entries are 0).
Throws an `ArgumentError` when the sound is shorter than two LPC windows (60 ms at
10 kHz).

# References
- D. Michaelis, T. Gramss and H. W. Strube, "Glottal-to-noise excitation ratio – a new
  measure for describing pathological voices", *Acustica* 83, 700–706, 1997.
- P. Boersma and D. Weenink, *Praat: doing phonetics by computer*,
  `Sound: To Harmonicity (gne)...`.
"""
function gne_praat(data::AbstractVector{<:Real}, sr::Int;
    minimum_frequency::Real=500.0, maximum_frequency::Real=4500.0,
    bandwidth::Real=1000.0, step::Real=80.0)
    sr > 0 || throw(ArgumentError("sampling rate sr must be positive, got $sr"))
    for (name, v) in (("minimum_frequency", minimum_frequency),
        ("maximum_frequency", maximum_frequency), ("bandwidth", bandwidth), ("step", step))
        v > 0 || throw(ArgumentError("$name must be positive, got $v"))
    end
    all(isfinite, data) || throw(ArgumentError("data must be finite"))
    # the resampled sound must hold two LPC windows
    up = _PR_GNE_SR / sr
    duration = abs(up - 2) < 1e-6 || abs(up - 1) < 1e-6 ? length(data) * (1 / sr) :
               floor(Int, length(data) / sr * _PR_GNE_SR + 0.5) * (1 / _PR_GNE_SR)
    duration ≥ 2 * _PR_GNE_LPC_WINDOW || throw(ArgumentError("the sound " *
        "($(length(data) / sr) s) is shorter than two LPC windows " *
        "($(2 * _PR_GNE_LPC_WINDOW) s)"))
    gne, frequency, correlation = _pr_gne(convert(Vector{Float64}, data), Float64(sr),
        Float64(minimum_frequency), Float64(maximum_frequency), Float64(bandwidth),
        Float64(step))
    return (; gne, frequency, correlation)
end

gne_praat(audio::AudioFile; kwargs...) =
    gne_praat(get_data(audio), get_sr(audio); kwargs...)
