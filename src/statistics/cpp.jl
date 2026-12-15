# ---------------------------------------------------------------------------------------- #
#                               cepstral peak prominence                                   #
# ---------------------------------------------------------------------------------------- #
# How far the pitch peak of the power cepstrum stands out of the cepstrum's trend line
# (Hillenbrand et al. 1994), optionally smoothed in time and quefrency (CPPS, Hillenbrand
# and Houde 1996).

# Moving average of every column (dim = 1) or row (dim = 2) of A over `w` points centred
# on each one (w odd), truncated at the edges; A itself when w ≤ 1.
function _moving_average(A::Matrix{Float64}, w::Int, dim::Int)
    w <= 1 && return A
    h = w ÷ 2
    B = similar(A)
    n = size(A, dim)
    @inbounds for j in axes(A, 3 - dim), i in 1:n
        lo, hi = max(1, i - h), min(n, i + h)
        s = 0.0
        if dim == 1
            for k in lo:hi
                s += A[k, j]
            end
            B[i, j] = s / (hi - lo + 1)
        else
            for k in lo:hi
                s += A[j, k]
            end
            B[j, i] = s / (hi - lo + 1)
        end
    end
    return B
end

# The CPP of every row of a power spectrogram (frames × nfft÷2+1); see `cpp`.
function _cpp(
    spec::AbstractMatrix{<:Real},
    sr::Int,
    nfft::Int,
    pitchrange::Tuple{Real,Real},
    regression_range::Tuple{Real,Real},
    time_smoothing::Int,
    quefrency_smoothing::Int,
    dynamic_range::Float64
)
    nframes, nbins = size(spec)
    Q = nfft ÷ 2                                   # highest quefrency, samples
    qreg = max(1, round(Int, regression_range[1] * sr)):min(Q,
        isfinite(regression_range[2]) ? floor(Int, regression_range[2] * sr) : Q)
    length(qreg) >= 2 || throw(ArgumentError("regression_range $regression_range s " *
        "covers fewer than 2 quefrencies of a $nfft-point spectrum at $sr Hz"))
    qlo = max(1, ceil(Int, sr / pitchrange[2]))
    qhi = min(Q, floor(Int, sr / pitchrange[1]))
    qlo <= qhi || throw(ArgumentError("the pitch range $pitchrange needs quefrencies " *
        "from $(ceil(Int, sr / pitchrange[2])) samples, the spectrum gives up to $Q"))

    # cepstrum in dB, quefrencies 1:Q × frames: the real cepstrum of the frame's log
    # power spectrum L (dB, floored `dynamic_range` dB below its maximum) is
    #   c(q) = (L₀ + (-1)^q L_{N/2} + 2 Σ_{k=1}^{N/2-1} L_k cos(2π k q / N)) / N,
    # the inverse real FFT of L, and the power cepstrum is 10 log10 c(q)²
    Lc = Vector{ComplexF64}(undef, nbins)
    c = Vector{Float64}(undef, nfft)
    plan = plan_brfft(Lc, nfft)
    fl_ratio = 10.0^(-dynamic_range / 10)
    cdB = Matrix{Float64}(undef, Q, nframes)
    for j in 1:nframes
        P = view(spec, j, :)
        fl = max(Float64(maximum(P)) * fl_ratio, floatmin(Float64))
        @inbounds for k in 1:nbins
            Lc[k] = 10 * log10(max(Float64(P[k]), fl))
        end
        mul!(c, plan, Lc)
        @inbounds for q in 1:Q
            v = c[q+1] / nfft
            cdB[q, j] = 10 * log10(v * v + 1e-20)
        end
    end

    # CPPS: smoothing along time (frames) and quefrency
    cdB = _moving_average(cdB, time_smoothing, 2)
    cdB = _moving_average(cdB, quefrency_smoothing, 1)

    # least-squares line over the regression quefrencies: same abscissae for every frame
    x̄ = (first(qreg) + last(qreg)) / 2
    sxx = sum(q -> abs2(q - x̄), qreg)

    out = Vector{Float64}(undef, nframes)
    @inbounds for j in 1:nframes
        sy, sxy = 0.0, 0.0
        for q in qreg
            y = cdB[q, j]
            sy += y
            sxy += (q - x̄) * y
        end
        ȳ = sy / length(qreg)
        slope = sxy / sxx
        ip, yp = qlo, cdB[qlo, j]
        for q in qlo+1:qhi
            cdB[q, j] > yp && ((ip, yp) = (q, cdB[q, j]))
        end
        out[j] = yp - (ȳ + slope * (ip - x̄))
    end
    return out
end

function _check_cpp_args(pitchrange, regression_range, time_smoothing,
    quefrency_smoothing, dynamic_range)
    0 < pitchrange[1] < pitchrange[2] || throw(ArgumentError("need 0 < pitchrange[1] < " *
        "pitchrange[2], got $pitchrange"))
    0 <= regression_range[1] < regression_range[2] || throw(ArgumentError(
        "regression_range must satisfy 0 ≤ regression_range[1] < regression_range[2] " *
        "(seconds), got $regression_range"))
    (time_smoothing >= 1 && isodd(time_smoothing)) || throw(ArgumentError(
        "time_smoothing must be an odd number of frames ≥ 1, got $time_smoothing"))
    (quefrency_smoothing >= 1 && isodd(quefrency_smoothing)) || throw(ArgumentError(
        "quefrency_smoothing must be an odd number of samples ≥ 1, got " *
        "$quefrency_smoothing"))
    dynamic_range > 0 || throw(ArgumentError("dynamic_range must be positive, got " *
        "$dynamic_range"))
    return nothing
end

"""
    cpp(spec::AbstractMatrix, sr::Int; pitchrange=(60, 330), nfft=2 * (size(spec, 2) - 1),
        regression_range=(0.001, Inf), time_smoothing=1, quefrency_smoothing=1,
        dynamic_range=100) -> Vector
    cpp(stft::Stft; kwargs...) -> Vector
    cpp(data::Vector, sr::Int; winsize, winstep=round(Int, 0.01sr), nfft, kwargs...) -> Vector
    cpp(audio::AudioFile; kwargs...) -> Vector
    cpp(data::Vector{T}, pitch::PitchTrack{T}; winsize, nfft, voiced_only=true,
        kwargs...) -> Vector{T}

Cepstral peak prominence in dB (Hillenbrand et al. 1994) of every frame: how far the
peak of the power cepstrum at the voice's period stands out of the cepstrum's trend.
A strongly periodic voice has a tall, narrow peak at its period (high CPP); a breathy,
rough or noisy one a low peak.

For every frame (a row of `spec`, a `frames × (nfft ÷ 2 + 1)` power spectrogram as
[`get_spec`](@ref) of a [`Stft`](@ref)):
1. the log power spectrum in dB, floored `dynamic_range` dB below the frame's maximum
   (so a silent frame has a flat cepstrum and a CPP near 0);
2. its real cepstrum `c(q)`, and the power cepstrum `10 log10 c(q)²` in dB;
3. with `time_smoothing > 1` and/or `quefrency_smoothing > 1`, a centred moving average
   of the power cepstrum over that many frames and quefrency samples (odd counts,
   truncated at the edges): this is the smoothed CPP, CPPS (Hillenbrand and Houde 1996;
   Praat's `PowerCepstrogram: Get CPPS` averages over 0.02 s and 0.0005 s);
4. a straight line fitted by least squares to the power cepstrum over the quefrencies
   of `regression_range` (seconds; `Inf` is the highest quefrency, `nfft ÷ 2` samples);
5. CPP is the height of the largest cepstral value in the quefrency range of
   `pitchrange` (`sr / fmax` to `sr / fmin` samples, clipped to the highest quefrency)
   above the line at the same quefrency.

The other methods compute the spectrogram first:
* `Stft`: its spectrogram (squared when it holds magnitudes) and sample rate;
* `data, sr` and `AudioFile`: a Hann-windowed `Stft` of `winsize` samples (default:
  three periods of `pitchrange[1]`), hop `winstep`, `nfft = nextpow(2, winsize)`;
* `data, pitch`: one frame of `winsize` samples (default: three periods of the lowest
  f0 of the track), Hann-windowed and centred on every frame of the [`PitchTrack`](@ref)
  (sample `1 + (k - 1) * winstep`, zeros outside the signal), with `pitchrange` from the
  track; one value per frame of `pitch`, `NaN` on unvoiced frames when `voiced_only`.

The result has the element type of the spectrogram (of `data` for the signal methods).

# References
- J. Hillenbrand, R. A. Cleveland and R. L. Erickson (1994), "Acoustic correlates of
  breathy vocal quality", *J. Speech Hear. Res.* 37, 769-778.
- J. Hillenbrand and R. A. Houde (1996), "Acoustic correlates of breathy vocal quality:
  dysphonic voices and continuous speech", *J. Speech Hear. Res.* 39, 311-321.
- P. Boersma and D. Weenink, *Praat: doing phonetics by computer*,
  `PowerCepstrogram: Get CPPS...`.
"""
function cpp(
    spec::AbstractMatrix{T},
    sr::Int;
    pitchrange::Tuple{Real,Real}=(60, 330),
    nfft::Int=2 * (size(spec, 2) - 1),
    regression_range::Tuple{Real,Real}=(0.001, Inf),
    time_smoothing::Int=1,
    quefrency_smoothing::Int=1,
    dynamic_range::Real=100.0
) where {T<:Real}
    sr > 0 || throw(ArgumentError("sampling rate sr must be positive, got $sr"))
    size(spec, 2) == nfft ÷ 2 + 1 || throw(ArgumentError("a $nfft-point spectrum has " *
        "$(nfft ÷ 2 + 1) bins, the spectrogram has $(size(spec, 2)) columns"))
    _check_cpp_args(pitchrange, regression_range, time_smoothing, quefrency_smoothing,
        dynamic_range)
    R = T <: AbstractFloat ? T : Float64
    size(spec, 1) == 0 && return R[]
    v = _cpp(spec, sr, nfft, pitchrange, regression_range, time_smoothing,
        quefrency_smoothing, Float64(dynamic_range))
    return convert(Vector{R}, v)
end

function cpp(s::Stft{T}; kwargs...) where {T<:AbstractFloat}
    spec = get_spectrum(s) === power ? get_spec(s) : get_spec(s) .^ 2
    return cpp(spec, get_sr(s); nfft=get_nfft(s), kwargs...)
end

# default CPP analysis window: three periods of the lowest f0
_cpp_window(sr::Int, fmin::Real) = ceil(Int, 3 * sr / fmin)

function cpp(
    data::Vector{T},
    sr::Int;
    pitchrange::Tuple{Real,Real}=(60, 330),
    winsize::Int=_cpp_window(sr, pitchrange[1]),
    winstep::Int=round(Int, 0.01 * sr),
    nfft::Int=nextpow(2, winsize),
    kwargs...
) where {T<:AbstractFloat}
    length(data) >= winsize || return T[]
    s = Stft(data, sr; type=Hanning, winsize, winstep, nfft)
    return cpp(s; pitchrange, kwargs...)
end

cpp(audio::AudioFile; kwargs...) = cpp(get_data(audio), get_sr(audio); kwargs...)

function cpp(
    data::Vector{T},
    p::PitchTrack{T};
    pitchrange::Tuple{Real,Real}=p.setup.pitchrange,
    winsize::Int=_cpp_window(p.setup.sr, pitchrange[1]),
    nfft::Int=nextpow(2, winsize),
    voiced_only::Bool=true,
    kwargs...
) where {T<:AbstractFloat}
    # p.setup is abstractly typed: read the scalars once, with concrete types
    setup = p.setup
    sr::Int, step::Int = setup.sr, setup.winstep
    winsize >= 2 || throw(ArgumentError("winsize must be at least 2, got $winsize"))
    nfft >= winsize || throw(ArgumentError("nfft must be ≥ winsize, got nfft = $nfft, " *
        "winsize = $winsize"))
    out = fill(T(NaN), length(p))
    frames = voiced_only ? findall(p.voiced) : collect(1:length(p))
    isempty(frames) && return out

    spec = _centred_power_spec(data, frames, sr, step, winsize, nfft)
    v = cpp(spec, sr; pitchrange, nfft, kwargs...)
    @inbounds for (i, k) in enumerate(frames)
        out[k] = T(v[i])
    end
    return out
end

# Power spectra (one row per frame) of Hann-windowed frames of `winsize` samples centred
# on samples 1 + (k - 1) * step of the frames k in `frames`; zeros outside the signal.
function _centred_power_spec(data::Vector{T}, frames::AbstractVector{Int}, sr::Int,
    step::Int, winsize::Int, nfft::Int) where {T<:AbstractFloat}
    w = Float64[0.5 - 0.5 * cos(2π * i / (winsize - 1)) for i in 0:winsize-1]
    buf = zeros(Float64, nfft)
    X = Vector{ComplexF64}(undef, nfft ÷ 2 + 1)
    plan = plan_rfft(buf)
    spec = Matrix{Float64}(undef, length(frames), nfft ÷ 2 + 1)
    half = winsize ÷ 2
    for (i, k) in enumerate(frames)
        lo = 1 + (k - 1) * step - half
        @inbounds for j in 0:winsize-1
            buf[j+1] = Float64(_sample(data, lo + j)) * w[j+1]
        end
        mul!(X, plan, buf)
        @inbounds for b in eachindex(X)
            spec[i, b] = abs2(X[b])
        end
    end
    return spec
end
