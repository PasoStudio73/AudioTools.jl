# ---------------------------------------------------------------------------------------- #
#                                  shared pitch helpers                                    #
# ---------------------------------------------------------------------------------------- #
# Helpers shared by the pitch estimators. Every estimator frames the signal the same
# way: frame `k` is centred on sample `1 + (k - 1) * winstep` of the zero-padded
# signal, so there are `(n - 1) ÷ winstep + 1` frames.

# Zero-pad `data` by `pad` samples on each side (as T).
function _padded(data::Vector{T}, n::Int, pad::Int) where {T<:AbstractFloat}
    xpad = zeros(T, n + 2pad)
    for i in eachindex(data)
        xpad[pad + i] = data[i]
    end
    return xpad
end

# Number of analysis frames of a signal of `n` samples with hop `winstep`.
_nframes(n::Int, winstep::Int) = n === 0 ? 0 : (n - 1) ÷ winstep + 1

# Default analysis window (samples) of the frame-based estimators: 64 ms, and at
# least two periods of the lowest f0 plus a margin (YIN needs `2 * sr / fmin`).
_default_window(sr::Int, fmin::Int) =
    max(round(Int, 0.064 * sr), 2 * ceil(Int, sr / fmin) + 2)

# Argument checks common to the frame-based estimators.
function _check_frame_args(sr::Int, pitchrange::Tuple{Int,Int}, winstep::Int, winsize::Int)
    fmin, fmax = pitchrange
    sr > 0 || throw(ArgumentError("sampling rate sr must be positive, got $sr"))
    0 < fmin < fmax || throw(ArgumentError("need 0 < pitchrange[1] < pitchrange[2], " *
        "got pitchrange=$pitchrange"))
    fmax < sr / 2 || throw(ArgumentError("pitchrange[2]=$fmax Hz must be below " *
        "sr/2 = $(sr / 2) Hz"))
    winstep > 0 || throw(ArgumentError("winstep must be positive, got $winstep"))
    winsize > 1 || throw(ArgumentError("winsize must be at least 2 samples, got $winsize"))
    return nothing
end

# Silence floor of a frame of `window` samples: frames whose energy is at or below
# it are unvoiced (as in pYIN: 1e-10 of the frame energy at the mean signal power).
function _energy_floor(data::Vector{T}, window::Int) where {T<:AbstractFloat}
    signal_power = sum(abs2, data) / max(length(data), 1)
    return max(window * signal_power * T(1e-10), floatmin(T))
end

# Threshold voicing decision: `f0` when `score ≥ thresh`, NaN otherwise.
@inline _threshold_voicing(f0::T, score::T, thresh::T) where {T<:AbstractFloat} =
    (score ≥ thresh && f0 > zero(T)) ? f0 : T(NaN)

# Frame the signal and run `estimate(frame) -> (f0, strength)` on every non-silent
# frame of `window` samples. `estimate` returns NaN for unvoiced frames; silent frames
# are unvoiced with strength 0. Returns `(f0, voiced, voicing)` with
# `voiced[k] == !isnan(f0[k])`. `frame` is reused, so `estimate` must not keep it.
function _track_frames(
    estimate::F,
    data::Vector{T},
    winstep::Int,
    window::Int
) where {F,T<:AbstractFloat}
    n = length(data)
    nframes = _nframes(n, winstep)
    f0 = fill(T(NaN), nframes)
    voicing = zeros(T, nframes)
    if nframes > 0
        pad = window
        xpad = _padded(data, n, pad)
        efloor = _energy_floor(data, window)
        frame = Vector{T}(undef, window)
        for k in 1:nframes
            start = pad + 1 + (k - 1) * winstep - window ÷ 2
            copyto!(frame, 1, xpad, start, window)
            sum(abs2, frame) > efloor || continue
            f, s = estimate(frame)
            f0[k] = f
            voicing[k] = clamp(s, zero(T), one(T))
        end
    end
    voiced = Bool[!isnan(f) for f in f0]
    return f0, voiced, voicing
end

# ---------------------------------------------------------------------------------------- #
#                                   spectral helpers                                       #
# ---------------------------------------------------------------------------------------- #
# Nearest power of two to v (audioFlux util_roundPowerTwo).
function _round_pow2(v::Integer)
    ispow2(v) && return Int(v)
    lo = prevpow(2, v); hi = nextpow(2, v)
    return v - lo < hi - v ? lo : hi
end

# Bins (0-based) of a spectrum of `nfft` points at `sr` whose frequency lies in
# [pitchrange[1], pitchrange[2]].
_bin_range(pitchrange::Tuple{Int,Int}, sr::Int, nfft::Int) =
    ceil(Int, pitchrange[1] * nfft / sr):floor(Int, pitchrange[2] * nfft / sr)

# 1-based index into a one-sided spectrum (`nfft ÷ 2 + 1` bins) of the 0-based bin
# `m` of the full, conjugate-symmetric spectrum of a real signal.
@inline function _fold_bin(m::Int, nfft::Int)
    m = mod(m, nfft)
    return (m ≤ nfft ÷ 2 ? m : nfft - m) + 1
end

# Magnitude spectrum (one-sided, `nfft ÷ 2 + 1` bins) of `frame .* win` zero-padded to
# the length of `buf`; `plan` is an rfft plan for `buf`, `X` its output buffer.
function _frame_mag!(
    mag::Vector{T},
    buf::Vector{T},
    X::Vector{Complex{T}},
    plan,
    frame::Vector{T},
    win::Vector{T}
) where {T<:AbstractFloat}
    fill!(buf, zero(T))
    @inbounds for i in eachindex(frame)
        buf[i] = frame[i] * win[i]
    end
    mul!(X, plan, buf)
    @inbounds for i in eachindex(mag)
        mag[i] = abs(X[i])
    end
    return mag
end

# FFT size of the HPS/LHS analysis: the power of two nearest to `sr` (about 1 Hz per
# bin), at least the frame length.
_harmonic_nfft(sr::Int, winsize::Int) = max(_round_pow2(sr), nextpow(2, winsize))

# Number of harmonics that fit below the Nyquist frequency for every candidate.
_harmonic_count(harmonics::Int, sr::Int, fmax::Int) =
    clamp(harmonics, 1, max(1, sr ÷ (fmax + 1)))

# Harmonic salience of the HPS/LHS winner in [0, 1]: where the mean log magnitude of
# its `nharm` harmonics (`lbest`) lies between the mean log magnitude of the searched
# spectrum (bins 1 … `nharm` × the highest candidate bin) and the log of its peak.
function _harmonic_salience(
    mag::Vector{T},
    lbest::T,
    bins::UnitRange{Int},
    nharm::Int,
    nfft::Int
) where {T<:AbstractFloat}
    hi = min(length(mag), nharm * last(bins) + 1)
    tiny = floatmin(T)
    lmean = zero(T)
    lpeak = T(-Inf)
    @inbounds for i in 2:hi
        l = log(max(mag[i], tiny))
        lmean += l
        lpeak = max(lpeak, l)
    end
    lmean /= max(hi - 1, 1)
    span = lpeak - lmean
    span > zero(T) || return zero(T)
    return clamp((lbest - lmean) / span, zero(T), one(T))
end

# ---------------------------------------------------------------------------------------- #
#                                  time-domain helpers                                     #
# ---------------------------------------------------------------------------------------- #
# Lag range (samples) of the f0 range `pitchrange` for an analysis of `n` lags.
function _lag_range(sr::Int, pitchrange::Tuple{Int,Int}, n::Int)
    fmin, fmax = pitchrange
    kmin = max(1, floor(Int, sr / fmax))
    kmax = min(n - 1, ceil(Int, sr / fmin))
    kmin < kmax || throw(ArgumentError("f0 range $fmin-$fmax Hz is not resolvable " *
        "with $n lags at $sr Hz"))
    return kmin, kmax
end

# Parabolic interpolation of a peak (or dip) at index `k` of `v`: fractional index.
@inline function _parabolic_peak(v::AbstractVector{T}, k::Int) where {T<:AbstractFloat}
    (k ≤ 1 || k ≥ length(v)) && return T(k)
    a, b, c = v[k - 1], v[k], v[k + 1]
    d = a - 2b + c
    return d == 0 ? T(k) : k + (a - c) / (2d)
end
