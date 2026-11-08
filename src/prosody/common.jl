# Shared types and signal-processing helpers.

"""
    F0Track

Result of an f0 estimator, one entry per analysis frame.

Fields:

* `times::Vector{Float64}`: frame centre times in seconds. Frame `k` is
  centred on sample `1 + (k - 1) * hop_samples`, so `times[1] == 0` and the
  frames cover the whole signal (the signal is zero-padded at both ends).
* `f0::Vector{Float64}`: estimated fundamental frequency in Hz, `NaN` for
  unvoiced frames.
* `voiced::Vector{Bool}`: voicing decision of the tracker
  (`voiced[k] == !isnan(f0[k])`).
* `voicing::Vector{Float64}`: per-frame voicing strength in `[0, 1]`, computed
  before tracking. For [`pyin`](@ref) it is the voicing probability (the
  total probability mass of the frame's pitch candidates); for
  [`rapt`](@ref) it is the peak normalized cross-correlation of the strongest
  candidate (0 if the frame has no candidate).
"""
struct F0Track
    times::Vector{Float64}
    f0::Vector{Float64}
    voiced::Vector{Bool}
    voicing::Vector{Float64}
end

Base.length(t::F0Track) = length(t.times)

function Base.show(io::IO, t::F0Track)
    n = length(t)
    nv = count(t.voiced)
    print(io, "F0Track(", n, " frames, ", nv, " voiced")
    if nv > 0
        f = filter(!isnan, t.f0)
        print(io, ", f0 ", round(minimum(f); digits=1), "-", round(maximum(f); digits=1), " Hz")
    end
    print(io, ")")
end

function _check_common(fs, fmin, fmax, hop, window)
    fs > 0 || throw(ArgumentError("sampling rate fs must be positive, got $fs"))
    0 < fmin < fmax || throw(ArgumentError("need 0 < fmin < fmax, got fmin=$fmin, fmax=$fmax"))
    fmax < fs / 4 || throw(ArgumentError("fmax=$fmax Hz must be below fs/4 = $(fs / 4) Hz"))
    hop > 0 || throw(ArgumentError("hop must be positive, got $hop"))
    window > 0 || throw(ArgumentError("window must be positive, got $window"))
    return nothing
end

# Frame layout: hop in samples, number of frames, frame centre times.
function _frames(n::Int, fs::Float64, hop::Float64)
    hs = max(1, round(Int, hop * fs))
    nf = n == 0 ? 0 : (n - 1) ÷ hs + 1
    times = [(k - 1) * hs / fs for k in 1:nf]
    return hs, nf, times
end

# Zero-pad `x` by `p` samples on each side (as Float64).
function _padded(x::AbstractVector{<:Real}, p::Int)
    n = length(x)
    xp = zeros(Float64, n + 2p)
    for (i, v) in enumerate(x)
        xp[p + i] = Float64(v)
    end
    return xp
end

# Vertex of the parabola through (-1, ym), (0, y0), (1, yp): (offset, value).
@inline function _parabolic(ym::Float64, y0::Float64, yp::Float64)
    den = ym - 2y0 + yp
    if den == 0 || !isfinite(den)
        return 0.0, y0
    end
    δ = 0.5 * (ym - yp) / den
    δ = clamp(δ, -0.5, 0.5)
    return δ, y0 - 0.25 * (ym - yp) * δ
end

# Hann window of length n (symmetric, strictly positive endpoints).
_hann(n::Int) = [0.5 - 0.5 * cos(2π * i / (n + 1)) for i in 1:n]

"""
    _decimate(x, K) -> y

Low-pass filter `x` with a Hann-windowed sinc FIR (cutoff `0.45 / K` cycles
per sample, linear phase, zero delay) and keep every `K`-th sample starting
with the first, so that `y[q]` corresponds to `x[1 + (q - 1) * K]`.
"""
function _decimate(x::Vector{Float64}, K::Int)
    K == 1 && return copy(x)
    fc = 0.45 / K
    L = 8K
    h = Vector{Float64}(undef, 2L + 1)
    for i in -L:L
        s = i == 0 ? 2fc : sin(2π * fc * i) / (π * i)
        h[i + L + 1] = s * (0.5 + 0.5 * cos(π * i / (L + 1)))
    end
    h ./= sum(h)
    n = length(x)
    nq = (n - 1) ÷ K + 1
    y = zeros(Float64, nq)
    @inbounds for q in 1:nq
        c = 1 + (q - 1) * K
        lo = max(1, c - L)
        hi = min(n, c + L)
        s = 0.0
        for i in lo:hi
            s += h[i - c + L + 1] * x[i]
        end
        y[q] = s
    end
    return y
end
