# sample j of `data`, or 0 outside the signal
@inline _sample(data::AbstractVector{T}, j::Int) where T =
    1 ≤ j ≤ length(data) ? @inbounds(data[j]) : zero(T)

# ---------------------------------------------------------------------------------------- #
#                                           hnr                                            #
# ---------------------------------------------------------------------------------------- #
"""
    hnr(data::Vector{T}, p::PitchTrack{T}; periods=4.5) -> Vector{T}

Harmonics-to-noise ratio in dB of every frame of `p`, `NaN` on unvoiced frames.

Autocorrelation method of Boersma (1993), as Praat's `To Harmonicity (ac)`: each
voiced frame is mean-removed and Hann-windowed over `periods` periods of the lowest
searched f0; its normalized autocorrelation is divided by that of the window, and
its peak `r` near the lag of the tracked f0 (`sr / f0[k]`, ±2 samples, refined by
parabolic interpolation) gives `HNR = 10 log10(r / (1 - r))`, with `r` clamped to
`[1e-4, 1 - 1e-4]` (about -40 to +40 dB).

The pitch is taken from `p`, not searched again, so the HNR follows the voicing
decisions and octave choices of the tracker.
"""
function hnr(data::Vector{T}, p::PitchTrack{T}; periods::Real=4.5) where {T<:AbstractFloat}
    periods > 2 || throw(ArgumentError("periods must be > 2, got $periods"))
    # p.setup is abstractly typed: read the scalars once, with concrete types, so the
    # frame loop below (a separate function) is fully type stable
    setup = p.setup
    sr::Int, step::Int, fmin::Int = setup.sr, setup.winstep, _fmin(setup)
    nframes = length(p)
    out = fill(T(NaN), nframes)
    nframes == 0 && return out

    tmax = ceil(Int, sr / fmin)               # longest period searched, in samples
    N = max(2 * (tmax + 3), round(Int, periods * sr / fmin))
    kmax = tmax + 3

    # Hann window and its autocorrelation at lags 0:kmax
    w = T[0.5 - 0.5 * cos(2π * i / (N - 1)) for i in 0:N-1]
    rw = T[_lagprod(w, k) for k in 0:kmax]

    _hnr!(out, data, p.f0, p.voiced, w, rw, sr, step, kmax)
    return out
end

# sum_i x[i] * x[i + l]: the (unnormalized) autocorrelation of x at lag l
@inline function _lagprod(x::AbstractVector{T}, l::Int) where T
    s = zero(T)
    @inbounds @simd for i in 1:length(x)-l
        s += x[i] * x[i+l]
    end
    return s
end

# window-corrected normalized autocorrelation of the windowed frame xw at lag l
@inline _nacf(xw, rw, r0, l) = (_lagprod(xw, l) / r0) / (rw[l+1] / rw[1])

function _hnr!(
    out::Vector{T},
    data::Vector{T},
    f0::Vector{T},
    voiced::BitVector,
    w::Vector{T},
    rw::Vector{T},
    sr::Int,
    step::Int,
    kmax::Int
) where {T<:AbstractFloat}
    N = length(w)
    half = N ÷ 2
    n = length(data)
    xw = Vector{T}(undef, N)
    @inbounds for k in eachindex(out)
        voiced[k] || continue
        f = f0[k]
        (isfinite(f) && f > 0) || continue
        k0 = round(Int, sr / f)
        2 ≤ k0 ≤ kmax - 2 || continue

        # mean-removed, windowed frame (samples outside the signal are zeros)
        lo = (k - 1) * step + 1 - half
        μ = zero(T); cnt = 0
        for i in 0:N-1
            j = lo + i
            if 1 ≤ j ≤ n
                μ += data[j]; cnt += 1
            end
        end
        μ = cnt > 0 ? μ / cnt : zero(T)
        for i in 0:N-1
            j = lo + i
            xw[i+1] = 1 ≤ j ≤ n ? (data[j] - μ) * w[i+1] : zero(T)
        end

        r0 = _lagprod(xw, 0)
        r0 > floatmin(T) || continue

        # best integer lag around the tracked period, then parabolic peak value
        best, rbest = k0, _nacf(xw, rw, r0, k0)
        for l in max(1, k0 - 2):min(kmax - 1, k0 + 2)
            l == k0 && continue
            v = _nacf(xw, rw, r0, l)
            if v > rbest
                best, rbest = l, v
            end
        end
        a, b, c = _nacf(xw, rw, r0, best - 1), rbest, _nacf(xw, rw, r0, best + 1)
        d = a - 2b + c
        r = d < 0 ? b - (a - c)^2 / (8d) : b

        r = clamp(r, T(1e-4), T(1 - 1e-4)) # the window correction can push r past 1
        out[k] = 10 * log10(r / (1 - r))
    end
    return out
end