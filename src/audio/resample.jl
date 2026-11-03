# ---------------------------------------------------------------------------------------- #
#                                        structs                                           #
# ---------------------------------------------------------------------------------------- #
abstract type AbstractResampleType end

struct Polyphase <: AbstractResampleType end
struct Sinc <: AbstractResampleType end

# ---------------------------------------------------------------------------------------- #
#                                 windowed sinc resampling                                 #
# ---------------------------------------------------------------------------------------- #
# Implementation the windowed sinc resampling algorithm as presented by
# Smith, J.O. Digital Audio Resampling Home Page
# http://www-ccrma.stanford.edu/~jos/resample/, 2020.

function _nout(ratio::T, n::Int) where {T<:AbstractFloat}
    len = ceil(Int, n / ratio)
    # Make the count consistent with the floating-point times actually used.
    while len > 0 && (len - 1) * ratio ≥ n
        len -= 1
    end
    while len * ratio < n
        len += 1
    end
    return len
end

function _position(ratio::T, m::Int) where {T<:AbstractFloat}
    t = m * ratio
    ip = unsafe_trunc(Int, t)
    return ip, t - ip
end

# Modified Bessel function of the first kind, order zero, evaluated by its power
# series `Σ ((x/2)^2)^k / (k!)^2`. Converges quickly for the arguments used by
# Kaiser windows (`|x|` up to a few tens). Internal helper.
function _besseli0(data::T) where {T<:AbstractFloat}
    q = (data / 2)^2
    term = one(T)
    acc = one(T)
    k = 0
    while term > eps(acc)
        k += 1
        term *= q / (k * k)
        acc += term
    end
    return acc
end

# Filter value at fractional table position `idx ≥ 0`, by linear interpolation.
 @inline function _tap(h::Vector{T}, hd::Vector{T}, idx::T) where {T<:AbstractFloat}
    j = unsafe_trunc(Int, idx) # idx ≥ 0, so truncation == floor
    @inbounds return h[j+1] + (idx - j) * hd[j+1]
end

# One output sample. `ip` is the 0-based index of the input sample at or left of
# the output time, `frac` the fractional offset from it, `step` the table
# increment per input sample, `last` the last valid (0-based) table position.
 @inline function _output_sample(
    data::Vector{T},
    h::Vector{T},
    hd::Vector{T},
    ip::Int,
    frac::T,
    step::T,
    last::Int
) where {T<:AbstractFloat}
    n = length(data)
    o = firstindex(data)
    acc = zero(T)

    # Left wing: data[ip], data[ip-1], … (0-based) at distances frac, frac+1, …
    off = step * frac
    cnt = min(ip, unsafe_trunc(Int, (last - off) / step))
    @inbounds for i in 0:cnt
        acc += data[o+ip-i] * _tap(h, hd, off + step * i)
    end

    # Right wing: data[ip+1], data[ip+2], … at distances 1-frac, 2-frac, …
    off = step * (1 - frac)
    cnt = min(n - ip - 2, unsafe_trunc(Int, (last - off) / step))
    @inbounds for i in 0:cnt
        acc += T(data[o+ip+1+i]) * _tap(h, hd, off + step * i)
    end

    return acc
end

# Right wing of a symmetric, Kaiser-windowed sinc lowpass filter, tabulated for
# table-lookup resampling.

# - `nzeros`: number of zero crossings of the sinc on each side of the center.
#   The filter spans `2*nzeros` input samples (more when downsampling). Larger
#   values give a steeper transition band at a proportional CPU cost.
# - `samples_per_crossing`: table resolution, i.e. entries per unit of input
#   time. Larger values reduce the error of the linear interpolation between
#   table entries.
# - `beta`: Kaiser window shape parameter; higher values trade transition width
#   for stop-band attenuation.

# Fields:
# - `h`: filter wing, `h[k+1] = sinc(k / samples_per_crossing) * w(k)` for
#   `k = 0:nzeros*samples_per_crossing`, so `h[1] == 1` and `h` is exactly zero at
#   every multiple of `samples_per_crossing`.
# - `hdiff`: forward differences `h[k+1] - h[k]`, with a trailing `0`, used for
#   linear interpolation between table entries.
function _sinc_table(
    nzeros::Int,
    samples_per_crossing::Int,
    beta::Real,
    T::Type=Float32
)
    n = nzeros * samples_per_crossing
    β = T(beta)
    i0β = _besseli0(β)

    h = Vector{T}(undef, n + 1)
    @inbounds for k in 0:n
        u = T(k / n) # _position in the window, 0 … 1
        w = _besseli0(β * sqrt(1 - u * u)) / i0β # Kaiser window (right half)
        h[k+1] = sinc(k / samples_per_crossing) * w
    end

    hdiff = similar(h)
    @inbounds for k in 1:n
        hdiff[k] = h[k+1] - h[k]
    end
    hdiff[end] = zero(T)

    return h, hdiff
end

function _sinc_resample(
    data::Vector{T},
    ratio::T;
    nzeros::Int=13,
    samples_per_crossing::Int=128,
    beta::Real=10.0
) where {T<:AbstractFloat}
    # check arguments
    (isfinite(ratio) && ratio > 0) ||
        throw(ArgumentError("resampling ratio must be finite and > 0, got $ratio"))
        nzeros ≥ 1 || throw(ArgumentError("nzeros must be ≥ 1, got $nzeros"))
    samples_per_crossing ≥ 1 ||
        throw(ArgumentError("samples_per_crossing must be ≥ 1, got $samples_per_crossing"))
    beta ≥ 0 || throw(ArgumentError("beta must be ≥ 0, got $beta"))

    clock = one(T) / ratio
    resampled_length = _nout(clock, length(data))
    resampled_length == 0 && return T[]

    y = Vector{T}(undef, resampled_length)

    scale = min(one(T), ratio) # gain/cutoff scaling when downsampling
    step = samples_per_crossing * scale # table entries per input sample
    h, hd = _sinc_table(nzeros, samples_per_crossing, beta, T)
    last = length(h) - 1

    oy = firstindex(y) - 1
    @inbounds for m in 0:resampled_length-1
        ip, frac = _position(clock, m)
        y[oy+m+1] = _output_sample(data, h, hd, ip, frac, step, last) * scale
    end

    return y
end

# ---------------------------------------------------------------------------------------- #
#                                         resample                                         #
# ---------------------------------------------------------------------------------------- #
function resample(
    ::Type{Polyphase},
    data::Vector{T},
    sr::Int,
    new_sr::Int;
    kwargs...
) where {T<:AbstractFloat}
    isempty(kwargs) || throw(ArgumentError("quality, nzeros, rolloff, " *
        "window and beta only apply to method=Sinc"))
    convert(Vector{T}, DSP.resample(data, Rational(new_sr, sr); dims=1))::Vector{T}
end

function resample(
    ::Type{Sinc},
    data::Vector{T},
    sr::Int,
    new_sr::Int;
    kwargs...
) where {T<:AbstractFloat}
    ratio = T(new_sr / sr)
    _sinc_resample(data, ratio; kwargs...)
end

resample(method, ::Vector{<:AbstractFloat}, ::Int, ::Int; kwargs...) =
    throw(ArgumentError("unknown resample method $method; use Polyphase or Sinc"))

"""
    resample(x::Vector, sr, new_sr; method=Polyphase, nzeros=13,
             samples_per_crossing=128, beta=10.0) -> Vector

Resample a mono signal from `sr` to `new_sr` Hz. The element type is kept;
when `sr == new_sr` the input vector is returned unchanged (no copy).

# Methods
- `method=Polyphase` (default): polyphase FIR filtering with the exact
  rational ratio `new_sr // sr` (DSP.jl `resample`). No further keywords
  apply.
- `method=Sinc`: band-limited windowed-sinc interpolation by table lookup
  (Smith, *Digital Audio Resampling Home Page*). A Kaiser-windowed sinc
  lowpass is tabulated once and evaluated with linear interpolation between
  entries; when downsampling, the cutoff and gain are scaled by the ratio.

# Keywords (`method=:sinc` only)
- `nzeros=13`: zero crossings of the sinc on each side of the center. The
  filter spans `2*nzeros` input samples (more when downsampling); larger
  values give a steeper transition band at a proportional CPU cost.
- `samples_per_crossing=128`: filter-table entries per unit of input time;
  larger values reduce the linear-interpolation error.
- `beta=10.0`: Kaiser window shape parameter; higher values trade transition
  width for stop-band attenuation.

The output has approximately `n * new_sr / sr` samples.

# Throws
- `ArgumentError` if a sample rate is not positive, if a `Sinc` keyword is
  out of range, if `Sinc` keywords are passed with `method=:polyphase`, or
  if `method` is unknown.

# Examples
```julia
y = resample(x, 44100, 16000) # polyphase (default)
y = resample(x, 8000, 48000; method=Sinc) # windowed sinc
y = resample(x, 8000, 48000; method=Sinc, nzeros=32, beta=14.77)
```
"""
function resample(
    data::Vector{T},
    sr::Int,
    new_sr::Int;
    method=Polyphase,
    kwargs...
) where {T<:AbstractFloat}
    sr == new_sr && return data
    sr > 0 && new_sr > 0 ||
        throw(ArgumentError("sample rates must be positive, got $sr and $new_sr"))

    resample(method, data, sr, new_sr; kwargs...)
end