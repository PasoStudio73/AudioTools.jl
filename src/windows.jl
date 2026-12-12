# ---------------------------------------------------------------------------------------- #
#                                        windows                                           #
# ---------------------------------------------------------------------------------------- #
# Window types are singletons passed as a type (`Hanning`, not `Hanning()`), like the
# rectifier and DCT types; `make_window` dispatches on them through `window`.
# Shape parameters are type parameters: `Kaiser{8.0}`, `Gauss{3.0}`; the bare
# `Kaiser` and `Gauss` use the default.

"""
    Rect <: AbstractWindow

Rectangular window, all ones (`DSP.rect`).
"""
struct Rect <: AbstractWindow end

"""
    Hanning <: AbstractWindow

Hann window `0.5 - 0.5cos(2πk/(n-1))` (`DSP.hanning`).
"""
struct Hanning <: AbstractWindow end

"""
    Hamming <: AbstractWindow

Hamming window `0.54 - 0.46cos(2πk/(n-1))` (`DSP.hamming`).
"""
struct Hamming <: AbstractWindow end

"""
    Cosine <: AbstractWindow

Cosine (sine) window `sin(πk/(n-1))` (`DSP.cosine`).
"""
struct Cosine <: AbstractWindow end

"""
    Lanczos <: AbstractWindow

Lanczos window, a sinc lobe (`DSP.lanczos`).
"""
struct Lanczos <: AbstractWindow end

"""
    Triang <: AbstractWindow

Triangular window whose ends do not reach zero (`DSP.triang`, MATLAB `triang`).
See [`Bartlett`](@ref) for the one with zero ends.
"""
struct Triang <: AbstractWindow end

"""
    Bartlett <: AbstractWindow

Triangular window with zero ends (`DSP.bartlett`, MATLAB `bartlett`).
"""
struct Bartlett <: AbstractWindow end

"""
    BartlettHann <: AbstractWindow

Modified Bartlett-Hann window (`DSP.bartlett_hann`).
"""
struct BartlettHann <: AbstractWindow end

"""
    Blackman <: AbstractWindow

Blackman window `0.42 - 0.5cos(2πk/(n-1)) + 0.08cos(4πk/(n-1))` (`DSP.blackman`).
"""
struct Blackman <: AbstractWindow end

"""
    Povey <: AbstractWindow

Kaldi's default analysis window, a Hann window raised to the power 0.85:
`(0.5 - 0.5cos(2πk/(n-1)))^0.85`. Kaldi builds it symmetric, so use it with
`periodic=false` to match Kaldi.
"""
struct Povey <: AbstractWindow end

"""
    Point <: AbstractWindow

A single 1 at the centre sample, zeros elsewhere (audioFlux `POINT`). As an
[`auditory_fbank`](@ref) style it keeps only the bin nearest to each band centre.
"""
struct Point <: AbstractWindow end

"""
    Bohman <: AbstractWindow

Bohman window `(1 - |x|)cos(π|x|) + sin(π|x|)/π` for `x` in `-1:1`
(MATLAB `bohmanwin`, audioFlux `BOHMAN`). DSP.jl has no Bohman window.
"""
struct Bohman <: AbstractWindow end

"""
    Kaiser{β} <: AbstractWindow

Kaiser window with shape parameter `β` (`Kaiser` alone: audioFlux's default `β=5`).
`DSP.kaiser(n, α)` takes `α = β/π` instead.

```julia
make_window(Float32, Kaiser, 512, true)        # β = 5
make_window(Float32, Kaiser{8.0}, 512, true)   # β = 8
```
"""
struct Kaiser{β} <: AbstractWindow end

"""
    Gauss{α} <: AbstractWindow

Gaussian window `exp(-½ (α k / ((n-1)/2))²)` for `k = -(n-1)/2 … (n-1)/2`
(MATLAB `gausswin`; `Gauss` alone: audioFlux's default `α=2.5`). `α` is the
inverse of the standard deviation relative to the half-length, so a larger
`α` gives a narrower window.
"""
struct Gauss{α} <: AbstractWindow end

# ---------------------------------------------------------------------------------------- #
#                                       make_window                                        #
# ---------------------------------------------------------------------------------------- #
"""
    make_window(T::Type{<:AbstractFloat}, W::Type{<:AbstractWindow}, n::Int, periodic::Bool)
        -> Vector{T}

Analysis window `W` of `n` samples with element type `T`.

`W` is one of [`Rect`](@ref), [`Hanning`](@ref), [`Hamming`](@ref),
[`Cosine`](@ref), [`Lanczos`](@ref), [`Triang`](@ref), [`Bartlett`](@ref),
[`BartlettHann`](@ref), [`Blackman`](@ref), [`Povey`](@ref), [`Point`](@ref),
[`Bohman`](@ref), [`Kaiser`](@ref) or [`Gauss`](@ref).

With `periodic=true` the window is periodic (DFT-even), MATLAB's `"periodic"`: the
symmetric window of length `n + 1` without its last sample. This is the usual choice
for spectral analysis (STFT): a periodic Hann window, for example, sums to a constant
over frames overlapping by half. With `periodic=false` it is the symmetric window of
length `n`, as used for filter design and by Kaldi (`Povey`).

# Examples
```julia
w = make_window(Float32, Hanning, 512, true)      # periodic Hann, 512 samples
w = make_window(Float64, Povey, 400, false)       # Kaldi's window, symmetric
w = make_window(Float32, Kaiser{8.0}, 512, true)  # Kaiser with β = 8
```
"""
function make_window(
    ::Type{T},
    W::Type{<:AbstractWindow},
    n::Int,
    periodic::Bool
) where {T<:AbstractFloat}
    n > 0 || throw(ArgumentError("window length must be positive, got $n"))
    w = periodic ? window(W, n + 1)[1:n] : window(W, n)
    return Vector{T}(w)
end

# ---------------------------------------------------------------------------------------- #
#                                     window functions                                     #
# ---------------------------------------------------------------------------------------- #
# window(W, n) -> Vector{Float64}: the symmetric window W of length n

# from DSP.jl
@inline window(::Type{Rect}, n::Int) = DSP.rect(n)
@inline window(::Type{Hanning}, n::Int) = DSP.hanning(n)
@inline window(::Type{Hamming}, n::Int) = DSP.hamming(n)
@inline window(::Type{Cosine}, n::Int) = DSP.cosine(n)
@inline window(::Type{Lanczos}, n::Int) = DSP.lanczos(n)
@inline window(::Type{Triang}, n::Int) = DSP.triang(n)
@inline window(::Type{Bartlett}, n::Int) = DSP.bartlett(n)
@inline window(::Type{BartlettHann}, n::Int) = DSP.bartlett_hann(n)
@inline window(::Type{Blackman}, n::Int) = DSP.blackman(n)

# Kaldi's povey; n == 1 would give 0/0
window(::Type{Povey}, n::Int) =
    n == 1 ? [1.0] : [(0.5 - 0.5 * cospi(2k / (n - 1)))^0.85 for k in 0:n-1]

# The point, bohman, kaiser and gauss windows follow audioFlux's
# dsp/flux_window.c (MIT licence, Copyright (c) 2023 libAudioFlux).
window(::Type{Point}, n::Int) = [i == (n + 1) ÷ 2 ? 1.0 : 0.0 for i in 1:n]

function window(::Type{Bohman}, n::Int)
    n == 1 && return [1.0]
    x = LinRange(-1.0, 1.0, n)
    return [(1 - abs(v)) * cospi(abs(v)) + sinpi(abs(v)) / π for v in x]
end

# bare `Kaiser` / `Gauss`: audioFlux's default shape parameter
@inline window(::Type{Kaiser}, n::Int) = window(Kaiser{5.0}, n)
# DSP takes α = β/π
@inline window(::Type{Kaiser{β}}, n::Int) where {β} = DSP.kaiser(n, β / π)

@inline window(::Type{Gauss}, n::Int) = window(Gauss{2.5}, n)
# DSP's σ is the standard deviation relative to the length: σ = 1/(2α)
@inline window(::Type{Gauss{α}}, n::Int) where {α} = DSP.gaussian(n, 1 / (2α))
