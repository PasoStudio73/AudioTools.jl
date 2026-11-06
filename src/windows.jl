# ---------------------------------------------------------------------------------------- #
#                                         windows                                          #
# ---------------------------------------------------------------------------------------- #
# The bohman, kaiser and gauss windows follow audioFlux's
# dsp/flux_window.c (MIT licence, Copyright (c) 2023 libAudioFlux).
"""
    povey(n::Int) -> Vector{Float64}

Kaldi's default analysis window, a Hann window raised to the power 0.85:
`(0.5 - 0.5cos(2πk/(n-1)))^0.85`. It is symmetric, like Kaldi builds it.
"""
povey(n::Int) = [(0.5 - 0.5 * cospi(2k / (n - 1)))^0.85 for k in 0:n-1]

"""
    triangular

Default filter style of [`auditory_fbank`](@ref): a triangle rising from the
previous centre to the band centre and falling to the next one (audioFlux
`SLANEY` style, MATLAB's `designAuditoryFilterBank`).
"""
triangular(n::Int) = bartlett(n)

"""
    etsi

Filter style of audioFlux's `ETSI`: a triangle on the grid bins nearest to
the band edges, `(j − left)/(centre − left)` rising and
`(right − j)/(right − centre)` falling. It is not the ETSI ES 201 108
filterbank (that one, with its `+1` offsets, is [`etsi_fbank`](@ref)).
"""
etsi(n::Int) = triang(n)

"""
    point

Filter style keeping only the bin nearest to each band centre (audioFlux
`POINT`). Pass as `style=point`.
"""
point(n::Int) = [i == (n + 1) ÷ 2 ? 1.0 : 0.0 for i in 1:n]

"""
    bohman(n)

Bohman window of length `n` (symmetric), also an [`auditory_fbank`](@ref)
filter style (`style=bohman`).
"""
function bohman(n::Int)
    n == 1 && return [1.0]
    x = LinRange(-1.0, 1.0, n)
    return [(1 - abs(v)) * cospi(abs(v)) + sinpi(abs(v)) / π for v in x]
end

"""
    kaiser(n; β=5)

Kaiser window of length `n` with shape parameter `β` (audioFlux's default
`β=5`), symmetric; also a filter style (`style=kaiser`). `DSP.kaiser(n, α)`
takes `α = β/π` instead.
"""
kaiser(n::Int; β::Real=5) = DSP.kaiser(n, β / π)

"""
    gauss(n; α=2.5)

Gaussian window `exp(-½ (α k / ((n-1)/2))²)` for `k = -(n-1)/2 … (n-1)/2`
(MATLAB `gausswin`, audioFlux's default `α=2.5`); also a filter style
(`style=gauss`).
"""
gauss(n::Int; α::Real=2.5) = n == 1 ? [1.0] :
    [exp(-0.5 * (α * (k - (n - 1) / 2) / ((n - 1) / 2))^2) for k in 0:n-1]

# availables window functions from package DSP, plus povey and the audioFlux ones
const AVAIL_WINDOWS = (
    rect, hanning, hamming, cosine, lanczos, triang, bartlett, bartlett_hann,
    blackman, povey, bohman, kaiser, gauss, point, triangular, etsi
)

"""
    make_window(T::Type{<:AbstractFloat}, type, n::Int, periodic::Bool) -> Vector{T}

Analysis window of `n` samples with element type `T`.

`type` is the window function, one of `rect`, `hanning`, `hamming`, `cosine`,
`lanczos`, `triang`, `bartlett`, `bartlett_hann`, `blackman` (from DSP.jl),
[`povey`](@ref), [`bohman`](@ref), [`kaiser`](@ref), [`gauss`](@ref),
[`point`](@ref), [`triangular`](@ref) and [`etsi`](@ref). Windows with a shape
parameter use their default (`kaiser`: `β=5`, `gauss`: `α=2.5`).

With `periodic=true` the window is periodic (DFT-even), MATLAB's `"periodic"`: the
symmetric window of length `n + 1` without its last sample. This is the usual choice
for spectral analysis (STFT): a periodic Hann window, for example, sums to a constant
over frames overlapping by half. With
`periodic=false` it is the symmetric window of length `n`, as used for filter design
and by Kaldi (`povey`).

Throws an `ArgumentError` if `type` is not one of the windows above.

# Examples
```julia
w = make_window(Float32, hanning, 512, true)   # periodic Hann, 512 samples
w = make_window(Float64, povey, 400, false)    # Kaldi's window, symmetric
```
"""
function make_window(
    ::Type{T},
    type::Base.Callable,
    n::Int,
    periodic::Bool
) where {T<:AbstractFloat}
    in(type, AVAIL_WINDOWS) || throw(ArgumentError(
        "Window type $(type) not supported. Available windows: $(AVAIL_WINDOWS)"))
    w = periodic ? type(n + 1)[1:n] : type(n)
    return Vector{T}(w)
end
