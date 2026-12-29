# ---------------------------------------------------------------------------- #
#                                   setup                                      #
# ---------------------------------------------------------------------------- #
struct LinSpecSetup{T<:AbstractFloat} <: AbstractSetup{T}
    sr::Int
    freqrange::FreqRange
    spectrum::Base.Callable
    win_norm::Bool
end

# ---------------------------------------------------------------------------- #
#                          linear spectrogram struct                           #
# ---------------------------------------------------------------------------- #
"""
    LinSpec{T,S} <: AbstractSpectrogram{T}

A front-end spectrogram restricted to a frequency range, scaled to a
one-sided spectrum and optionally window-normalised (MATLAB's
`linearSpectrum`). `S` is the type of the front end it was built from.

# Fields
- `spec::Matrix{T}`: the scaled spectrogram, stored as `frames × bins`
- `freq::Vector{T}`: frequency of every kept bin in Hz,
  `length(freq) == size(spec, 2)`
- `parent::S`: the front end it was computed from (see [`get_parent`](@ref))
- `setup::LinSpecSetup`: sample rate, requested frequency range, spectrum type
  and window-normalisation flag

Build one with [`LinSpec(spec; freqrange, win_norm)`](@ref LinSpec(::AbstractSpectrogram)).
"""
struct LinSpec{T<:AbstractFloat,S<:AbstractSpectrogram{T}} <: AbstractSpectrogram{T}
    spec::Matrix{T}
    freq::Vector{T}
    setup::LinSpecSetup{T}
end

"""
    LinSpec(spec::AbstractSpectrogram; freqrange=(0, sr÷2), win_norm=false) -> LinSpec

Linear spectrum of a front end, reproducing MATLAB's `linearSpectrum`
feature. [`Stft`](@ref) is currently the only supported front end: a new one
needs `_freq_indices`, `_edge_bins` and `get_winnorm` methods.

The bins whose frequency lies in `freqrange` are kept, and every bin except
DC and Nyquist (the bins that have no negative-frequency twin) is doubled to
account for the energy of the negative frequencies. When `win_norm=true`, the
result is also divided by `sum(w)^2` (power) or `sum(w)` (magnitude), where
`w` is the analysis window.

The output is a new `frames × bins` matrix; the front end is not modified.

# Keyword Arguments
- `freqrange::FreqRange=(0, sr÷2)`: frequency range to keep, in Hz. The
  requested range is stored as is; [`get_freq`](@ref) gives the bins actually
  kept.
- `win_norm::Bool=false`: window normalisation (MATLAB `WindowNormalization`)

# Throws
`ArgumentError` if no bin lies inside `freqrange`.

# Examples
```julia
stft    = Stft(audio; winsize=512, winstep=256, type=Hamming)
linspec = LinSpec(stft; freqrange=(100, 8000), win_norm=true)
get_spec(linspec)   # frames × bins
get_freq(linspec)   # bin frequencies in Hz
```
"""
function LinSpec(
    s::AbstractSpectrogram{T};
    freqrange::FreqRange=(0, get_sr(s) >> 1),
    win_norm::Bool=false
) where {T<:AbstractFloat}
    idx = _freq_indices(s, freqrange)
    freq = Vector{T}(get_freq(s)[idx])
    spec = Matrix{T}(view(get_spec(s), :, idx))

    factor = win_norm ? get_winnorm(s) : one(T)
    edges = _edge_bins(s)
    @inbounds for (k, i) in enumerate(idx)
        g = i in edges ? factor : 2factor
        g == one(T) && continue
        @views spec[:, k] .*= g
    end

    setup = LinSpecSetup{T}(get_sr(s), freqrange, get_spectrum(s), win_norm)
    return LinSpec{T,typeof(s)}(spec, freq, setup)
end

# ---------------------------------------------------------------------------- #
#                                    methods                                   #
# ---------------------------------------------------------------------------- #
Base.eltype(::LinSpec{T,S}) where {T,S} = T

"""
    get_spec(s::LinSpec) -> Matrix

The linear spectrogram as stored, `frames × bins` (not a copy).
"""
get_spec(s::LinSpec) = s.spec

"""
    get_freq(s::LinSpec) -> Vector

Frequency of every kept bin in Hz, one per column of the spectrogram. It is
taken from the front end, so it inherits its rounding (see
[`get_freq(::Stft)`](@ref)).
"""
get_freq(s::LinSpec) = s.freq

"""
    get_setup(s::LinSpec) -> LinSpecSetup

Parameters used to compute the linear spectrum.
"""
get_setup(s::LinSpec) = s.setup

"""
    get_sr(s::LinSpec) -> Int

Sample rate in Hz.
"""
get_sr(s::LinSpec) = s.setup.sr

"""
    get_spectrum(s::LinSpec) -> Base.Callable

Spectrum type of the front end, [`power`](@ref) or [`magnitude`](@ref).
"""
get_spectrum(s::LinSpec) = s.setup.spectrum

"""
    get_freqrange(s::LinSpec) -> FreqRange

The frequency range requested at construction, in Hz.
"""
get_freqrange(s::LinSpec) = s.setup.freqrange

"""
    get_parent(s::LinSpec) -> AbstractSpectrogram

The front end the linear spectrum was computed from.
"""
get_parent(s::LinSpec) = s.parent

# ---------------------------------------------------------------------------- #
#                                     show                                     #
# ---------------------------------------------------------------------------- #
function Base.show(io::IO, s::LinSpec{T,S}) where {T,S}
    nframes, nfreqs = size(s.spec)
    lo, hi = extrema(get_freq(s))
    print(io, "LinSpec{$T,$(nameof(S))}($nframes frames × $nfreqs bins, ")
    print(io, "$(round(Int, lo))-$(round(Int, hi)) Hz, ")
    print(io, "sr=$(s.setup.sr) Hz, win_norm=$(s.setup.win_norm))")
end

function Base.show(io::IO, ::MIME"text/plain", s::LinSpec{T,S}) where {T,S}
    nframes, nfreqs = size(s.spec)
    lo, hi = extrema(get_freq(s))
    println(io, "LinSpec{$T,$(nameof(S))}")
    println(io, "  Dimensions:")
    println(io, "    Frames:          $nframes")
    println(io, "    Frequency bins:  $nfreqs")
    println(io, "  Configuration:")
    println(io, "    Sample rate:        $(s.setup.sr) Hz")
    println(io, "    Frequency range:    $(round(lo, digits=1)) - " *
        "$(round(hi, digits=1)) Hz")
    println(io, "    Spectrum type:      $(s.setup.spectrum)")
    print(io,   "    Window normalized:  $(s.setup.win_norm)")
end
