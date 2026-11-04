# ---------------------------------------------------------------------------------------- #
#                                          info                                            #
# ---------------------------------------------------------------------------------------- #
struct StftSetup{T<:AbstractFloat} <: AbstractSetup
    sr::Int
    nfft::Int
    winsize::Int
    winstep::Int
    overlap::Int
    spectrum::Base.Callable
    window::Vector{T}
    offset::Int
end

# ---------------------------------------------------------------------------------------- #
#                                       stft struct                                        #
# ---------------------------------------------------------------------------------------- #
"""
    Stft{T,R} <: AbstractSpectrogram{T}

Short-time Fourier transform of a [`Frames`](@ref) object: a one-sided
`power` or `magnitude` spectrogram stored as `bins × frames`, its frequency
axis (`sr/nfft` apart) and an `info` record (sample rate, `nfft`, window,
hop). It is the default time-frequency front end of the pipeline; see
[`Cwt`](@ref) for the wavelet alternative.

Build one with [`Stft(frames; nfft, spectrum)`](@ref Stft(::Frames)) or
[`Stft(audio; kwargs...)`](@ref Stft(::AudioFile)).

`R` is the concrete type of the frequency range, which depends on `T`
(`Float64` ranges keep a twice-precision step), so that `get_freq` is
type-stable; write `Stft{T}` to match any of them.
"""
struct Stft{T<:AbstractFloat,R<:StepRangeLen{Int}} <: AbstractSpectrogram{T}
    spec::Matrix{T}
    freq::R
    frames::Frames{T}
    info::StftSetup{T}
end

# ---------------------------------------------------------------------------------------- #
#                                         get stft                                         #
# ---------------------------------------------------------------------------------------- #
"""
    Stft(frames::Frames; nfft=get_winsize(frames), spectrum=power) -> Stft

Compute the short-time Fourier transform of pre-computed frames.

Every frame is multiplied by the analysis window, zero-padded to `nfft` when
`nfft > winsize`, transformed with a pre-planned real FFT and reduced to a
one-sided `power` (`|X|²`) or `magnitude` (`|X|`) spectrum. The work streams
through the frames with one buffer per thread, so memory is the output matrix
plus a few `nfft`-length buffers.

# Keyword Arguments
- `nfft::Int`: FFT size, must be `≥ winsize` (default: `winsize`). Zero
  padding interpolates the spectrum; frequency spacing is `sr / nfft`.
- `spectrum::Base.Callable`: `power` (default) or `magnitude`

# Throws
`ArgumentError` if `nfft < winsize` or the frames do not overlap.

# Examples
```julia
frames = Frames(audio; winsize=512, winstep=256, type=hamming)
stft   = Stft(frames)                       # 257 × nframes power spectrogram
stft   = Stft(frames; nfft=1024)            # finer frequency grid
stft   = Stft(frames; spectrum=magnitude)
```

See also [`Frames`](@ref), [`power`](@ref), [`magnitude`](@ref), [`Cwt`](@ref).
"""
function Stft(
    frames::Frames{T};
    nfft::Int=get_winsize(frames),
    spectrum::Base.Callable=power,
) where {T<:AbstractFloat}
    sr = get_sr(frames)
    winsize = get_winsize(frames)
    overlap = get_overlap(frames)

    nfft < winsize && throw(ArgumentError("nfft must be ≥ window length. " *
        "Got nfft = $nfft, window length = $winsize"))
    spectrum in (power, magnitude) || throw(ArgumentError("spectrum must be `power` " *
        "or `magnitude`, got $spectrum"))

    spec = Matrix{T}(undef, length(frames), _onesided_length(nfft))
    _stft!(spec, frames, nfft, spectrum, get_window(frames))

    freq = (0:size(spec, 1)-1) .* round(Int, sr / nfft)
    info = StftSetup{T}(
        sr,
        nfft,
        winsize,
        get_step(frames),
        overlap,
        spectrum,
        get_window(frames),
        get_offset(frames)
    )

    return Stft{T,typeof(freq)}(spec, freq, frames, info)
end

"""
    Stft(audio::AudioFile; kwargs...) -> Stft
    Stft(x::Vector, sr::Int; kwargs...) -> Stft

Frame the signal and compute its STFT in one call. Framing keywords
(`winsize`, `winstep`, `type`, `periodic`, `center`, `pad_mode`, `preemph`,
`dc_removal`) go to [`Frames`](@ref); `nfft` and `spectrum` go to
[`Stft(::Frames)`](@ref).

```julia
stft = Stft(audio; winsize=1024, winstep=512, type=hamming, nfft=2048, spectrum=magnitude)
```
"""
function Stft(
    data::Vector{T},
    sr::Int;
    type::Base.Callable=hanning,
    winsize::Int=sr ≤ 8000 ? 256 : 512,
    winstep::Int=winsize ÷ 2,
    norm::Bool=false,
    periodic::Bool=true,
    center::Bool=false,
    pad_mode::Symbol=:constant,
    pad_end::Bool=false,
    preemph::Real=0.0,
    dc_removal::Bool=false,
    kwargs...
) where {T<:AbstractFloat}
    frames = Frames(
        data,
        sr;
        type,
        winsize,
        winstep,
        norm,
        periodic,
        center,
        pad_mode,
        pad_end,
        preemph,
        dc_removal
    )
    return Stft(frames; kwargs...)
end

Stft(a::AudioFile; kwargs...) = Stft(get_data(a), get_sr(a); kwargs...)

# ---------------------------------------------------------------------------------------- #
#                                         methods                                          #
# ---------------------------------------------------------------------------------------- #
Base.eltype(::Stft{T,R}) where {T<:AbstractFloat,R<:StepRangeLen{Int}} = T

"""
    get_data(s::Stft) -> Matrix

The spectrogram as stored: `bins × frames` (same as [`get_spec`](@ref)).
"""
@inline get_spec(s::Stft{T,R}) where {T<:AbstractFloat,R<:StepRangeLen{Int}} = s.spec

"""
    get_freq(s::Stft) -> AbstractRange

Bin centre frequencies in Hz, `0:sr/nfft:sr/2`.
"""
@inline get_freq(s::Stft{T,R}) where {T<:AbstractFloat,R<:StepRangeLen{Int}} = s.freq

"""
    get_setup(s::Stft) -> StftSetup

Parameters used to compute the STFT.
"""
@inline get_setup(s::Stft{T,R}) where {T<:AbstractFloat,R<:StepRangeLen{Int}} = s.info

"""
    get_sr(s::Stft) -> Int

Sample rate in Hz.
"""
@inline get_sr(s::Stft{T,R}) where {T<:AbstractFloat,R<:StepRangeLen{Int}} = s.info.sr

"""
    get_nfft(s::Stft) -> Int

FFT size. The one-sided spectrum has `nfft ÷ 2 + 1` bins.
"""
@inline get_nfft(s::Stft{T,R}) where {T<:AbstractFloat,R<:StepRangeLen{Int}} = s.info.nfft

"""
    get_spectrum(s::Stft) -> Function

`power` or `magnitude`.
"""
@inline get_spectrum(s::Stft{T,R}) where {T<:AbstractFloat,R<:StepRangeLen{Int}} =
    s.info.spectrum
@inline get_winsize(s::Stft{T,R}) where {T<:AbstractFloat,R<:StepRangeLen{Int}} =
    s.info.winsize
@inline get_winstep(s::Stft{T,R}) where {T<:AbstractFloat,R<:StepRangeLen{Int}} =
    s.info.winstep
@inline get_overlap(s::Stft{T,R}) where {T<:AbstractFloat,R<:StepRangeLen{Int}} =
    s.info.overlap
@inline get_offset(s::Stft{T,R}) where {T<:AbstractFloat,R<:StepRangeLen{Int}} =
    s.info.offset

"""
    get_window(s::Stft) -> Vector

The time-domain analysis window.
"""
@inline get_window(s::Stft{T,R}) where {T<:AbstractFloat,R<:StepRangeLen{Int}} =
    s.info.window

"""
    get_frames(s::Stft) -> Frames

The frames the transform was computed from.
"""
@inline get_frames(s::Stft{T,R}) where {T<:AbstractFloat,R<:StepRangeLen{Int}} = s.frames

@inline get_energy(s::Stft{T,R}) where {T<:AbstractFloat,R<:StepRangeLen{Int}} =
    get_energy(s.frames)

# exact bin arithmetic for the FFT grid (MATLAB parity)
function _freq_indices(
    stft::Stft{T,R},
    freqrange::FreqRange
) where {T<:AbstractFloat,R<:StepRangeLen{Int}}
    nfft, sr = get_nfft(stft), get_sr(stft)
    bin_low = cld(get_low(freqrange) * nfft, sr) + 1
    bin_high = fld(get_hi(freqrange) * nfft, sr) + 1
    bin_high = min(bin_high, get_nbins(stft))
    bin_low ≤ bin_high ||
        throw(ArgumentError("No frequency bins inside freqrange = $freqrange."))
    return bin_low:bin_high
end

# ---------------------------------------------------------------------------------------- #
#                                           show                                           #
# ---------------------------------------------------------------------------------------- #
function Base.show(io::IO, s::Stft{T,R}) where {T<:AbstractFloat,R<:StepRangeLen{Int}}
    nfreqs, nframes = size(get_data(s))
    print(io, "Stft{$T}($nframes frames × $nfreqs bins, sr=$(s.info.sr) Hz, " *
        "spectrum=$(s.info.spectrum))")
end

function Base.show(
    io::IO,
    ::MIME"text/plain",
    s::Stft{T,R}
) where {T<:AbstractFloat,R<:StepRangeLen{Int}}
    nfreqs, nframes = size(get_spec(s))
    println(io, "Stft{$T}")
    println(io, "    Sample rate:     $(s.info.sr) Hz")
    println(io, "    Frames:          $nframes")
    println(io, "    Bins:            $nfreqs")
    println(io, "    FFT size:        $(s.info.nfft)")
    println(io, "    Window size:     $(s.info.winsize) samples")
    println(io, "    Hop size:        $(s.info.winstep) samples")
    println(io, "    Overlap:         $(s.info.overlap) samples")
    print(io,   "    Spectrum type:   $(s.info.spectrum)")
end

# ---------------------------------------------------------------------------------------- #
#                                 spectrum normalizations                                  #
# ---------------------------------------------------------------------------------------- #
"""
    power(f)

Power spectrum of complex FFT values: `|X(f)|²`. Works on scalars and arrays.
"""
power(f::Complex{T}) where{T<:AbstractFloat} = abs2.(f)

"""
    magnitude(f)

Magnitude spectrum of complex FFT values: `|X(f)|`. Works on scalars and arrays.
"""
magnitude(f::Complex{T}) where{T<:AbstractFloat} = abs.(f)

# ---------------------------------------------------------------------------------------- #
#                                        utilities                                         #
# ---------------------------------------------------------------------------------------- #
_onesided_length(nfft::Int) = nfft ÷ 2 + 1

# partition 1:n into at most nthreads contiguous chunks
function _chunks(n::Int)
    nt = max(1, min(Threads.nthreads(), n))
    return collect(Iterators.partition(1:n, cld(n, nt)))
end

# stream the windowed frames through a pre-planned real FFT, one frame at a
# time, writing `spectrum(X)` straight into the output columns. `w` is the
# analysis window (the frames' own by default; reassignment passes the
# derivative and time-weighted windows); `spectrum=identity` with a complex
# `spec` gives the complex STFT.
function _stft!(
    spec::Matrix{T},
    frames::Frames{T},
    nfft::Int,
    spectrum::Base.Callable,
    win::Vector{T}
) where {T<:AbstractFloat}
    n  = size(spec, 1)
    n == 0 && return spec
    nwin = length(win)

    plan = plan_rfft(zeros(T, nfft))

    Threads.@threads for chunk in _chunks(n)
        buf = zeros(T, nfft)
        out = Vector{Complex{T}}(undef, _onesided_length(nfft))
        raw = view(buf, 1:nwin)
        for j in chunk
            frame!(raw, frames, j)
            @inbounds @simd for k in 1:nwin
                buf[k] *= win[k]
            end
            mul!(out, plan, buf)
            @inbounds for k in eachindex(out)
                spec[j, k] = spectrum(out[k])
            end
        end
    end

    return spec
end

