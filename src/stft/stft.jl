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

Short-time Fourier transform of a [`Frames`](@ref) object. It is the
time-frequency front end of the pipeline.

# Fields
- `spec::Matrix{T}`: one-sided `power` or `magnitude` spectrogram, stored as
  `frames × bins` (one frame per row, `nfft ÷ 2 + 1` bins per column)
- `freq::R`: centre frequency of every bin in Hz, `length(freq) == size(spec, 2)`
- `frames::Frames{T}`: the frames the transform was computed from (this keeps
  the source signal alive)
- `info::StftSetup{T}`: sample rate, `nfft`, window size, hop, overlap,
  spectrum type, analysis window and time offset

Build one with [`Stft(frames; nfft, spectrum)`](@ref Stft(::Frames)) or
[`Stft(audio; kwargs...)`](@ref Stft(::AudioFile)).

`R` is the concrete type of the integer frequency range, kept as a type
parameter so that [`get_freq`](@ref) is type-stable; write `Stft{T}` to match
any of them.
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
one-sided `power` (`|X|²`) or `magnitude` (`|X|`) spectrum. The result is a
`nframes × (nfft ÷ 2 + 1)` matrix.

Frames are streamed, never materialised: the work is split across
`Threads.nthreads()` chunks, each with its own `nfft`-length real buffer and
`nfft ÷ 2 + 1` complex buffer. Apart from the output matrix, memory is one
FFT plan plus those per-thread buffers.

# Keyword Arguments
- `nfft::Int`: FFT size, must be `≥ winsize` (default: `winsize`). Zero
  padding interpolates the spectrum; bin spacing is `sr / nfft`.
- `spectrum::Base.Callable`: [`power`](@ref) (default) or [`magnitude`](@ref)

# Throws
`ArgumentError` if `nfft < winsize` or `spectrum` is not `power`/`magnitude`.

# Examples
```julia
frames = Frames(audio; winsize=512, winstep=256, type=hamming)
stft   = Stft(frames)                       # nframes × 257 power spectrogram
stft   = Stft(frames; nfft=1024)            # nframes × 513, finer frequency grid
stft   = Stft(frames; spectrum=magnitude)
```

See also [`Frames`](@ref), [`power`](@ref), [`magnitude`](@ref), [`LinSpec`](@ref).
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

    freq = (0:size(spec, 2)-1) .* round(Int, sr / nfft)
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

# keyword names that belong to `Frames`, wrapped in a `Val` so that the names
# live in the type and the split below is inferable however it is called
const FRAMES_KWARGS = Val((
    :type, :winsize, :winstep, :norm, :periodic, :center,
    :pad_mode, :pad_end, :preemph, :dc_removal
))

# split a NamedTuple into (keys in `names`, everything else)
@inline function _split_kwargs(::Val{names}, kw::NamedTuple) where {names}
    other = Base.structdiff(kw, NamedTuple{names})
    return Base.structdiff(kw, other), other
end

"""
    Stft(audio::AudioFile; kwargs...) -> Stft
    Stft(x::Vector, sr::Int; kwargs...) -> Stft

Frame the signal and compute its STFT in one call, equivalent to
`Stft(Frames(x, sr; framing...); nfft, spectrum)`.

Framing keywords go to [`Frames`](@ref), with the same defaults: `type`,
`winsize`, `winstep`, `norm`, `periodic`, `center`, `pad_mode`, `pad_end`,
`preemph`, `dc_removal`. Any other keyword (`nfft`, `spectrum`) is forwarded
to [`Stft(::Frames)`](@ref).

```julia
stft = Stft(audio; winsize=1024, winstep=512, type=hamming, nfft=2048, spectrum=magnitude)
```
"""
function Stft(data::Vector{T}, sr::Int; kwargs...) where {T<:AbstractFloat}
    frames_kw, stft_kw = _split_kwargs(FRAMES_KWARGS, NamedTuple(kwargs))
    return Stft(Frames(data, sr; frames_kw...); stft_kw...)
end

Stft(a::AudioFile; kwargs...) = Stft(get_data(a), get_sr(a); kwargs...)

# ---------------------------------------------------------------------------------------- #
#                                         methods                                          #
# ---------------------------------------------------------------------------------------- #
Base.eltype(::Stft{T,R}) where {T<:AbstractFloat,R<:StepRangeLen{Int}} = T

"""
    get_spec(s::Stft) -> Matrix

The spectrogram as stored, `frames × bins` (not a copy).
"""
@inline get_spec(s::Stft{T,R}) where {T<:AbstractFloat,R<:StepRangeLen{Int}} = s.spec

"""
    get_freq(s::Stft) -> StepRangeLen{Int}

Centre frequency of every bin in Hz, one per column of the spectrogram:
`(0:nfft÷2) .* round(Int, sr / nfft)`. The step is rounded to whole Hz, so
when `sr / nfft` is not an integer the axis drifts from the exact bin
frequencies (`8000 / 512 = 15.625` gives a step of 16 Hz).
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
@inline get_window(s::Stft{T,R}) where {T<:AbstractFloat,R<:StepRangeLen{Int}} =
    s.info.window
@inline get_frames(s::Stft{T,R}) where {T<:AbstractFloat,R<:StepRangeLen{Int}} = s.frames

@inline get_energy(s::Stft{T,R}) where {T<:AbstractFloat,R<:StepRangeLen{Int}} =
    get_energy(s.frames)

# Scalar window-normalisation factor used when a filterbank stage is built with
# `win_norm=true`. For a windowed front end it is `1 / sum(w)^2` for a power
# spectrum and `1 / sum(w)` for a magnitude spectrum (MATLAB's
# `WindowNormalization`). A front end without a window returns `1`, which makes
# `win_norm` a safe no-op.
function get_winnorm(s::Stft{T,R}) where {T<:AbstractFloat,R<:StepRangeLen{Int}}
    win = get_window(s)
    isnothing(win) && return one(T)
    return get_spectrum(s) === magnitude ? winmagnitude(one(T), win) : winpower(one(T), win)
end

# exact bin arithmetic for the FFT grid (MATLAB parity)
function _freq_indices(
    stft::Stft{T,R},
    freqrange::FreqRange
) where {T<:AbstractFloat,R<:StepRangeLen{Int}}
    nfft, sr = get_nfft(stft), get_sr(stft)
    bin_low = cld(get_low(freqrange) * nfft, sr) + 1
    bin_high = fld(get_hi(freqrange) * nfft, sr) + 1
    bin_high = min(bin_high, size(get_spec(stft), 2))
    bin_low ≤ bin_high ||
        throw(ArgumentError("No frequency bins inside freqrange = $freqrange."))
    return bin_low:bin_high
end

# indices of the one-sided bins that have no negative-frequency twin: DC, and
# Nyquist when nfft is even. Decided on the bin index, not on `get_freq`, whose
# step is rounded to whole Hz.
function _edge_bins(stft::Stft{T,R}) where {T<:AbstractFloat,R<:StepRangeLen{Int}}
    nfft = get_nfft(stft)
    return iseven(nfft) ? (1, _onesided_length(nfft)) : (1,)
end

# ---------------------------------------------------------------------------------------- #
#                                           show                                           #
# ---------------------------------------------------------------------------------------- #
function Base.show(io::IO, s::Stft{T,R}) where {T<:AbstractFloat,R<:StepRangeLen{Int}}
    nframes, nfreqs = size(get_spec(s))
    print(io, "Stft{$T}($nframes frames × $nfreqs bins, sr=$(s.info.sr) Hz, " *
        "spectrum=$(s.info.spectrum))")
end

function Base.show(
    io::IO,
    ::MIME"text/plain",
    s::Stft{T,R}
) where {T<:AbstractFloat,R<:StepRangeLen{Int}}
    nframes, nfreqs = size(get_spec(s))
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
    power(z::Complex) -> Real

Power of one complex FFT value, `|z|²`. Pass it as `spectrum=power` to
[`Stft`](@ref); broadcast it (`power.(Z)`) for arrays.
"""
power(z::Complex{T}) where {T<:AbstractFloat} = abs2(z)

"""
    magnitude(z::Complex) -> Real

Magnitude of one complex FFT value, `|z|`. Pass it as `spectrum=magnitude` to
[`Stft`](@ref); broadcast it (`magnitude.(Z)`) for arrays.
"""
magnitude(z::Complex{T}) where {T<:AbstractFloat} = abs(z)

"""
    winpower(f, w)

Window normalisation for a power spectrum: `f / sum(w)^2`.
"""
winpower(f::T, w::Vector{T}) where {T<:AbstractFloat} = f / sum(w)^2

"""
    winmagnitude(f, w)

Window normalisation for a magnitude spectrum: `f / sum(w)`.
"""
winmagnitude(f::T, w::Vector{T}) where {T<:AbstractFloat} = f / sum(w)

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
# time, writing `spectrum(X)` straight into row `j` of `spec` (frames × bins).
# `win` is the analysis window (the frames' own by default; reassignment can
# pass derivative or time-weighted windows). Allocations: one plan plus one
# real and one complex buffer per thread chunk; nothing per frame.
function _stft!(
    spec::Matrix{T},
    frames::Frames{T},
    nfft::Int,
    spectrum::Base.Callable,
    win::Vector{T}
) where {T<:AbstractFloat}
    n = size(spec, 1)
    n === 0 && return spec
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

