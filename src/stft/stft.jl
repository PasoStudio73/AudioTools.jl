# ---------------------------------------------------------------------------------------- #
#                                        utilities                                         #
# ---------------------------------------------------------------------------------------- #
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
    spectrum::Type{A},
    win::Vector{T}
) where {T<:AbstractFloat,A<:AbstractNormalization}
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
                spec[j, k] = normalize(spectrum, out[k])
            end
        end
    end

    return spec
end


# ---------------------------------------------------------------------------------------- #
#                                         setup                                            #
# ---------------------------------------------------------------------------------------- #
struct StftSetup{T<:AbstractFloat,A<:AbstractNormalization} <: AbstractSetup{T}
    sr::Int
    nfft::Int
    spectrum::Type{A}

    function StftSetup{T}(
        sr::Int,
        winsize::Int;
        nfft::Int=winsize,
        spectrum::Type{A}=Power
    ) where {T<:AbstractFloat,A<:AbstractNormalization}
        nfft < winsize && throw(ArgumentError("nfft must be ≥ window length. " *
            "Got nfft = $nfft, window length = $winsize"))
        new{T,A}(sr, nfft, spectrum)
    end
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
- `setup::StftSetup{T}`: sample rate, `nfft`, window size, hop, overlap,
  spectrum type, analysis window and time offset

Build one with [`Stft(frames; nfft, spectrum)`](@ref Stft(::Frames)) or
[`Stft(audio; kwargs...)`](@ref Stft(::AudioFile)).

`R` is the concrete type of the frequency range, kept as a type
parameter so that reading `freq` is type-stable; write `Stft{T}` to match
any of them.
"""
struct Stft{
    T<:AbstractFloat,R<:AbstractRange{T},A<:AbstractNormalization
} <: AbstractSpectrogram{T}
    setup::StftSetup{T,A}
    spec::Matrix{T}
    freq::R
    frames::Frames{T}
end

# ---------------------------------------------------------------------------------------- #
#                                         get stft                                         #
# ---------------------------------------------------------------------------------------- #
"""
    Stft(frames::Frames; nfft=winsize, spectrum=Power) -> Stft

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
frames = Frames(audio; winsize=512, winstep=256, type=Hamming)
stft   = Stft(frames)                       # nframes × 257 power spectrogram
stft   = Stft(frames; nfft=1024)            # nframes × 513, finer frequency grid
stft   = Stft(frames; spectrum=magnitude)
```

See also [`Frames`](@ref), [`power`](@ref), [`magnitude`](@ref), [`LinSpec`](@ref).
"""
function Stft(
    setup::StftSetup{T,A},
    frames::Frames{T}
) where {T<:AbstractFloat,A<:AbstractNormalization}
    nfft = setup.nfft
    spec = Matrix{T}(undef, length(frames), _onesided_length(nfft))

    _stft!(spec, frames, nfft, setup.spectrum, frames.window)
    freq = range(zero(T); step=T(setup.sr / nfft), length=size(spec, 2))

    return Stft{T,typeof(freq),A}(setup, spec, freq, frames)
end

Stft(frames::Frames{T}; kwargs...) where{T<:AbstractFloat} =
    Stft(StftSetup{T}(frames.setup.sr, frames.setup.winsize; kwargs...), frames)

function Stft(data::Vector{T}, sr::Int; kwargs...) where {T<:AbstractFloat}
    frames_kw, stft_kw = _split_kwargs(FRAMES_KWARGS, NamedTuple(kwargs))
    frames = Frames(data, sr; frames_kw...)
    return Stft(StftSetup{T}(sr, frames.setup.winsize; stft_kw...), frames)
end

Stft(a::AudioFile; kwargs...) = Stft(a.data, a.sr; kwargs...)

# ---------------------------------------------------------------------------------------- #
#                                         methods                                          #
# ---------------------------------------------------------------------------------------- #
Base.eltype(::Stft{T}) where T = T

# Internal, see interface.jl. `freq` holds the exact bin frequencies,
# `(0:nfft÷2) .* (sr / nfft)`, in the element type of the spectrogram.
@inline get_freq(s::Stft) = s.freq
@inline get_spectrum(s::Stft) = s.setup.spectrum
@inline get_energy(s::Stft) = get_energy(s.frames)

# Scalar window-normalisation factor used when a filterbank stage is built with
# `win_norm=true`. For a windowed front end it is `1 / sum(w)^2` for a power
# spectrum and `1 / sum(w)` for a magnitude spectrum (MATLAB's
# `WindowNormalization`). A front end without a window returns `1`, which makes
# `win_norm` a safe no-op.
function get_winnorm(s::Stft{T,R}) where {T<:AbstractFloat,R<:AbstractRange{T}}
    return win_norm(s.setup.spectrum, one(T), s.frames.window)
end

# exact bin arithmetic for the FFT grid (MATLAB parity)
function _freq_indices(
    stft::Stft{T,R},
    freqrange::FreqRange
) where {T<:AbstractFloat,R<:AbstractRange{T}}
    nfft, sr = stft.setup.nfft, stft.setup.sr
    bin_low = cld(get_low(freqrange) * nfft, sr) + 1
    bin_high = fld(get_hi(freqrange) * nfft, sr) + 1
    bin_high = min(bin_high, size(stft.spec, 2))
    bin_low ≤ bin_high ||
        throw(ArgumentError("No frequency bins inside freqrange = $freqrange."))
    return bin_low:bin_high
end

# indices of the one-sided bins that have no negative-frequency twin: DC, and
# Nyquist when nfft is even. Decided on the bin index, not on a float compare
# against `freq`.
function _edge_bins(stft::Stft{T,R}) where {T<:AbstractFloat,R<:AbstractRange{T}}
    nfft = stft.setup.nfft
    return iseven(nfft) ? (1, _onesided_length(nfft)) : (1,)
end

# ---------------------------------------------------------------------------------------- #
#                                           show                                           #
# ---------------------------------------------------------------------------------------- #
function Base.show(io::IO, s::Stft{T,R}) where {T<:AbstractFloat,R<:AbstractRange{T}}
    nframes, nfreqs = size(s.spec)
    print(io, "Stft{$T}($nframes frames × $nfreqs bins, sr=$(s.setup.sr) Hz, " *
        "spectrum=$(s.setup.spectrum))")
end

function Base.show(
    io::IO,
    ::MIME"text/plain",
    s::Stft{T,R}
) where {T<:AbstractFloat,R<:AbstractRange{T}}
    nframes, nfreqs = size(s.spec)
    println(io, "Stft{$T}")
    println(io, "  Sample rate:   $(s.setup.sr) Hz")
    println(io, "  Frames:        $nframes")
    println(io, "  Bins:          $nfreqs")
    println(io, "  FFT size:      $(s.setup.nfft)")
    println(io, "  Window size:   $(s.frames.setup.winsize) samples")
    println(io, "  Hop size:      $(s.frames.setup.winstep) samples")
    print(io,   "  Spectrum type: $(s.setup.spectrum)")
end
