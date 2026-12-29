# ---------------------------------------------------------------------------------------- #
#                                           setup                                           #
# ---------------------------------------------------------------------------------------- #
struct FramesSetup{T<:AbstractFloat} <: AbstractSetup{T}
    sr::Int
    type::Type{<:AbstractWindow}
    winsize::Int
    winstep::Int
    norm::Bool
    periodic::Bool
    center::Bool
    pad_mode::Symbol
    pad_end::Bool
    preemph::T
    dc_removal::Bool
    offset::Int
end

# ---------------------------------------------------------------------------------------- #
#                                          Frames                                          #
# ---------------------------------------------------------------------------------------- #
"""
    Frames{T} <: AbstractFrame

A framed mono signal. The frames are **lazy**: the object stores the signal,
the start index of every frame and the analysis window; consumers stream
through the frames with a single buffer ([`frame!`](@ref)) and
[`get_data`](@ref) materialises the `winsize × nframes` matrix on demand.

Build one with [`Frames(audio; kwargs...)`](@ref Frames(::AudioFile)).
"""
struct Frames{T<:AbstractFloat} <: AbstractFrame
    signal::Vector{T}
    starts::StepRange{Int,Int}
    window::Vector{T}
    setup::FramesSetup{T}
end

"""
    Frames(audio::AudioFile; kwargs...) -> Frames
    Frames(x::Vector, sr::Int; kwargs...) -> Frames

Cut a mono signal into (overlapping) frames and attach an analysis window.
Multi-channel audio is averaged to mono when it is loaded ([`load`](@ref)).

# Keyword Arguments
- `winsize::Int`: frame length in samples (default 256 for `sr ≤ 8000`, else 512)
- `winstep::Int`: hop in samples (default `winsize ÷ 2`)
- `type=Hanning`: window type, one of `Rect`, `Hanning`, `Hamming`, `Cosine`,
  `Lanczos`, `Triang`, `Bartlett`, `BartlettHann`, `Blackman`, `Povey`, `Point`,
  `Bohman`, `Kaiser`, `Gauss` (see [`make_window`](@ref))
- `periodic::Bool=true`: periodic (DFT-even) window, MATLAB's `"periodic"`;
  `false` gives the symmetric window
- `center::Bool=false`: pad the signal by `winsize ÷ 2` on both sides so that
  frame `i` is centred on sample `(i-1) * winstep` (librosa's `center=True`)
- `pad_mode::Symbol=:constant`: padding used when `center=true`
  (`:constant`, `:reflect` or `:edge`)
- `preemph::Real=0`: per-frame pre-emphasis coefficient, HTK/Kaldi style
  (`0.97` is the usual value; `0` disables it)
- `dc_removal::Bool=false`: subtract the mean of every frame (Kaldi's
  `remove_dc_offset`)
- `pad_end::Bool=false`: zero-pad the end of the signal so that a trailing
  segment shorter than `winsize` still yields a frame (python_speech_features)

Frames are taken from the start of the signal with the given hop; a trailing
segment shorter than `winsize` is dropped (MATLAB behaviour) unless
`pad_end=true`.

# Examples
```julia
audio  = load("speech.wav"; sr=16000)
frames = Frames(audio; winsize=512, winstep=256, type=Hamming, periodic=true)
length(frames)        # number of frames
get_data(frames)      # 512 × nframes matrix
get_window(frames)    # the Hamming window as a Vector{Float32}

# Kaldi-style framing
frames = Frames(audio; winsize=400, winstep=160, type=Povey, periodic=false,
                preemph=0.97, dc_removal=true)
```
"""
function Frames(
    data::Vector{T},
    sr::Int;
    type::Type{<:AbstractWindow}=Hanning,
    winsize::Int=sr ≤ 8000 ? 256 : 512,
    winstep::Int=winsize ÷ 2,
    norm::Bool=false,
    periodic::Bool=true,
    center::Bool=false,
    pad_mode::Symbol=:constant,
    pad_end::Bool=false,
    preemph::Real=0.0,
    dc_removal::Bool=false,
) where {T<:AbstractFloat}
    winsize > 0 || throw(ArgumentError("winsize must be positive, got $winsize"))
    winstep > 0 || throw(ArgumentError("winstep must be positive, got $winstep"))
    winstep ≤ winsize || throw(ArgumentError(
        "winstep ($winstep) must not exceed winsize ($winsize)"))
    0.0 ≤ preemph < 1.0 || throw(ArgumentError(
        "preemph must be in [0.0, 1.0), got $preemph"))

    norm && (data = normalize_peak(data))

    offset = 0
    if center
        pad = winsize ÷ 2
        data = _pad_center(data, pad, pad_mode)
        offset = -pad
    end

    n = length(data)
    if pad_end
        # enough zeros for the last partial frame to become a full one
        nfr = n ≤ winsize ? 1 : 1 + cld(n - winsize, winstep)
        need = (nfr - 1) * winstep + winsize
        need > n && (data = vcat(data, zeros(T, need - n)); n = need)
    end
    n ≥ winsize || throw(ArgumentError(
        "Audio length ($n samples) is shorter than window size ($winsize)"))

    starts = 1:winstep:(n - winsize + 1)
    window = make_window(T, type, winsize, periodic)
    setup = FramesSetup{T}(
        sr,
        type,
        winsize,
        winstep,
        norm,
        periodic,
        center,
        pad_mode,
        pad_end,
        T(preemph),
        dc_removal,
        offset
    )

    return Frames{T}(data, starts, window, setup)
end

Frames(a::AudioFile; kwargs...) = Frames(get_data(a), get_sr(a); kwargs...)

# ---------------------------------------------------------------------------------------- #
#                                          methods                                         #
# ---------------------------------------------------------------------------------------- #
Base.length(f::Frames) = length(f.starts)
Base.eltype(::Frames{T}) where T = T

"""
    get_size(f::Frames) -> Int

Frame length in samples.
"""
get_size(f::Frames) = f.setup.winsize

"""
    get_winsize(x) -> Int

Frame length in samples of a stage (frames, front end or anything built
from them).
"""
get_winsize(f::Frames) = f.setup.winsize

"""
    get_step(x) -> Int

Hop between consecutive frames in samples, for frames and every stage built
from them.
"""
get_step(f::Frames) = f.setup.winstep

"""
    get_overlap(f::Frames) -> Int

Overlap between consecutive frames in samples (`winsize - winstep`).
"""
get_overlap(f::Frames) = get_size(f) - get_step(f)
get_sr(f::Frames) = f.setup.sr
get_setup(f::Frames) = f.setup
get_offset(f::Frames) = f.setup.offset
get_nframes(f::Frames) = length(f)

"""
    get_window(f::Frames) -> Vector

The analysis window, already converted to the element type of the frames.
"""
get_window(f::Frames) = f.window

"""
    get_signal(f::Frames) -> Vector

The mono signal the frames were cut from (padded when `center=true`).
"""
get_signal(f::Frames) = f.signal

"""
    frame!(buf, f::Frames, i) -> buf

Write frame `i` (raw, after optional DC removal and pre-emphasis, before
windowing) into `buf`, which must have length `get_size(f)`.
"""
@inline function frame!(buf::AbstractVector{T}, f::Frames{T}, i::Int) where T
    n = f.setup.winsize
    s = f.starts[i]
    x = f.signal
    @inbounds copyto!(buf, 1, x, s, n)
    if f.setup.dc_removal
        μ = zero(T)
        @inbounds for j in 1:n
            μ += buf[j]
        end
        μ /= n
        @inbounds for j in 1:n
            buf[j] -= μ
        end
    end
    k = T(f.setup.preemph)
    if !iszero(k)
        @inbounds for j in n:-1:2
            buf[j] -= k * buf[j-1]
        end
        @inbounds buf[1] *= (one(T) - k)
    end
    return buf
end

"""
    get_data(f::Frames) -> Matrix

Materialise the frames as a `winsize × nframes` matrix (one frame per column),
with DC removal and pre-emphasis applied but without the window.
"""
function get_data(f::Frames{T}) where T
    n = length(f)
    out = Matrix{T}(undef, f.setup.winsize, n)
    for i in 1:n
        frame!(view(out, :, i), f, i)
    end
    return out
end

"""
    get_winframes(f::Frames) -> Matrix

Materialise the windowed frames (`get_data(f) .* get_window(f)`).
"""
function get_winframes(f::Frames{T}) where T
    out = get_data(f)
    out .*= f.window
    return out
end

"""
    get_energy(f::Frames) -> Vector

Raw energy `sum(x.^2)` of every frame, computed after DC removal and before
pre-emphasis and windowing (HTK `RAWENERGY`, Kaldi `raw_energy`).
"""
function get_energy(f::Frames{T}) where {T<:AbstractFloat}
    n = f.setup.winsize
    x = f.signal
    e = Vector{T}(undef, length(f))
    @inbounds for (i, s) in enumerate(f.starts)
        acc = zero(T)
        if f.setup.dc_removal
            μ = zero(T)
            @inbounds for j in s:s+n-1
                μ += x[j]
            end
            μ /= n
            @inbounds for j in s:s+n-1
                acc += (x[j] - μ)^2
            end
        else
            @inbounds for j in s:s+n-1
                acc += x[j]^2
            end
        end
        e[i] = acc
    end
    return e
end

# ---------------------------------------------------------------------------------------- #
#                                         base.show                                        #
# ---------------------------------------------------------------------------------------- #
function Base.show(io::IO, ::MIME"text/plain", f::Frames{T}) where T
    n_frames = length(f)
    frame_size = get_size(f)
    step_size = get_step(f)
    overlap = get_overlap(f)

    println(io, "Frames{$T}")
    println(io, "  Sample rate: $(f.setup.sr) Hz")
    println(io, "  Frames:      $n_frames")
    println(io, "  Frame size:  $frame_size samples")
    println(io, "  Step:        $step_size samples")
    println(io, "  Overlap:     $overlap samples " *
        "($(round(100 * overlap / frame_size, digits=1))%)")
    println(io, "  Window:      $(f.setup.type)$(f.setup.periodic ? " (periodic)" : "")")
    f.setup.center && println(io, "  Centered:    $(f.setup.pad_mode) padding")
    iszero(f.setup.preemph) || println(io, "  Pre-emphasis: $(f.setup.preemph)")
    f.setup.dc_removal && println(io, "  DC removal:  true")
end

function Base.show(io::IO, f::Frames{T}) where T
    print(io, "Frames{$T}($(length(f)) frames × $(get_size(f)) samples)")
end

# ---------------------------------------------------------------------------------------- #
#                                          helpers                                         #
# ---------------------------------------------------------------------------------------- #
function _pad_center(data::Vector{T}, pad::Int, mode::Symbol) where {T<:AbstractFloat}
    n = length(data)
    y = Vector{T}(undef, n + 2pad)
    copyto!(y, pad + 1, data, 1, n)
    if mode == :constant
        fill!(view(y, 1:pad), zero(T))
        fill!(view(y, n+pad+1:n+2pad), zero(T))
    elseif mode == :reflect
        pad < n ||
            throw(ArgumentError("reflect padding needs a signal longer than $pad samples"))
        @inbounds for i in 1:pad
            y[pad + 1 - i] = data[i + 1]
            y[n + pad + i] = data[n - i]
        end
    elseif mode == :edge
        fill!(view(y, 1:pad), data[1])
        fill!(view(y, n+pad+1:n+2pad), data[n])
    else
        throw(ArgumentError("pad_mode must be :constant, :reflect or :edge, got $mode"))
    end
    return y
end
