# Normalised correlation function f0 estimator (MATLAB `pitch`, `Method="NCF"`).
#
# Port of Audio911's `pitch_ncf`.

# ---------------------------------------------------------------------------------------- #
#                                         setup                                            #
# ---------------------------------------------------------------------------------------- #
struct NcfSetup{T<:AbstractFloat} <: AbstractSetup{T}
    sr::Int
    pitchrange::Tuple{Int,Int}
    winstep::Int
    winsize::Int
    threshold::T

    function NcfSetup{T}(
        sr::Int,
        pitchrange::Tuple{Int,Int},
        winstep::Int,
        winsize::Int,
        threshold::Real
    ) where {T<:AbstractFloat}
        _check_args(Ncf, sr, pitchrange, winstep, winsize, threshold)
        new{T}(sr, pitchrange, winstep, winsize, threshold)
    end
end

struct Ncf <: AbstractPitchAlgo end

# ---------------------------------------------------------------------------------------- #
#                                           show                                           #
# ---------------------------------------------------------------------------------------- #
function Base.show(io::IO, s::NcfSetup{T}) where T
    print(io, "NcfSetup{$T}(sr=$(s.sr) Hz, f0 $(s.pitchrange[1])-$(s.pitchrange[2]) Hz, " *
        "winstep=$(s.winstep), winsize=$(s.winsize), threshold=$(s.threshold))")
end

function Base.show(io::IO, ::MIME"text/plain", s::NcfSetup{T}) where T
    println(io, "NcfSetup{$T}")
    println(io, "  Analysis:")
    println(io, "    Sample rate:         $(s.sr) Hz")
    println(io, "    f0 range:            $(s.pitchrange[1]) - $(s.pitchrange[2]) Hz")
    println(io, "    Hop size:            $(s.winstep) samples")
    println(io, "    Window size:         $(s.winsize) samples")
    println(io, "  Voicing:")
    print(io,   "    Threshold:           $(s.threshold)")
end

# ---------------------------------------------------------------------------------------- #
#                                         utils                                            #
# ---------------------------------------------------------------------------------------- #
function _check_args(
    ::Type{Ncf},
    sr::Int,
    pitchrange::Tuple{Int,Int},
    winstep::Int,
    winsize::Int,
    threshold::Real
)
    _check_frame_args(sr, pitchrange, winstep, winsize)
    fmin, fmax = pitchrange
    ceil(Int, sr / fmin) < winsize || throw(ArgumentError("winsize=$winsize samples " *
        "is too short for pitchrange[1]=$fmin Hz: NCF needs more than $(ceil(Int, sr / fmin))"))
    floor(Int, sr / fmax) < ceil(Int, sr / fmin) || throw(ArgumentError(
        "f0 range $fmin-$fmax Hz is not resolvable at $sr Hz"))
    -1 ≤ threshold < 1 || throw(ArgumentError("threshold must be in [-1, 1), got $threshold"))
    return nothing
end

# NCF of one frame: (f0, strength). The autocorrelation `r` (lags 0..kmax) is computed
# with an FFT of `length(buf)` points (`plan` rfft, `iplan` unnormalised inverse); the
# normalised correlation `r[k] / sqrt(r[0] e[k])`, with `e[k]` the energy of the lagged
# segment, is maximised over [kmin, kmax]. The peak correlation is the strength; frames
# whose peak is below `threshold` are unvoiced (f0 = NaN).
function _ncf_frame(
    buf::Vector{T},
    X::Vector{Complex{T}},
    r::Vector{T},
    plan,
    iplan,
    x::Vector{T},
    kmin::Int,
    kmax::Int,
    sr::Int,
    threshold::T
) where {T<:AbstractFloat}
    m = length(buf)
    fill!(buf, zero(T))
    copyto!(buf, x)
    mul!(X, plan, buf)
    @inbounds for i in eachindex(X)
        X[i] = abs2(X[i])
    end
    mul!(buf, iplan, X)
    @inbounds for k in eachindex(r)
        r[k] = buf[k] / m
    end
    e0 = r[1]
    e0 > zero(T) || return T(NaN), zero(T)
    # energy of x[k+1:end] for every lag, via a running sum
    best, bestk = T(-Inf), 0
    tail = sum(abs2, x)
    @inbounds for k in 1:kmax
        tail -= x[k]^2
        k < kmin && continue
        val = r[k + 1] / sqrt(e0 * max(tail, floatmin(T)))
        if val > best
            best, bestk = val, k
        end
    end
    bestk === 0 && return T(NaN), zero(T)
    # (as in Audio911, the peak is refined on the raw autocorrelation)
    lag = _parabolic_peak(r, bestk + 1) - 1
    (best ≥ threshold && lag > 0) || return T(NaN), best
    return T(sr / lag), best
end

# ---------------------------------------------------------------------------------------- #
#                                          ncf                                             #
# ---------------------------------------------------------------------------------------- #
"""
    PitchTrack(x::Vector{T}, sr::Int, Ncf; kwargs...) -> PitchTrack{T}

Normalised correlation function f0 estimator (MATLAB `pitch`, `Method="NCF"`),
one decision per frame: `r[k] / sqrt(r[0]·e[k])`, with `r` the autocorrelation
of the frame of `winsize` samples and `e[k]` the energy of the lagged segment,
is maximised over the lags of `pitchrange[1]:pitchrange[2]` and the peak refined by parabolic
interpolation.

Voicing: the strength is the peak normalised correlation (clamped to
`[0, 1]`); frames whose peak is below `threshold`, and silent frames, are
unvoiced (`f0 = NaN`). Frame `k` is centred on sample `1 + (k - 1) * winstep`.

# Keyword arguments

* `pitchrange = (50, 400)`: f0 search range in Hz (integers; `pitchrange[2] < sr / 2`).
* `winstep = round(Int, 0.01 * sr)`: frame hop in samples (10 ms).
* `winsize`: frame length in samples (64 ms, at least two periods of `pitchrange[1]`).
* `threshold = 0.0`: minimum peak correlation of a voiced frame (Audio911's
  default; raise it, e.g. to `0.5`, to reject noisy frames).
"""
function _calc_pitch(
    ::Type{Ncf},
    data::Vector{T},
    sr::Int;
    pitchrange::Tuple{Int,Int}=(50, 400),
    winstep::Int=round(Int, 0.01 * sr),
    winsize::Int=_default_window(sr, pitchrange[1]),
    threshold::Real=0.0
) where {T<:AbstractFloat}
    setup = NcfSetup{T}(sr, pitchrange, winstep, winsize, threshold)
    thresh = setup.threshold

    kmin, kmax = _lag_range(sr, pitchrange, winsize)
    m = nextpow(2, 2winsize)
    buf = zeros(T, m)
    X = Vector{Complex{T}}(undef, m ÷ 2 + 1)
    r = Vector{T}(undef, kmax + 1)
    plan = plan_rfft(buf)
    iplan = plan_brfft(X, m)

    f0, voiced, voicing = _track_frames(data, winstep, winsize) do frame
        _ncf_frame(buf, X, r, plan, iplan, frame, kmin, kmax, sr, thresh)
    end

    return _pitch_track(f0, voiced, voicing, data, setup)
end
