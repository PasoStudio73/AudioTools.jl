# YIN (de Cheveigné & Kawahara 2002), frame by frame as librosa's `yin`.
#
# Port of Audio911's `pitch_yin`.

# ---------------------------------------------------------------------------------------- #
#                                         setup                                            #
# ---------------------------------------------------------------------------------------- #
struct YinSetup{T<:AbstractFloat} <: AbstractSetup{T}
    sr::Int
    pitchrange::Tuple{Int,Int}
    winstep::Int
    winsize::Int
    threshold::T

    function YinSetup{T}(
        sr::Int,
        pitchrange::Tuple{Int,Int},
        winstep::Int,
        winsize::Int,
        threshold::Real
    ) where {T<:AbstractFloat}
        _check_args(Yin, sr, pitchrange, winstep, winsize, threshold)
        new{T}(sr, pitchrange, winstep, winsize, threshold)
    end
end

struct Yin <: AbstractPitchAlgo end

# ---------------------------------------------------------------------------------------- #
#                                           show                                           #
# ---------------------------------------------------------------------------------------- #
function Base.show(io::IO, s::YinSetup{T}) where T
    print(io, "YinSetup{$T}(sr=$(s.sr) Hz, f0 $(s.pitchrange[1])-$(s.pitchrange[2]) Hz, " *
        "winstep=$(s.winstep), winsize=$(s.winsize), threshold=$(s.threshold))")
end

function Base.show(io::IO, ::MIME"text/plain", s::YinSetup{T}) where T
    println(io, "YinSetup{$T}")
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
    ::Type{Yin},
    sr::Int,
    pitchrange::Tuple{Int,Int},
    winstep::Int,
    winsize::Int,
    threshold::Real
)
    _check_frame_args(sr, pitchrange, winstep, winsize)
    fmin, fmax = pitchrange
    ceil(Int, sr / fmin) ≤ winsize ÷ 2 || throw(ArgumentError("winsize=$winsize samples " *
        "is too short for pitchrange[1]=$fmin Hz: YIN needs at least $(2 * ceil(Int, sr / fmin))"))
    floor(Int, sr / fmax) < ceil(Int, sr / fmin) || throw(ArgumentError(
        "f0 range $fmin-$fmax Hz is not resolvable at $sr Hz"))
    0 < threshold < 1 || throw(ArgumentError("threshold must be in (0, 1), got $threshold"))
    return nothing
end

# YIN of one frame: (f0, strength). `d` and `cmnd` are buffers of `kmax + 1` lags.
# The lag is the minimum of the first dip of the cumulative mean normalised difference
# below `threshold` (voiced), else its global minimum (unvoiced, f0 = NaN); the
# strength is `1 - cmnd` at that lag (one minus the aperiodicity).
function _yin_frame(
    d::Vector{T},
    cmnd::Vector{T},
    x::Vector{T},
    kmin::Int,
    kmax::Int,
    sr::Int,
    threshold::T
) where {T<:AbstractFloat}
    W = length(x) - kmax
    # difference function d[k] = Σ_{i=1}^{W} (x[i] - x[i+k])^2 for k = 0..kmax
    @inbounds for k in 0:kmax
        acc = zero(T)
        @simd for i in 1:W
            acc += (x[i] - x[i + k])^2
        end
        d[k + 1] = acc
    end
    # cumulative mean normalised difference
    cmnd[1] = one(T)
    run = zero(T)
    @inbounds for k in 1:kmax
        run += d[k + 1]
        cmnd[k + 1] = run > 0 ? d[k + 1] * k / run : one(T)
    end
    k = kmin
    found = 0
    @inbounds while k ≤ kmax
        if cmnd[k + 1] < threshold
            while k + 1 ≤ kmax && cmnd[k + 2] < cmnd[k + 1]
                k += 1
            end
            found = k
            break
        end
        k += 1
    end
    voiced = found ≠ 0
    if !voiced
        found = kmin
        @inbounds for j in kmin:kmax
            cmnd[j + 1] < cmnd[found + 1] && (found = j)
        end
    end
    strength = one(T) - cmnd[found + 1]
    lag = _parabolic_peak(cmnd, found + 1) - 1
    (voiced && lag > 0) || return T(NaN), strength
    return T(sr / lag), strength
end

# ---------------------------------------------------------------------------------------- #
#                                          yin                                             #
# ---------------------------------------------------------------------------------------- #
"""
    PitchTrack(x::Vector{T}, sr::Int, Yin; kwargs...) -> PitchTrack{T}

YIN f0 estimator (de Cheveigné & Kawahara 2002, librosa `yin`), one decision per
frame: cumulative mean normalised difference function of each frame of
`winsize` samples, minimum of its first dip below `threshold`, parabolic
interpolation of the lag.

Voicing: a frame is voiced when such a dip exists; otherwise (and for silent
frames) it is unvoiced (`f0 = NaN`). The strength is one minus the
aperiodicity, `1 - d'(τ)`, at the selected lag (the global minimum of `d'`
when there is no dip), clamped to `[0, 1]`. Frame `k` is centred on sample
`1 + (k - 1) * winstep`.

# Keyword arguments

* `pitchrange = (50, 400)`: f0 search range in Hz (integers; `pitchrange[2] < sr / 2`).
* `winstep = round(Int, 0.01 * sr)`: frame hop in samples (10 ms).
* `winsize`: frame length in samples (64 ms, at least two periods of `pitchrange[1]`);
  lags up to `sr / pitchrange[1]` are compared over the first `winsize - sr / pitchrange[1]`
  samples.
* `threshold = 0.1`: dip threshold on the normalised difference.
"""
function _calc_pitch(
    ::Type{Yin},
    data::Vector{T},
    sr::Int;
    pitchrange::Tuple{Int,Int}=(50, 400),
    winstep::Int=round(Int, 0.01 * sr),
    winsize::Int=_default_window(sr, pitchrange[1]),
    threshold::Real=0.1
) where {T<:AbstractFloat}
    setup = YinSetup{T}(sr, pitchrange, winstep, winsize, threshold)
    thresh = setup.threshold

    kmin, kmax = _lag_range(sr, pitchrange, winsize ÷ 2 + 1)
    d = Vector{T}(undef, kmax + 1)
    cmnd = Vector{T}(undef, kmax + 1)

    f0, voiced, voicing = _track_frames(data, winstep, winsize) do frame
        _yin_frame(d, cmnd, frame, kmin, kmax, sr, thresh)
    end

    return _pitch_track(f0, voiced, voicing, data, setup)
end
