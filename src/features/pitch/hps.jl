# Harmonic product spectrum (Schroeder 1968).
#
# Port of audioFlux's PitchHPS (src/mir/_pitch_hps.c, MIT licence,
# Copyright (c) 2023 libAudioFlux), via Audio911's `pitch_hps`.

# ---------------------------------------------------------------------------------------- #
#                                         setup                                            #
# ---------------------------------------------------------------------------------------- #
struct HpsSetup{T<:AbstractFloat} <: AbstractSetup{T}
    sr::Int
    pitchrange::Tuple{Int,Int}
    winstep::Int
    winsize::Int
    wintype::Type{<:AbstractWindow}
    harmonics::Int
    voicing_thresh::T

    function HpsSetup{T}(
        sr::Int,
        pitchrange::Tuple{Int,Int},
        winstep::Int,
        winsize::Int,
        wintype::Type{<:AbstractWindow},
        harmonics::Int,
        voicing_thresh::Real
    ) where {T<:AbstractFloat}
        _check_args(Hps, sr, pitchrange, winstep, winsize, harmonics, voicing_thresh)
        new{T}(sr, pitchrange, winstep, winsize, wintype, harmonics, voicing_thresh)
    end
end

struct Hps <: AbstractPitchAlgo end

# ---------------------------------------------------------------------------------------- #
#                                           show                                           #
# ---------------------------------------------------------------------------------------- #
function Base.show(io::IO, s::HpsSetup{T}) where T
    print(io, "HpsSetup{$T}(sr=$(s.sr) Hz, f0 $(s.pitchrange[1])-$(s.pitchrange[2]) Hz, " *
        "winstep=$(s.winstep), winsize=$(s.winsize), harmonics=$(s.harmonics))")
end

function Base.show(io::IO, ::MIME"text/plain", s::HpsSetup{T}) where T
    println(io, "HpsSetup{$T}")
    println(io, "  Analysis:")
    println(io, "    Sample rate:         $(s.sr) Hz")
    println(io, "    f0 range:            $(s.pitchrange[1]) - $(s.pitchrange[2]) Hz")
    println(io, "    Hop size:            $(s.winstep) samples")
    println(io, "    Window size:         $(s.winsize) samples")
    println(io, "    Window type:         $(s.wintype)")
    println(io, "  Harmonics:")
    println(io, "    Count:               $(s.harmonics)")
    println(io, "  Voicing:")
    print(io,   "    Threshold:           $(s.voicing_thresh)")
end

# ---------------------------------------------------------------------------------------- #
#                                         utils                                            #
# ---------------------------------------------------------------------------------------- #
function _check_args(
    ::Type{Hps},
    sr::Int,
    pitchrange::Tuple{Int,Int},
    winstep::Int,
    winsize::Int,
    harmonics::Int,
    voicing_thresh::Real
)
    _check_frame_args(sr, pitchrange, winstep, winsize)
    harmonics ≥ 1 || throw(ArgumentError("harmonics must be positive, got $harmonics"))
    0 ≤ voicing_thresh ≤ 1 || throw(ArgumentError("voicing_thresh must be in [0, 1]"))
    return nothing
end

# HPS of one magnitude spectrum: (f0, score); the score is the harmonic salience of
# the winning candidate (see `_harmonic_salience`).
function _hps_frame(
    mag::Vector{T},
    bins::UnitRange{Int},
    nharm::Int,
    sr::Int,
    nfft::Int
) where {T<:AbstractFloat}
    best, bj = -one(T), 0
    @inbounds for j in bins
        p = one(T)
        for k in 1:nharm
            p *= mag[_fold_bin(j * k, nfft)]
        end
        p > best && ((best, bj) = (p, j))
    end
    (bj === 0 || best ≤ zero(T)) && return T(NaN), zero(T)
    # mean log magnitude of the harmonics, recomputed in the log domain (no underflow)
    lbest = zero(T)
    @inbounds for k in 1:nharm
        lbest += log(max(mag[_fold_bin(bj * k, nfft)], floatmin(T)))
    end
    score = _harmonic_salience(mag, lbest / nharm, bins, nharm, nfft)
    return T(bj * sr / nfft), score
end

# ---------------------------------------------------------------------------------------- #
#                                          hps                                             #
# ---------------------------------------------------------------------------------------- #
"""
    PitchTrack(x::Vector{T}, sr::Int, Hps; kwargs...) -> PitchTrack{T}

Harmonic product spectrum f0 estimator (Schroeder 1968; audioFlux `PitchHPS`).
Each frame of `winsize` samples is multiplied by `wintype` (periodic) and
zero-padded to the power of two nearest to `sr` (about 1 Hz per bin); the
product `Π_{k=1}^{H} |X[k·j]|` over `harmonics` multiples of every candidate
bin `j` in `pitchrange[1]:pitchrange[2]` is maximised.

Voicing: the strength is the harmonic salience of the winning candidate, in
`[0, 1]`: the position of the mean log magnitude of its `H` harmonics between
the mean log magnitude of the searched spectrum (up to `H · pitchrange[2]`) and the log
of its peak (1 when the harmonics are all as strong as the peak, 0 when they
sit at the average level);
frames below `voicing_thresh`, and silent frames, are unvoiced (`f0 = NaN`).
Frame `k` is centred on sample `1 + (k - 1) * winstep`.

# Keyword arguments

* `pitchrange = (50, 400)`: f0 search range in Hz (integers; `pitchrange[2] < sr / 2`).
* `winstep = round(Int, 0.01 * sr)`: frame hop in samples (10 ms).
* `winsize`: frame length in samples (64 ms, at least two periods of `pitchrange[1]`).
* `wintype = Hamming`: analysis window type, see [`make_window`](@ref).
* `harmonics = 5`: number of harmonics in the product (clamped so that every
  harmonic of `pitchrange[2]` stays below the Nyquist frequency).
* `voicing_thresh = 0.5`: minimum voicing strength of a voiced frame.
"""
function _calc_pitch(
    ::Type{Hps},
    data::Vector{T},
    sr::Int;
    pitchrange::Tuple{Int,Int}=(50, 400),
    winstep::Int=round(Int, 0.01 * sr),
    winsize::Int=_default_window(sr, pitchrange[1]),
    wintype::Type{<:AbstractWindow}=Hamming,
    harmonics::Int=5,
    voicing_thresh::Real=0.5
) where {T<:AbstractFloat}
    setup = HpsSetup{T}(sr, pitchrange, winstep, winsize, wintype, harmonics, voicing_thresh)
    thresh = setup.voicing_thresh

    nfft = _harmonic_nfft(sr, winsize)
    nharm = _harmonic_count(harmonics, sr, pitchrange[2])
    bins = _bin_range(pitchrange, sr, nfft)
    win = make_window(T, wintype, winsize, true)
    buf = zeros(T, nfft)
    X = Vector{Complex{T}}(undef, nfft ÷ 2 + 1)
    mag = Vector{T}(undef, nfft ÷ 2 + 1)
    plan = plan_rfft(buf)

    f0, voiced, voicing = _track_frames(data, winstep, winsize) do frame
        _frame_mag!(mag, buf, X, plan, frame, win)
        f, score = _hps_frame(mag, bins, nharm, sr, nfft)
        _threshold_voicing(f, score, thresh), score
    end

    return _pitch_track(f0, voiced, voicing, data, setup)
end
