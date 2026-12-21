# Log-harmonic summation (Hermes 1988).
#
# Port of audioFlux's PitchLHS (src/mir/_pitch_lhs.c, MIT licence,
# Copyright (c) 2023 libAudioFlux), via Audio911's `pitch_lhs`.

# ---------------------------------------------------------------------------------------- #
#                                         setup                                            #
# ---------------------------------------------------------------------------------------- #
struct LhsSetup{T<:AbstractFloat} <: AbstractSetup{T}
    sr::Int
    pitchrange::Tuple{Int,Int}
    winstep::Int
    winsize::Int
    wintype::Type{<:AbstractWindow}
    harmonics::Int
    voicing_thresh::T

    function LhsSetup{T}(
        sr::Int,
        pitchrange::Tuple{Int,Int},
        winstep::Int,
        winsize::Int,
        wintype::Type{<:AbstractWindow},
        harmonics::Int,
        voicing_thresh::Real
    ) where {T<:AbstractFloat}
        _check_args(Lhs, sr, pitchrange, winstep, winsize, harmonics, voicing_thresh)
        new{T}(sr, pitchrange, winstep, winsize, wintype, harmonics, voicing_thresh)
    end
end

struct Lhs <: AbstractPitchAlgo end

# ---------------------------------------------------------------------------------------- #
#                                           show                                           #
# ---------------------------------------------------------------------------------------- #
function Base.show(io::IO, s::LhsSetup{T}) where T
    print(io, "LhsSetup{$T}(sr=$(s.sr) Hz, f0 $(s.pitchrange[1])-$(s.pitchrange[2]) Hz, " *
        "winstep=$(s.winstep), winsize=$(s.winsize), harmonics=$(s.harmonics))")
end

function Base.show(io::IO, ::MIME"text/plain", s::LhsSetup{T}) where T
    println(io, "LhsSetup{$T}")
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
    ::Type{Lhs},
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

# LHS of one magnitude spectrum: (f0, score); the score is the harmonic salience of
# the winning candidate (see `_harmonic_salience`), as for HPS.
function _lhs_frame(
    mag::Vector{T},
    bins::UnitRange{Int},
    nharm::Int,
    sr::Int,
    nfft::Int
) where {T<:AbstractFloat}
    best, bj = T(-Inf), 0
    tiny = floatmin(T)
    @inbounds for j in bins
        s = zero(T)
        for k in 1:nharm
            s += log(max(mag[_fold_bin(j * k, nfft)], tiny))
        end
        s > best && ((best, bj) = (s, j))
    end
    bj === 0 && return T(NaN), zero(T)
    score = _harmonic_salience(mag, best / nharm, bins, nharm, nfft)
    return T(bj * sr / nfft), score
end

# ---------------------------------------------------------------------------------------- #
#                                          lhs                                             #
# ---------------------------------------------------------------------------------------- #
"""
    PitchTrack(x::Vector{T}, sr::Int, Lhs; kwargs...) -> PitchTrack{T}

Log-harmonic summation f0 estimator (Hermes 1988; MATLAB and audioFlux
`LHS`): as [`Hps`](@ref) with the sum of the log magnitudes
`Σ_{k=1}^{H} log |X[k·j]|` over `harmonics` multiples of every candidate bin
`j` in `pitchrange[1]:pitchrange[2]`.

Voicing: the strength is the harmonic salience of the winning candidate, in
`[0, 1]`, as for [`Hps`](@ref) (the two share it);
frames below `voicing_thresh`, and silent frames, are unvoiced (`f0 = NaN`).
Frame `k` is centred on sample `1 + (k - 1) * winstep`.

# Keyword arguments

* `pitchrange = (50, 400)`: f0 search range in Hz (integers; `pitchrange[2] < sr / 2`).
* `winstep = round(Int, 0.01 * sr)`: frame hop in samples (10 ms).
* `winsize`: frame length in samples (64 ms, at least two periods of `pitchrange[1]`).
* `wintype = Hamming`: analysis window type, see [`make_window`](@ref).
* `harmonics = 5`: number of harmonics in the sum (clamped so that every
  harmonic of `pitchrange[2]` stays below the Nyquist frequency).
* `voicing_thresh = 0.5`: minimum voicing strength of a voiced frame.
"""
function _calc_pitch(
    ::Type{Lhs},
    data::Vector{T},
    sr::Int;
    pitchrange::Tuple{Int,Int}=(50, 400),
    winstep::Int=round(Int, 0.01 * sr),
    winsize::Int=_default_window(sr, pitchrange[1]),
    wintype::Type{<:AbstractWindow}=Hamming,
    harmonics::Int=5,
    voicing_thresh::Real=0.5
) where {T<:AbstractFloat}
    setup = LhsSetup{T}(sr, pitchrange, winstep, winsize, wintype, harmonics, voicing_thresh)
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
        f, score = _lhs_frame(mag, bins, nharm, sr, nfft)
        _threshold_voicing(f, score, thresh), score
    end

    return _pitch_track(f0, voiced, voicing, data, setup)
end
