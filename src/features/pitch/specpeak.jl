# Spectral-peak pitch with a harmonic sieve.
#
# After audioFlux's PitchSTFT (src/mir/_pitch_stft.c, MIT licence,
# Copyright (c) 2023 libAudioFlux), via Audio911's `pitch_stft`; audioFlux's own
# voting heuristics (`trist`) are not reproduced.

# ---------------------------------------------------------------------------------------- #
#                                         setup                                            #
# ---------------------------------------------------------------------------------------- #
struct SpecPeakSetup{T<:AbstractFloat} <: AbstractSetup{T}
    sr::Int
    pitchrange::Tuple{Int,Int}
    winstep::Int
    winsize::Int
    wintype::Type{<:AbstractWindow}
    peak_db::T
    tolerance::T
    voicing_thresh::T

    function SpecPeakSetup{T}(
        sr::Int,
        pitchrange::Tuple{Int,Int},
        winstep::Int,
        winsize::Int,
        wintype::Type{<:AbstractWindow},
        peak_db::Real,
        tolerance::Real,
        voicing_thresh::Real
    ) where {T<:AbstractFloat}
        _check_args(SpecPeak, sr, pitchrange, winstep, winsize, peak_db, tolerance,
            voicing_thresh)
        new{T}(sr, pitchrange, winstep, winsize, wintype, peak_db, tolerance,
            voicing_thresh)
    end
end

struct SpecPeak <: AbstractPitchAlgo end

# ---------------------------------------------------------------------------------------- #
#                                           show                                           #
# ---------------------------------------------------------------------------------------- #
function Base.show(io::IO, s::SpecPeakSetup{T}) where T
    print(io, "SpecPeakSetup{$T}(sr=$(s.sr) Hz, f0 $(s.pitchrange[1])-$(s.pitchrange[2]) Hz, " *
        "winstep=$(s.winstep), winsize=$(s.winsize), peak_db=$(s.peak_db))")
end

function Base.show(io::IO, ::MIME"text/plain", s::SpecPeakSetup{T}) where T
    println(io, "SpecPeakSetup{$T}")
    println(io, "  Analysis:")
    println(io, "    Sample rate:         $(s.sr) Hz")
    println(io, "    f0 range:            $(s.pitchrange[1]) - $(s.pitchrange[2]) Hz")
    println(io, "    Hop size:            $(s.winstep) samples")
    println(io, "    Window size:         $(s.winsize) samples")
    println(io, "    Window type:         $(s.wintype)")
    println(io, "  Peaks:")
    println(io, "    Range below max:     $(s.peak_db) dB")
    println(io, "    Harmonic tolerance:  $(s.tolerance)")
    println(io, "  Voicing:")
    print(io,   "    Threshold:           $(s.voicing_thresh)")
end

# ---------------------------------------------------------------------------------------- #
#                                         utils                                            #
# ---------------------------------------------------------------------------------------- #
function _check_args(
    ::Type{SpecPeak},
    sr::Int,
    pitchrange::Tuple{Int,Int},
    winstep::Int,
    winsize::Int,
    peak_db::Real,
    tolerance::Real,
    voicing_thresh::Real
)
    _check_frame_args(sr, pitchrange, winstep, winsize)
    peak_db > 0 || throw(ArgumentError("peak_db must be positive, got $peak_db"))
    0 < tolerance < 0.5 || throw(ArgumentError("tolerance must be in (0, 0.5), " *
        "got $tolerance"))
    0 ≤ voicing_thresh ≤ 1 || throw(ArgumentError("voicing_thresh must be in [0, 1]"))
    return nothing
end

# Harmonic sieve of one magnitude spectrum (`nfft ÷ 2 + 1` bins): (f0, score).
# `pf`, `pd` are reused buffers for the peak frequencies and their dB weights. The
# score is the share of the peak weight below 5.5 × f0 that lies on harmonics of f0.
function _specpeak_frame(
    pf::Vector{T},
    pd::Vector{T},
    mag::Vector{T},
    pitchrange::Tuple{Int,Int},
    sr::Int,
    nfft::Int,
    peak_db::T,
    tolerance::T
) where {T<:AbstractFloat}
    fmin, fmax = pitchrange
    tiny = floatmin(T)
    db(k) = 20 * log10(max(mag[k], tiny))
    top = T(-Inf)
    @inbounds for k in eachindex(mag)
        top = max(top, db(k))
    end
    floor_db = top - peak_db
    empty!(pf); empty!(pd)
    kmax = min(nfft ÷ 2, ceil(Int, 10 * fmax * nfft / sr))
    @inbounds for k in 2:kmax
        a, b, c = db(k - 1), db(k), db(k + 1)
        if b > a && b ≥ c && b > floor_db
            den = a - 2b + c
            δ = den == 0 ? zero(T) : (a - c) / (2den)
            push!(pf, (k - 1 + δ) * sr / nfft)
            push!(pd, b - (a - c) * δ / 4 - floor_db)
        end
    end
    isempty(pf) && return T(NaN), zero(T)

    best, bf = -one(T), zero(T)
    for f in pf, div in 1:3
        c = f / div
        fmin ≤ c ≤ fmax || continue
        s = zero(T)
        for (g, d) in zip(pf, pd)
            h = round(g / c)
            h ≥ 1 && abs(g - h * c) ≤ tolerance * h * c && (s += d)
        end
        s > best && ((best, bf) = (s, c))
    end
    bf ≤ zero(T) && return T(NaN), zero(T)
    # score: share of the peak weight below the 5th harmonic (5.5 bf) that lies on a
    # harmonic of bf (dense noise peaks are all "explained" by the full sieve)
    lim = T(5.5) * bf
    total, hit = zero(T), zero(T)
    for (g, d) in zip(pf, pd)
        g ≤ lim || continue
        total += d
        h = round(g / bf)
        h ≥ 1 && abs(g - h * bf) ≤ tolerance * h * bf && (hit += d)
    end
    total > zero(T) || return T(NaN), zero(T)
    return bf, hit / total
end

# ---------------------------------------------------------------------------------------- #
#                                       specpeak                                           #
# ---------------------------------------------------------------------------------------- #
"""
    PitchTrack(x::Vector{T}, sr::Int, SpecPeak; kwargs...) -> PitchTrack{T}

Spectral-peak f0 estimator with a harmonic sieve (after audioFlux
`PitchSTFT`). The local maxima of each windowed frame's magnitude spectrum
within `peak_db` dB of the strongest one are located with quadratic
interpolation on the log magnitude; every peak in `pitchrange[1]:pitchrange[2]`, and its halves
and thirds, is a candidate fundamental, scored by the dB-weighted number of
peaks lying within `tolerance` (relative) of one of its harmonics. The
best-scoring candidate wins. audioFlux's own voting heuristics (`trist`) are
not reproduced.

Voicing: the strength is the share of the dB weight of the peaks below the
fifth harmonic (`5.5 f0`) that lie within `tolerance` of a harmonic of the
winning candidate (in `[0, 1]`); frames below
`voicing_thresh`, frames without peaks and silent frames are unvoiced
(`f0 = NaN`). Frame `k` is centred on sample `1 + (k - 1) * winstep`.

# Keyword arguments

* `pitchrange = (50, 400)`: f0 search range in Hz (integers; `pitchrange[2] < sr / 2`).
* `winstep = round(Int, 0.01 * sr)`: frame hop in samples (10 ms).
* `winsize`: frame length in samples (64 ms, at least two periods of `pitchrange[1]`);
  the FFT size is the next power of two.
* `wintype = Hamming`: analysis window type, see [`make_window`](@ref).
* `peak_db = 20`: peaks more than this many dB below the strongest are ignored.
* `tolerance = 0.03`: relative distance of a peak from a harmonic for it to count.
* `voicing_thresh = 0.6`: minimum voicing strength of a voiced frame.
"""
function _calc_pitch(
    ::Type{SpecPeak},
    data::Vector{T},
    sr::Int;
    pitchrange::Tuple{Int,Int}=(50, 400),
    winstep::Int=round(Int, 0.01 * sr),
    winsize::Int=_default_window(sr, pitchrange[1]),
    wintype::Type{<:AbstractWindow}=Hamming,
    peak_db::Real=20,
    tolerance::Real=0.03,
    voicing_thresh::Real=0.6
) where {T<:AbstractFloat}
    setup = SpecPeakSetup{T}(sr, pitchrange, winstep, winsize, wintype, peak_db,
        tolerance, voicing_thresh)
    thresh, pdb, tol = setup.voicing_thresh, setup.peak_db, setup.tolerance

    nfft = nextpow(2, winsize)
    win = make_window(T, wintype, winsize, true)
    buf = zeros(T, nfft)
    X = Vector{Complex{T}}(undef, nfft ÷ 2 + 1)
    mag = Vector{T}(undef, nfft ÷ 2 + 1)
    pf, pd = T[], T[]
    plan = plan_rfft(buf)

    f0, voiced, voicing = _track_frames(data, winstep, winsize) do frame
        _frame_mag!(mag, buf, X, plan, frame, win)
        f, score = _specpeak_frame(pf, pd, mag, pitchrange, sr, nfft, pdb, tol)
        _threshold_voicing(f, score, thresh), score
    end

    return _pitch_track(f0, voiced, voicing, data, setup)
end
