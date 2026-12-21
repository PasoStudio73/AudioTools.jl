# Pitch estimation filter (Gonzalez & Brookes 2011).
#
# Port of audioFlux's PitchPEF (src/mir/_pitch_pef.c, MIT licence,
# Copyright (c) 2023 libAudioFlux), via Audio911's `pitch_pef`.

# ---------------------------------------------------------------------------------------- #
#                                         setup                                            #
# ---------------------------------------------------------------------------------------- #
struct PefSetup{T<:AbstractFloat} <: AbstractSetup{T}
    sr::Int
    pitchrange::Tuple{Int,Int}
    winstep::Int
    winsize::Int
    wintype::Type{<:AbstractWindow}
    cutoff::T
    alpha::T
    beta::T
    gamma::T
    voicing_thresh::T

    function PefSetup{T}(
        sr::Int,
        pitchrange::Tuple{Int,Int},
        winstep::Int,
        winsize::Int,
        wintype::Type{<:AbstractWindow},
        cutoff::Real,
        alpha::Real,
        beta::Real,
        gamma::Real,
        voicing_thresh::Real
    ) where {T<:AbstractFloat}
        _check_args(Pef, sr, pitchrange, winstep, winsize, cutoff, alpha, beta, gamma,
            voicing_thresh)
        new{T}(sr, pitchrange, winstep, winsize, wintype, cutoff, alpha, beta, gamma,
            voicing_thresh)
    end
end

struct Pef <: AbstractPitchAlgo end

# ---------------------------------------------------------------------------------------- #
#                                           show                                           #
# ---------------------------------------------------------------------------------------- #
function Base.show(io::IO, s::PefSetup{T}) where T
    print(io, "PefSetup{$T}(sr=$(s.sr) Hz, f0 $(s.pitchrange[1])-$(s.pitchrange[2]) Hz, " *
        "winstep=$(s.winstep), winsize=$(s.winsize), cutoff=$(s.cutoff) Hz)")
end

function Base.show(io::IO, ::MIME"text/plain", s::PefSetup{T}) where T
    println(io, "PefSetup{$T}")
    println(io, "  Analysis:")
    println(io, "    Sample rate:         $(s.sr) Hz")
    println(io, "    f0 range:            $(s.pitchrange[1]) - $(s.pitchrange[2]) Hz")
    println(io, "    Hop size:            $(s.winstep) samples")
    println(io, "    Window size:         $(s.winsize) samples")
    println(io, "    Window type:         $(s.wintype)")
    println(io, "    Cutoff:              $(s.cutoff) Hz")
    println(io, "  Filter:")
    println(io, "    Alpha:               $(s.alpha)")
    println(io, "    Beta:                $(s.beta)")
    println(io, "    Gamma:               $(s.gamma)")
    println(io, "  Voicing:")
    print(io,   "    Threshold:           $(s.voicing_thresh)")
end

# ---------------------------------------------------------------------------------------- #
#                                         utils                                            #
# ---------------------------------------------------------------------------------------- #
function _check_args(
    ::Type{Pef},
    sr::Int,
    pitchrange::Tuple{Int,Int},
    winstep::Int,
    winsize::Int,
    cutoff::Real,
    alpha::Real,
    beta::Real,
    gamma::Real,
    voicing_thresh::Real
)
    _check_frame_args(sr, pitchrange, winstep, winsize)
    pitchrange[1] ≥ 10 || throw(ArgumentError("pitchrange[1] must be at least 10 Hz (the PEF " *
        "log grid starts at 10 Hz), got $(pitchrange[1])"))
    cutoff > 0 || throw(ArgumentError("cutoff must be positive, got $cutoff"))
    alpha > 0 || throw(ArgumentError("alpha must be positive, got $alpha"))
    beta > 0 || throw(ArgumentError("beta must be positive, got $beta"))
    gamma > 1 || throw(ArgumentError("gamma must be greater than 1, got $gamma"))
    0 ≤ voicing_thresh ≤ 1 || throw(ArgumentError("voicing_thresh must be in [0, 1]"))
    return nothing
end

# Frame-independent part of the PEF for frames of `N` samples: the `2N` log-spaced
# frequencies from 10 Hz to the cutoff, their bandwidth weights, the zero-mean
# estimation filter over `N` log-spaced `q` from `β` to `α + β`, the filter's offset
# on the log grid (`count(q .< 1)`) and the log-grid lag range of `pitchrange`.
function _pef_grid(s::PefSetup{T}) where {T<:AbstractFloat}
    N = s.winsize
    cut = min(max(s.cutoff, T(s.pitchrange[2])), T(s.sr / 2 - 1))
    logf = T[exp10(v) for v in LinRange(one(T), log10(cut), 2N)]
    bw = similar(logf)
    @inbounds for i in 2:(2N - 1)
        bw[i] = (logf[i + 1] - logf[i - 1]) / (4N)
    end
    bw[1] = bw[2]; bw[2N] = bw[2N - 1]

    q = T[exp10(v) for v in LinRange(log10(s.beta), log10(s.alpha + s.beta), N)]
    h = T[1 / (s.gamma - cospi(2qi)) for qi in q]
    edges = vcat(q[1], [(q[i - 1] + q[i]) / 2 for i in 2:N], q[N])
    d = diff(edges)
    filt = h .- sum(d .* h) / sum(d)
    offset = count(<(1), q)

    near(f) = argmin(abs.(logf .- f)) - 1
    lags = near(T(s.pitchrange[1])):near(T(s.pitchrange[2]))
    return logf, bw, filt, offset, lags
end

# PEF of one power spectrum `P` (N + 1 bins, 0 … sr/2): (f0, score). The score is the
# normalised correlation between the filter and the log-grid spectrum at the best lag.
function _pef_frame(
    Pi::Vector{T},
    P::Vector{T},
    logf::Vector{T},
    bw::Vector{T},
    filt::Vector{T},
    offset::Int,
    lags::UnitRange{Int},
    sr::Int
) where {T<:AbstractFloat}
    N = length(filt)
    lin = T(sr / 2) / N
    # linear interpolation of the power spectrum on the log grid
    @inbounds for i in eachindex(logf)
        u = logf[i] / lin
        k = min(floor(Int, u), N - 1)
        t = u - k
        Pi[i] = ((1 - t) * P[k + 1] + t * P[k + 2]) * bw[i]
    end
    row(n) = n < offset ? zero(T) : (n - offset < 2N ? Pi[n - offset + 1] : zero(T))
    best, blag, benergy = T(-Inf), first(lags), zero(T)
    for lag in lags
        r = zero(T)
        e = zero(T)
        @inbounds for p in 0:(N - 1)
            v = row(p + lag)
            r += v * filt[p + 1]
            e += v * v
        end
        r > best && ((best, blag, benergy) = (r, lag, e))
    end
    fnorm = sqrt(sum(abs2, filt))
    den = sqrt(benergy) * fnorm
    score = (den > zero(T) && best > zero(T)) ? best / den : zero(T)
    return logf[blag + 1], score
end

# ---------------------------------------------------------------------------------------- #
#                                          pef                                             #
# ---------------------------------------------------------------------------------------- #
"""
    PitchTrack(x::Vector{T}, sr::Int, Pef; kwargs...) -> PitchTrack{T}

Pitch estimation filter (Gonzalez & Brookes 2011; MATLAB and audioFlux `PEF`).
The power spectrum of each frame (multiplied by `wintype`, FFT of twice its
length) is interpolated on `2N` log-spaced frequencies from 10 Hz to `cutoff`
and weighted by the log-grid spacing; it is cross-correlated with the filter
`1/(γ - cos 2πq) - mean` over `N` log-spaced `q` from `β` to `α + β`, whose
peaks sit on the harmonics; the lag of the correlation maximum within
`pitchrange[1]:pitchrange[2]` is the fundamental on the log grid.

Voicing: the strength is the normalised correlation (cosine similarity, in
`[0, 1]`) between the filter and the log-grid spectrum at the winning lag;
frames below `voicing_thresh`, and silent frames, are unvoiced (`f0 = NaN`).
Frame `k` is centred on sample `1 + (k - 1) * winstep`.

# Keyword arguments

* `pitchrange = (50, 400)`: f0 search range in Hz (integers; `10 ≤ pitchrange[1]`,
  `pitchrange[2] < sr / 2`).
* `winstep = round(Int, 0.01 * sr)`: frame hop in samples (10 ms).
* `winsize`: frame length `N` in samples (64 ms, at least two periods of `pitchrange[1]`).
* `wintype = Hamming`: analysis window type, see [`make_window`](@ref).
* `cutoff = 4000`: upper frequency of the log grid in Hz (at least `pitchrange[2]`, at
  most `sr / 2 - 1`).
* `alpha = 10`, `beta = 0.5`, `gamma = 1.8`: filter span, start and peak
  sharpness (`gamma > 1`).
* `voicing_thresh = 0.3`: minimum voicing strength of a voiced frame.
"""
function _calc_pitch(
    ::Type{Pef},
    data::Vector{T},
    sr::Int;
    pitchrange::Tuple{Int,Int}=(50, 400),
    winstep::Int=round(Int, 0.01 * sr),
    winsize::Int=_default_window(sr, pitchrange[1]),
    wintype::Type{<:AbstractWindow}=Hamming,
    cutoff::Real=4000,
    alpha::Real=10,
    beta::Real=0.5,
    gamma::Real=1.8,
    voicing_thresh::Real=0.3
) where {T<:AbstractFloat}
    setup = PefSetup{T}(sr, pitchrange, winstep, winsize, wintype, cutoff, alpha, beta,
        gamma, voicing_thresh)
    thresh = setup.voicing_thresh

    logf, bw, filt, offset, lags = _pef_grid(setup)
    win = make_window(T, wintype, winsize, true)
    buf = zeros(T, 2winsize)
    X = Vector{Complex{T}}(undef, winsize + 1)
    P = Vector{T}(undef, winsize + 1)
    Pi = Vector{T}(undef, 2winsize)
    plan = plan_rfft(buf)

    f0, voiced, voicing = _track_frames(data, winstep, winsize) do frame
        _frame_mag!(P, buf, X, plan, frame, win)
        P .= abs2.(P)
        f, score = _pef_frame(Pi, P, logf, bw, filt, offset, lags, sr)
        _threshold_voicing(f, score, thresh), score
    end

    return _pitch_track(f0, voiced, voicing, data, setup)
end
