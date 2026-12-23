# Spatial pitch network, SPINET (Cohen, Grossberg & Wyse 1995).
#
# Simplified from Praat's `Sound: To Pitch (SPINET)...` (see src/pitch/pitch_spinet.jl), on
# the frame layout of the other spectral estimators: the gammatone filter bank is applied
# in the frequency domain to each frame's power spectrum (Praat convolves the whole signal
# with every filter), the filter outputs are mapped linearly (not by spline) onto the log2
# axis, one candidate per frame and no path finder. Unlike Praat, the gammatone response is
# the textbook one (Praat swaps its frequency and bandwidth) and the lateral kernels are
# measured in Hz bandwidths (Praat's are 2π times wider), so harmonics stay resolved. The
# back end is that of `Shs` (shs.jl), with SPINET's harmonic weights and only local maxima
# as candidates; voicing is the same period correlation.

# ---------------------------------------------------------------------------------------- #
#                                         setup                                            #
# ---------------------------------------------------------------------------------------- #
struct SpinetSetup{T<:AbstractFloat} <: AbstractSetup{T}
    sr::Int
    pitchrange::Tuple{Int,Int}
    winstep::Int
    winsize::Int
    wintype::Type{<:AbstractWindow}
    filter_range::Tuple{Int,Int}
    nfilters::Int
    points_per_octave::Int
    voicing_thresh::T

    function SpinetSetup{T}(
        sr::Int,
        pitchrange::Tuple{Int,Int},
        winstep::Int,
        winsize::Int,
        wintype::Type{<:AbstractWindow},
        filter_range::Tuple{Int,Int},
        nfilters::Int,
        points_per_octave::Int,
        voicing_thresh::Real
    ) where {T<:AbstractFloat}
        _check_args(Spinet, sr, pitchrange, winstep, winsize, filter_range, nfilters,
            points_per_octave, voicing_thresh)
        new{T}(sr, pitchrange, winstep, winsize, wintype, filter_range, nfilters,
            points_per_octave, voicing_thresh)
    end
end

struct Spinet <: AbstractPitchAlgo end

# ---------------------------------------------------------------------------------------- #
#                                           show                                           #
# ---------------------------------------------------------------------------------------- #
function Base.show(io::IO, s::SpinetSetup{T}) where T
    print(io, "SpinetSetup{$T}(sr=$(s.sr) Hz, f0 $(s.pitchrange[1])-$(s.pitchrange[2]) Hz, " *
        "winstep=$(s.winstep), winsize=$(s.winsize), nfilters=$(s.nfilters))")
end

function Base.show(io::IO, ::MIME"text/plain", s::SpinetSetup{T}) where T
    println(io, "SpinetSetup{$T}")
    println(io, "  Analysis:")
    println(io, "    Sample rate:         $(s.sr) Hz")
    println(io, "    f0 range:            $(s.pitchrange[1]) - $(s.pitchrange[2]) Hz")
    println(io, "    Hop size:            $(s.winstep) samples")
    println(io, "    Window size:         $(s.winsize) samples")
    println(io, "    Window type:         $(s.wintype)")
    println(io, "    Points per octave:   $(s.points_per_octave)")
    println(io, "  Filter bank:")
    println(io, "    Range:               $(s.filter_range[1]) - $(s.filter_range[2]) Hz")
    println(io, "    Filters:             $(s.nfilters)")
    println(io, "  Voicing:")
    print(io,   "    Threshold:           $(s.voicing_thresh)")
end

# ---------------------------------------------------------------------------------------- #
#                                         utils                                            #
# ---------------------------------------------------------------------------------------- #
function _check_args(
    ::Type{Spinet},
    sr::Int,
    pitchrange::Tuple{Int,Int},
    winstep::Int,
    winsize::Int,
    filter_range::Tuple{Int,Int},
    nfilters::Int,
    points_per_octave::Int,
    voicing_thresh::Real
)
    _check_frame_args(sr, pitchrange, winstep, winsize)
    0 < filter_range[1] < filter_range[2] || throw(ArgumentError("need 0 < " *
        "filter_range[1] < filter_range[2], got filter_range=$filter_range"))
    filter_range[1] < min(pitchrange[2], sr / 2) || throw(ArgumentError("filter_range[1] " *
        "must be below pitchrange[2] and sr/2, got $(filter_range[1]) Hz"))
    nfilters ≥ 2 || throw(ArgumentError("nfilters must be at least 2, got $nfilters"))
    points_per_octave ≥ 1 || throw(ArgumentError("points_per_octave must be positive, " *
        "got $points_per_octave"))
    0 ≤ voicing_thresh ≤ 1 || throw(ArgumentError("voicing_thresh must be in [0, 1]"))
    return nothing
end

# ERB rate of `f` Hz and its inverse (Praat's NUMhertzToErb, NUMerbToHertz).
_erb_rate(f) = 11.17 * log((f + 312) / (f + 14680)) + 43
function _erb_hz(e)
    d = exp((e - 43) / 11.17)
    return (14680d - 312) / (1 - d)
end

# On-centre off-surround kernel of SPINET (order-4 gammatone shape).
@inline _spinet_kernel(x::T) where {T<:AbstractFloat} = inv((1 + x * x)^4)

# Frame-independent part of SPINET for an FFT of `nfft` points.
# - `G` (`nfilters × nbin`): power response of every filter (gammatone of order 4,
#   `[1 + ((f - fc) / bw)²]^-4`, `bw = 1.02 ERB(fc)`) on the bins in use; the filter
#   energy is `bb ⋅ sqrt(G P)`, `bb = (fc / 1 kHz) exp(-fc / 1 kHz)` the ear weighting.
# - `W` (`nfilters × nfilters`): on-centre off-surround interactions, `W' y`.
# - `fidx`, `w0`, `w1`: the log2 axis from `pitchrange[1]` to the highest filter, as in
#   `_shs_grid`, interpolating between filters `fidx[j]` and `fidx[j] + 1`; points below
#   the lowest filter are 0.
# - `shift`, `hw`: harmonic `m` shifts the axis by `shift[m]` points with weight
#   `1 - 0.15 log2 m`, up to the highest filter over `pitchrange[1]`.
# - `ncand`: number of axis points in `pitchrange`.
function _spinet_grid(s::SpinetSetup{T}, nfft::Int) where {T<:AbstractFloat}
    nf = s.nfilters
    ppo = s.points_per_octave
    df = T(s.sr) / nfft
    fmin, fmax = T.(s.pitchrange)

    # filter centres, equally spaced on the ERB scale, and bandwidths
    e1 = _erb_rate(T(s.filter_range[1]))
    e2 = _erb_rate(min(T(s.filter_range[2]), T(s.sr) / 2 - df))
    fc = T[_erb_hz(e1 + (i - 1) * (e2 - e1) / (nf - 1)) for i in 1:nf]
    erb = T[f * (T(6.23e-6) * f + T(93.39e-3)) + T(28.52) for f in fc]

    # gammatone power responses on the bins up to 4 bandwidths above the top filter
    nbin = min(nfft ÷ 2 + 1, ceil(Int, (fc[nf] + 4 * T(1.02) * erb[nf]) / df) + 1)
    G = T[_spinet_kernel(((k - 1) * df - fc[i]) / (T(1.02) * erb[i])) for i in 1:nf, k in 1:nbin]
    bb = T[(f / 1000) * exp(-f / 1000) for f in fc]

    # lateral interactions, frequency differences in bandwidths of 1.02 ERB (Praat divides
    # by the bandwidth in rad/s, 2π ⋅ 1.02 ERB, which widens both kernels 2π times)
    W = Matrix{T}(undef, nf, nf)
    exc = Vector{T}(undef, nf)
    inh = Vector{T}(undef, nf)
    for i in 1:nf
        b = T(1.02) * erb[i]
        for k in 1:nf
            r = (fc[k] - fc[i]) / b
            exc[k] = _spinet_kernel(r / T(0.4))
            inh[k] = _spinet_kernel(r / T(0.6))
        end
        sexc, sinh = sum(exc), sum(inh)
        for k in 1:nf
            W[k, i] = exc[k] / sexc - inh[k] / sinh
        end
    end

    # log2 axis, linear interpolation in filter index (filters are uniform in ERB)
    nfreq = floor(Int, ppo * log2(fc[nf] / fmin)) + 1
    ncand = min(floor(Int, ppo * log2(fmax / fmin)) + 1, nfreq)
    fidx = Vector{Int}(undef, nfreq)
    w0 = Vector{T}(undef, nfreq)
    w1 = Vector{T}(undef, nfreq)
    for j in 1:nfreq
        f = fmin * exp2(T(j - 1) / ppo)
        u = (_erb_rate(f) - e1) / (e2 - e1) * (nf - 1)
        k = clamp(floor(Int, u), 0, nf - 2)
        t = u - k
        inside = 0 ≤ u ≤ nf - 1
        fidx[j] = k + 1
        w0[j] = inside ? 1 - t : zero(T)
        w1[j] = inside ? t : zero(T)
    end
    nharm = floor(Int, fc[nf] / fmin)
    shift = [round(Int, ppo * log2(m)) for m in 1:nharm]
    hw = T[1 - T(0.15) * log2(T(m)) for m in 1:nharm]
    keep = findall(>(0), hw)
    return G, bb, W, fidx, w0, w1, shift[keep], hw[keep], ncand, nbin
end

# SPINET of one power spectrum `P` (its first `size(G, 2)` bins) of the raw `frame`:
# (f0, score). `y` and `sp` hold the filter energies before and after the lateral
# interactions, `al` the log2-axis pattern and `S` the harmonic sum over the candidates;
# the score is the correlation of the two periods around the frame centre.
function _spinet_frame(
    P::AbstractVector{T},
    frame::Vector{T},
    y::Vector{T},
    sp::Vector{T},
    al::Vector{T},
    S::Vector{T},
    G::Matrix{T},
    bb::Vector{T},
    W::Matrix{T},
    fidx::Vector{Int},
    w0::Vector{T},
    w1::Vector{T},
    shift::Vector{Int},
    hw::Vector{T},
    ncand::Int,
    s::SpinetSetup{T}
) where {T<:AbstractFloat}
    mul!(y, G, P)
    @. y = bb * sqrt(y)
    mul!(sp, transpose(W), y)
    @. sp = max(sp, zero(T))
    @inbounds for j in eachindex(al)
        k = fidx[j]
        al[j] = w0[j] * sp[k] + w1[j] * sp[k + 1]
    end

    nfreq = length(al)
    @inbounds for i in eachindex(S)
        acc = zero(T)
        for m in eachindex(shift)
            k = i + shift[m]
            k > nfreq && break
            acc += hw[m] * al[k]
        end
        S[i] = acc
    end

    # only local maxima are candidates (as in Praat): with SPINET's slowly decaying
    # weights the sum rises towards the lowest frequencies
    best, bk = zero(T), 0
    @inbounds for i in 2:min(ncand, length(S) - 1)
        (S[i] > S[i - 1] && S[i] ≥ S[i + 1] && S[i] > best) && ((best, bk) = (S[i], i))
    end
    bk === 0 && return T(NaN), zero(T)
    f = T(s.pitchrange[1]) * exp2((_parabolic_peak(S, bk) - 1) / s.points_per_octave)
    return f, _period_correlation(frame, round(Int, s.sr / f))
end

# ---------------------------------------------------------------------------------------- #
#                                         spinet                                           #
# ---------------------------------------------------------------------------------------- #
"""
    PitchTrack(x::Vector{T}, sr::Int, Spinet; kwargs...) -> PitchTrack{T}

Spatial pitch network f0 estimator (Cohen, Grossberg & Wyse 1995; a simplified Praat
`Sound: To Pitch (SPINET)...`). The power spectrum of each frame (multiplied by
`wintype`, FFT of twice its length, rounded up to a power of two) feeds a bank of
`nfilters` order-4 gammatone filters equally spaced on the ERB scale over
`filter_range`; each filter's amplitude, weighted by `(fc / 1 kHz) exp(-fc / 1 kHz)`,
goes through on-centre off-surround interactions between neighbouring filters
(kernels `[1 + (Δf / 0.4 bw)²]^-4` minus `[1 + (Δf / 0.6 bw)²]^-4`, each normalised;
negative results set to 0). The pattern is interpolated on a log2 axis from
`pitchrange[1]` with `points_per_octave` points per octave, and the sum of its copies
shifted down by `log2(m)` and weighted by `1 - 0.15 log2 m` peaks at the fundamental;
the highest local maximum within `pitchrange`, refined by parabolic interpolation, is
the f0.

Voicing: as for `Shs`, the strength is the Pearson correlation between the period
ending at the frame centre and the period starting there (negative values clamped
to 0); frames below `voicing_thresh`, and silent frames, are unvoiced (`f0 = NaN`).
Frame `k` is centred on sample `1 + (k - 1) * winstep`.

# Keyword arguments

* `pitchrange = (50, 400)`: f0 search range in Hz (integers; `pitchrange[2] < sr / 2`).
* `winstep = round(Int, 0.01 * sr)`: frame hop in samples (10 ms).
* `winsize`: frame length in samples (64 ms, at least two periods of `pitchrange[1]`).
* `wintype = Hamming`: analysis window type, see [`make_window`](@ref).
* `filter_range = (70, 5000)`: centres of the lowest and highest filters in Hz (the
  highest is clipped just below `sr / 2`; the lowest must be below `pitchrange[2]`).
* `nfilters = 250`: number of filters, at least 2.
* `points_per_octave = 48`: resolution of the log2 axis.
* `voicing_thresh = 0.52`: minimum voicing strength of a voiced frame.
"""
function _calc_pitch(
    ::Type{Spinet},
    data::Vector{T},
    sr::Int;
    pitchrange::Tuple{Int,Int}=(50, 400),
    winstep::Int=round(Int, 0.01 * sr),
    winsize::Int=_default_window(sr, pitchrange[1]),
    wintype::Type{<:AbstractWindow}=Hamming,
    filter_range::Tuple{Int,Int}=(70, 5000),
    nfilters::Int=250,
    points_per_octave::Int=48,
    voicing_thresh::Real=0.52
) where {T<:AbstractFloat}
    setup = SpinetSetup{T}(sr, pitchrange, winstep, winsize, wintype, filter_range,
        nfilters, points_per_octave, voicing_thresh)
    thresh = setup.voicing_thresh

    nfft = nextpow(2, 2winsize)
    G, bb, W, fidx, w0, w1, shift, hw, ncand, nbin = _spinet_grid(setup, nfft)
    win = make_window(T, wintype, winsize, true)
    buf = zeros(T, nfft)
    X = Vector{Complex{T}}(undef, nfft ÷ 2 + 1)
    P = Vector{T}(undef, nfft ÷ 2 + 1)
    Pv = view(P, 1:nbin)
    y = Vector{T}(undef, nfilters)
    sp = Vector{T}(undef, nfilters)
    al = Vector{T}(undef, length(fidx))
    S = Vector{T}(undef, min(ncand + 1, length(fidx)))
    plan = plan_rfft(buf)

    f0, voiced, voicing = _track_frames(data, winstep, winsize) do frame
        _frame_mag!(P, buf, X, plan, frame, win)
        P .= abs2.(P)
        f, score = _spinet_frame(Pv, frame, y, sp, al, S, G, bb, W, fidx, w0, w1, shift,
            hw, ncand, setup)
        _threshold_voicing(f, score, thresh), score
    end

    return _pitch_track(f0, voiced, voicing, data, setup)
end
