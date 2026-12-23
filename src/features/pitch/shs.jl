# Subharmonic summation (Hermes 1988).
#
# Simplified from Praat's `Sound: To Pitch (shs)...` (see src/pitch/pitch_shs.jl), on the
# frame layout of the other spectral estimators: no resampling (the FFT runs at `sr` and
# only the bins below `cutoff` are used), linear instead of spline interpolation onto the
# log2 axis, one candidate per frame and no path finder.

# ---------------------------------------------------------------------------------------- #
#                                         setup                                            #
# ---------------------------------------------------------------------------------------- #
struct ShsSetup{T<:AbstractFloat} <: AbstractSetup{T}
    sr::Int
    pitchrange::Tuple{Int,Int}
    winstep::Int
    winsize::Int
    wintype::Type{<:AbstractWindow}
    cutoff::T
    harmonics::Int
    compression::T
    points_per_octave::Int
    voicing_thresh::T

    function ShsSetup{T}(
        sr::Int,
        pitchrange::Tuple{Int,Int},
        winstep::Int,
        winsize::Int,
        wintype::Type{<:AbstractWindow},
        cutoff::Real,
        harmonics::Int,
        compression::Real,
        points_per_octave::Int,
        voicing_thresh::Real
    ) where {T<:AbstractFloat}
        _check_args(Shs, sr, pitchrange, winstep, winsize, cutoff, harmonics, compression,
            points_per_octave, voicing_thresh)
        new{T}(sr, pitchrange, winstep, winsize, wintype, cutoff, harmonics, compression,
            points_per_octave, voicing_thresh)
    end
end

struct Shs <: AbstractPitchAlgo end

# ---------------------------------------------------------------------------------------- #
#                                           show                                           #
# ---------------------------------------------------------------------------------------- #
function Base.show(io::IO, s::ShsSetup{T}) where T
    print(io, "ShsSetup{$T}(sr=$(s.sr) Hz, f0 $(s.pitchrange[1])-$(s.pitchrange[2]) Hz, " *
        "winstep=$(s.winstep), winsize=$(s.winsize), harmonics=$(s.harmonics))")
end

function Base.show(io::IO, ::MIME"text/plain", s::ShsSetup{T}) where T
    println(io, "ShsSetup{$T}")
    println(io, "  Analysis:")
    println(io, "    Sample rate:         $(s.sr) Hz")
    println(io, "    f0 range:            $(s.pitchrange[1]) - $(s.pitchrange[2]) Hz")
    println(io, "    Hop size:            $(s.winstep) samples")
    println(io, "    Window size:         $(s.winsize) samples")
    println(io, "    Window type:         $(s.wintype)")
    println(io, "    Cutoff:              $(s.cutoff) Hz")
    println(io, "    Points per octave:   $(s.points_per_octave)")
    println(io, "  Subharmonics:")
    println(io, "    Count:               $(s.harmonics)")
    println(io, "    Compression:         $(s.compression)")
    println(io, "  Voicing:")
    print(io,   "    Threshold:           $(s.voicing_thresh)")
end

# ---------------------------------------------------------------------------------------- #
#                                         utils                                            #
# ---------------------------------------------------------------------------------------- #
function _check_args(
    ::Type{Shs},
    sr::Int,
    pitchrange::Tuple{Int,Int},
    winstep::Int,
    winsize::Int,
    cutoff::Real,
    harmonics::Int,
    compression::Real,
    points_per_octave::Int,
    voicing_thresh::Real
)
    _check_frame_args(sr, pitchrange, winstep, winsize)
    cutoff ≥ pitchrange[2] || throw(ArgumentError("cutoff must be at least " *
        "pitchrange[2] = $(pitchrange[2]) Hz, got $cutoff"))
    harmonics ≥ 1 || throw(ArgumentError("harmonics must be positive, got $harmonics"))
    0 < compression ≤ 1 || throw(ArgumentError("compression must be in (0, 1], " *
        "got $compression"))
    points_per_octave ≥ 1 || throw(ArgumentError("points_per_octave must be positive, " *
        "got $points_per_octave"))
    0 ≤ voicing_thresh ≤ 1 || throw(ArgumentError("voicing_thresh must be in [0, 1]"))
    return nothing
end

# Frame-independent part of the SHS for an FFT of `nfft` points. The log2 axis runs from
# `pitchrange[1]` to the cutoff in steps of 1/`points_per_octave` octave; point `j`
# interpolates linearly between the 1-based bins `bin[j]` and `bin[j] + 1` with weights
# `w0[j]`, `w1[j]`, which also carry the auditory sensitivity
# `0.5 + atan(3 log2(f / 65)) / π` (Praat's curve for a 50 Hz floor). Subharmonic `m`
# is the axis shifted by `shift[m]` points and weighted by `compression^(m - 1)`. The
# first `ncand` points lie in `pitchrange`. `nbin` is the number of bins in use.
function _shs_grid(s::ShsSetup{T}, nfft::Int) where {T<:AbstractFloat}
    ppo = s.points_per_octave
    fmin, fmax = T.(s.pitchrange)
    df = T(s.sr) / nfft
    cut = min(s.cutoff, T(s.sr) / 2 - df)
    nfreq = floor(Int, ppo * log2(cut / fmin)) + 1
    ncand = min(floor(Int, ppo * log2(fmax / fmin)) + 1, nfreq)

    bin = Vector{Int}(undef, nfreq)
    w0 = Vector{T}(undef, nfreq)
    w1 = Vector{T}(undef, nfreq)
    for j in 1:nfreq
        f = fmin * exp2(T(j - 1) / ppo)
        u = f / df
        k = floor(Int, u)
        t = u - k
        a = T(0.5) + atan(3 * log2(f / 65)) / T(π)
        bin[j] = k + 1
        w0[j] = (1 - t) * a
        w1[j] = t * a
    end
    shift = [round(Int, ppo * log2(m)) for m in 1:s.harmonics]
    hw = [s.compression^(m - 1) for m in 1:s.harmonics]
    return bin, w0, w1, shift, hw, ncand, last(bin) + 1
end

# Peak enhancement of `a[1:n]` (Praat's spec_enhance_SHS): zero every bin more than two
# bins away from a local maximum. `posmax` is scratch space.
function _shs_enhance!(a::Vector{T}, n::Int, posmax::Vector{Int}) where {T<:AbstractFloat}
    empty!(posmax)
    @inbounds for i in 1:n
        left = i == 1 ? T(-Inf) : a[i - 1]
        right = i == n ? T(-Inf) : a[i + 1]
        (a[i] > left && a[i] ≥ right) && push!(posmax, i)
    end
    prev = -2
    @inbounds for p in posmax
        for i in prev + 3:p - 3
            a[i] = zero(T)
        end
        prev = p
    end
    @inbounds for i in prev + 3:n
        a[i] = zero(T)
    end
    return a
end

# In-place smoothing of `a[1:n]` with the kernel (1/4, 1/2, 1/4), zero outside.
function _shs_smooth!(a::Vector{T}, n::Int) where {T<:AbstractFloat}
    prev = zero(T)
    @inbounds for i in 1:n
        ai = a[i]
        next = i < n ? a[i + 1] : zero(T)
        a[i] = (prev + 2ai + next) / 4
        prev = ai
    end
    return a
end

# Pearson correlation of the period of `P` samples ending at the centre of `frame` with
# the period starting there (Praat's voicing test); `P` is clipped to the frame.
function _period_correlation(frame::Vector{T}, P::Int) where {T<:AbstractFloat}
    c = length(frame) ÷ 2 + 1
    P = min(P, c - 1, length(frame) - c + 1)
    P ≥ 2 || return zero(T)
    mx = my = zero(T)
    @inbounds for i in 0:P - 1
        mx += frame[c - P + i]
        my += frame[c + i]
    end
    mx /= P
    my /= P
    sxx = syy = sxy = zero(T)
    @inbounds for i in 0:P - 1
        x = frame[c - P + i] - mx
        y = frame[c + i] - my
        sxx += x * x
        syy += y * y
        sxy += x * y
    end
    den = sxx * syy
    return den > zero(T) ? sxy / sqrt(den) : zero(T)
end

# SHS of one magnitude spectrum `mag` of the raw `frame`: (f0, score). `al` holds the
# log2-axis spectrum and `S` the subharmonic sum over the candidates; the score is the
# correlation of the two periods around the frame centre.
function _shs_frame(
    mag::Vector{T},
    frame::Vector{T},
    al::Vector{T},
    S::Vector{T},
    posmax::Vector{Int},
    bin::Vector{Int},
    w0::Vector{T},
    w1::Vector{T},
    shift::Vector{Int},
    hw::Vector{T},
    ncand::Int,
    nbin::Int,
    s::ShsSetup{T}
) where {T<:AbstractFloat}
    _shs_enhance!(mag, nbin, posmax)
    _shs_smooth!(mag, nbin)
    @inbounds for j in eachindex(al)
        k = bin[j]
        al[j] = w0[j] * mag[k] + w1[j] * mag[k + 1]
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

    best, bk = zero(T), 0
    @inbounds for i in 1:ncand
        S[i] > best && ((best, bk) = (S[i], i))
    end
    bk === 0 && return T(NaN), zero(T)
    f = T(s.pitchrange[1]) * exp2((_parabolic_peak(S, bk) - 1) / s.points_per_octave)
    return f, _period_correlation(frame, round(Int, s.sr / f))
end

# ---------------------------------------------------------------------------------------- #
#                                          shs                                             #
# ---------------------------------------------------------------------------------------- #
"""
    PitchTrack(x::Vector{T}, sr::Int, Shs; kwargs...) -> PitchTrack{T}

Subharmonic summation f0 estimator (Hermes 1988; a simplified Praat
`Sound: To Pitch (shs)...`). The magnitude spectrum of each frame (multiplied by
`wintype`, FFT of twice its length, rounded up to a power of two) is peak-enhanced
(bins more than two bins from a local maximum are zeroed), smoothed with
`(1/4, 1/2, 1/4)` and linearly interpolated on a log2 axis from `pitchrange[1]` to
`cutoff` with `points_per_octave` points per octave, weighted by the auditory
sensitivity `0.5 + atan(3 log2(f / 65)) / π`. The sum of `harmonics` copies of it,
copy `m` shifted down by `log2(m)` and weighted by `compression^(m - 1)`, peaks at
the fundamental; the maximum within `pitchrange`, refined by parabolic
interpolation, is the f0.

Voicing: the strength is the Pearson correlation between the period ending at the
frame centre and the period starting there (Praat's test, negative values clamped
to 0); frames below `voicing_thresh`, and silent frames, are unvoiced (`f0 = NaN`).
Frame `k` is centred on sample `1 + (k - 1) * winstep`.

# Keyword arguments

* `pitchrange = (50, 400)`: f0 search range in Hz (integers; `pitchrange[2] < sr / 2`).
* `winstep = round(Int, 0.01 * sr)`: frame hop in samples (10 ms).
* `winsize`: frame length in samples (64 ms, at least two periods of `pitchrange[1]`).
* `wintype = Hamming`: analysis window type, see [`make_window`](@ref).
* `cutoff = 1250`: highest frequency analysed in Hz (at least `pitchrange[2]`; clipped
  just below `sr / 2`).
* `harmonics = 15`: number of subharmonics `m = 1 … harmonics` in the sum.
* `compression = 0.84`: weight ratio of successive subharmonics, in `(0, 1]`.
* `points_per_octave = 48`: resolution of the log2 axis.
* `voicing_thresh = 0.52`: minimum voicing strength of a voiced frame (Praat's value).
"""
function _calc_pitch(
    ::Type{Shs},
    data::Vector{T},
    sr::Int;
    pitchrange::Tuple{Int,Int}=(50, 400),
    winstep::Int=round(Int, 0.01 * sr),
    winsize::Int=_default_window(sr, pitchrange[1]),
    wintype::Type{<:AbstractWindow}=Hamming,
    cutoff::Real=1250,
    harmonics::Int=15,
    compression::Real=0.84,
    points_per_octave::Int=48,
    voicing_thresh::Real=0.52
) where {T<:AbstractFloat}
    setup = ShsSetup{T}(sr, pitchrange, winstep, winsize, wintype, cutoff, harmonics,
        compression, points_per_octave, voicing_thresh)
    thresh = setup.voicing_thresh

    nfft = nextpow(2, 2winsize)
    bin, w0, w1, shift, hw, ncand, nbin = _shs_grid(setup, nfft)
    win = make_window(T, wintype, winsize, true)
    buf = zeros(T, nfft)
    X = Vector{Complex{T}}(undef, nfft ÷ 2 + 1)
    mag = Vector{T}(undef, nfft ÷ 2 + 1)
    al = Vector{T}(undef, length(bin))
    S = Vector{T}(undef, min(ncand + 1, length(bin)))
    posmax = Int[]
    plan = plan_rfft(buf)

    f0, voiced, voicing = _track_frames(data, winstep, winsize) do frame
        _frame_mag!(mag, buf, X, plan, frame, win)
        f, score = _shs_frame(mag, frame, al, S, posmax, bin, w0, w1, shift, hw, ncand,
            nbin, setup)
        _threshold_voicing(f, score, thresh), score
    end

    return _pitch_track(f0, voiced, voicing, data, setup)
end
