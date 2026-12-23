# ---------------------------------------------------------------------------------------- #
#                                  praat harmonicity                                       #
# ---------------------------------------------------------------------------------------- #
# Praat's harmonics-to-noise ratio, `Sound: To Harmonicity (cc)...` and
# `Sound: To Harmonicity (ac)...` (Sound_to_Harmonicity.cpp), ported from JuliaPraat
# (harmonicity.jl, pitch.jl, utils/numerics.jl). The periodicity analysis is Praat's pitch
# analysis with an accurate window, the ceiling at the Nyquist frequency and no path-finder
# costs; the normalized correlation `r` of the best candidate gives
# `HNR = 10 log10(r / (1 - r))` dB.
#
# Computed in Float64 whatever the signal type: locating an interpolated correlation peak
# of a Float32 signal is only accurate to about sqrt(eps(Float32)).
#
# Needs the helpers of praat_pulses.jl (axis) and formants_praat.jl (sinc interpolation,
# Gaussian window).

# ---------------------------------------------------------------------------------------- #
#                                        methods                                           #
# ---------------------------------------------------------------------------------------- #
# Praat's four periodicity methods. Harmonicity uses the two accurate ones; the pitch
# algorithms PraatAc and PraatCc (src/pitch/algos/praat.jl) use all four.
struct _PrCc end          # CcAccurate: forward cross-correlation, deep interpolation
struct _PrAc end          # AcGaussian: autocorrelation under a Gaussian window
struct _PrCcNormal end    # CcNormal: Praat's `To Pitch (cc)`
struct _PrAcHanning end   # AcHanning: Praat's `To Pitch (ac)`
const _PrAcMethod = Union{_PrAc,_PrAcHanning}
const _PrCcMethod = Union{_PrCc,_PrCcNormal}

_pr_harmonicity_method(m::Symbol) =
    m === :cc ? _PrCc() : m === :ac ? _PrAc() :
    throw(ArgumentError("method must be :cc or :ac, got :$m"))

# the Gaussian window is physically twice as long
@inline _pr_window_factor(::_PrAc) = 2.0
@inline _pr_window_factor(::Any) = 1.0
# part of the window over which the correlation is interpolated
@inline _pr_interpolation_depth(::_PrAc) = 0.25
@inline _pr_interpolation_depth(::_PrAcHanning) = 0.5
@inline _pr_interpolation_depth(::_PrCcMethod) = 1.0
# duration of sound each frame needs: the cross-correlation reaches one longest period
# beyond the window
@inline _pr_framing(::_PrAcMethod, pitch_floor::Float64, dt_window::Float64) = dt_window
@inline _pr_framing(::_PrCcMethod, pitch_floor::Float64, dt_window::Float64) =
    1.0 / pitch_floor + dt_window
# depth of the sinc interpolation that refines the candidates
@inline _pr_brent_depth(::Union{_PrAcHanning,_PrCcNormal}) = 70
@inline _pr_brent_depth(::Union{_PrAc,_PrCc}) = 700
# Praat refines only the voiced candidates of the Hanning method, every one otherwise
@inline _pr_refine(::_PrAcHanning, frequency::Float64) = frequency > 0.0
@inline _pr_refine(::Any, ::Float64) = true
# analysis window of the autocorrelation methods
_pr_analysis_window(::_PrAc, n::Int) = _pr_gaussian_window(n)
_pr_analysis_window(::_PrAcHanning, n::Int) =
    [0.5 - 0.5 * cos(2π * i / (n + 1)) for i in 1:n]

# One candidate of a frame: frequency (Hz, 0 for the unvoiced one) and strength.
struct _PrCand
    frequency::Float64
    strength::Float64
end

# ---------------------------------------------------------------------------------------- #
#                                 peak refinement (Brent)                                  #
# ---------------------------------------------------------------------------------------- #
# Praat's NUMminimize_brent: Brent's one-dimensional minimization on [a, b].
function _pr_minimize_brent(f::F, a::Float64, b::Float64, tol::Float64) where {F}
    golden = 1 - 0.6180339887498948482045868343656381177203
    sqrt_epsilon = sqrt(eps(Float64))
    v = a + golden * (b - a)
    fv = f(v)
    x = w = v
    fx = fw = fv
    for _ in 1:60
        middle_range = (a + b) / 2
        tol_act = sqrt_epsilon * abs(x) + tol / 3
        range = b - a
        abs(x - middle_range) + range / 2 ≤ 2 * tol_act && return x, fx
        # golden-section step, replaced by a parabolic step when that one is acceptable
        new_step = golden * (x < middle_range ? b - x : a - x)
        if abs(x - w) ≥ tol_act
            t = (x - w) * (fx - fv)
            q = (x - v) * (fx - fw)
            p = (x - v) * q - (x - w) * t
            q = 2 * (q - t)
            if q > 0
                p = -p
            else
                q = -q
            end
            if abs(p) < abs(new_step * q) && p > q * (a - x + 2 * tol_act) &&
               p < q * (b - x - 2 * tol_act)
                new_step = p / q
            end
        end
        abs(new_step) < tol_act && (new_step = new_step > 0 ? tol_act : -tol_act)
        t = x + new_step
        ft = f(t)
        if ft ≤ fx
            t < x ? (b = x) : (a = x)
            v, w, x = w, x, t
            fv, fw, fx = fw, fx, ft
        else
            t < x ? (a = t) : (b = t)
            if ft ≤ fw || w == x
                v, w = w, t
                fv, fw = fw, ft
            elseif ft ≤ fv || v == x || v == w
                v, fv = t, ft
            end
        end
    end
    return x, fx
end

# Praat's NUMimproveExtremum with sinc interpolation of `depth`, for a maximum:
# (value, real index) of the peak of `y` near index `ixmid`.
function _pr_improve_maximum(y::Vector{Float64}, ixmid::Int, depth::Int=700)
    n = length(y)
    ixmid ≤ 1 && return y[1], 1.0
    ixmid ≥ n && return y[n], Float64(n)
    xbest, fbest = _pr_minimize_brent(x -> -_pr_interpolate_sinc(y, x, depth),
        Float64(ixmid - 1), Float64(ixmid + 1), 1e-10)
    return -fbest, xbest
end

# ---------------------------------------------------------------------------------------- #
#                                 periodicity analysis                                     #
# ---------------------------------------------------------------------------------------- #
# Constants of one analysis, shared by every frame (Praat's names).
struct _PrFrameParams{M}
    method::M
    pitch_floor::Float64
    max_candidates::Int
    voicing_threshold::Float64
    octave_cost::Float64
    dt_window::Float64
    nsamp_window::Int
    halfnsamp_window::Int
    maximum_lag::Int
    nsamp_period::Int
    halfnsamp_period::Int
    brent_ixmax::Int
    global_peak::Float64
end

# Scratch memory of the autocorrelation method: the Gaussian window and its normalized
# autocorrelation, the zero-padded frame, its spectrum and autocorrelation, FFT plans.
struct _PrAcBuffer{P1,P2}
    window::Vector{Float64}
    window_r::Vector{Float64}
    frame::Vector{Float64}
    spectrum::Vector{ComplexF64}
    ac::Vector{Float64}
    forward::P1
    backward::P2
end

function _pr_buffer(method::_PrAcMethod, nsamp_window::Int)
    # the FFT must hold the window plus the interpolated part of the correlation
    nsamp_fft = 1
    while nsamp_fft < nsamp_window * (1 + _pr_interpolation_depth(method))
        nsamp_fft *= 2
    end
    window = _pr_analysis_window(method, nsamp_window)
    frame = zeros(nsamp_fft)
    spectrum = zeros(ComplexF64, nsamp_fft ÷ 2 + 1)
    forward = plan_rfft(frame)
    backward = plan_irfft(spectrum, nsamp_fft)
    frame[1:nsamp_window] .= window
    mul!(spectrum, forward, frame)
    @inbounds for k in eachindex(spectrum)
        spectrum[k] = abs2(spectrum[k])
    end
    window_r = backward * spectrum
    w1 = window_r[1]
    @inbounds for i in 2:nsamp_window
        window_r[i] /= w1
    end
    window_r[1] = 1.0
    fill!(frame, 0.0)
    return _PrAcBuffer(window, window_r, frame, spectrum, zeros(nsamp_fft), forward,
        backward)
end

# the cross-correlation method keeps only the mean-subtracted frame (for the local peak)
_pr_buffer(::_PrCcMethod, nsamp_window::Int) = zeros(nsamp_window)

# The frame starting at `start_sample` minus the local mean (windowed and zero-padded for
# the autocorrelation method).
function _pr_fill_frame!(buffer::_PrAcBuffer, x::Vector{Float64}, start_sample::Int,
    local_mean::Float64, nsamp_window::Int)
    frame = buffer.frame
    nx = length(x)
    @inbounds for j in 1:nsamp_window
        i = start_sample + j - 1
        frame[j] = (1 ≤ i ≤ nx ? x[i] - local_mean : 0.0) * buffer.window[j]
    end
    @inbounds for j in nsamp_window+1:length(frame)
        frame[j] = 0.0
    end
    return frame
end

function _pr_fill_frame!(frame::Vector{Float64}, x::Vector{Float64}, start_sample::Int,
    local_mean::Float64, nsamp_window::Int)
    nx = length(x)
    @inbounds for j in 1:nsamp_window
        i = start_sample + j - 1
        frame[j] = 1 ≤ i ≤ nx ? x[i] - local_mean : 0.0
    end
    return frame
end

# Normalized autocorrelation of the windowed frame into `y` (r[lag] == y[lag + B + 1]),
# divided by the window's own autocorrelation.
function _pr_correlate!(y::Vector{Float64}, buffer::_PrAcBuffer, ::Vector{Float64},
    ::_PrAxis, ::Float64, ::Float64, fp::_PrFrameParams)
    mul!(buffer.spectrum, buffer.forward, buffer.frame)
    @inbounds for k in eachindex(buffer.spectrum)
        buffer.spectrum[k] = abs2(buffer.spectrum[k])
    end
    mul!(buffer.ac, buffer.backward, buffer.spectrum)
    ac = buffer.ac
    B = fp.brent_ixmax
    y[B+1] = 1.0
    @inbounds for i in 1:B
        r = ac[i+1] / (ac[1] * buffer.window_r[i+1])
        y[B+1+i] = r
        y[B+1-i] = r
    end
    return y
end

# Forward cross-correlation of the window with the stretch `lag` samples later,
# normalized by both energies (running sum for the lagged one), into `y` as above.
function _pr_correlate!(y::Vector{Float64}, ::Vector{Float64}, x::Vector{Float64},
    axis::_PrAxis, t::Float64, local_mean::Float64, fp::_PrFrameParams)
    nsamp_window = fp.nsamp_window
    B = fp.brent_ixmax
    start_time = t - 0.5 * (1.0 / fp.pitch_floor + fp.dt_window)
    first_sample = max(1, _pr_low_index(axis, start_time))
    local_span = min(fp.maximum_lag + nsamp_window, axis.nx + 1 - first_sample)
    local_maximum_lag = local_span - nsamp_window
    offset = first_sample - 1
    sumx2 = 0.0
    @inbounds for i in 1:nsamp_window
        v = x[offset+i] - local_mean
        sumx2 += v * v
    end
    sumy2 = sumx2
    y[B+1] = 1.0
    @inbounds for i in 1:local_maximum_lag
        y0 = x[offset+i] - local_mean
        yz = x[offset+i+nsamp_window] - local_mean
        sumy2 += yz * yz - y0 * y0
        product = 0.0
        for j in 1:nsamp_window
            product += (x[offset+j] - local_mean) * (x[offset+i+j] - local_mean)
        end
        # the running sum can drift just below zero over (near-)silent stretches
        denom = sumx2 * sumy2
        r = denom > 0.0 ? product / sqrt(denom) : 0.0
        y[B+1+i] = r
        y[B+1-i] = r
    end
    return y
end

# Praat's Sound_into_PitchFrame: (candidates, intensity) of the frame centred at `t`, the
# unvoiced candidate first (harmonicity runs it with voicing threshold and octave cost 0).
function _pr_pitch_frame(x::Vector{Float64}, axis::_PrAxis, t::Float64,
    fp::_PrFrameParams, buffer, y::Vector{Float64}, imax::Vector{Int})
    nx = axis.nx
    dx = axis.dx
    B = fp.brent_ixmax
    nsamp_window = fp.nsamp_window
    left_sample = _pr_low_index(axis, t)
    right_sample = left_sample + 1

    # local mean, over one longest period to both sides
    s0 = max(1, right_sample - fp.nsamp_period)
    s1 = min(nx, left_sample + fp.nsamp_period)
    local_mean = 0.0
    @inbounds for i in s0:s1
        local_mean += x[i]
    end
    local_mean /= 2 * fp.nsamp_period

    frame = _pr_fill_frame!(buffer, x, right_sample - fp.halfnsamp_window, local_mean,
        nsamp_window)

    # local peak, over half a longest period to both sides
    local_peak = 0.0
    j0 = max(1, fp.halfnsamp_window + 1 - fp.halfnsamp_period)
    j1 = min(nsamp_window, fp.halfnsamp_window + fp.halfnsamp_period)
    @inbounds for j in j0:j1
        local_peak = max(local_peak, abs(frame[j]))
    end
    intensity = local_peak > fp.global_peak ? 1.0 : local_peak / fp.global_peak

    candidates = [_PrCand(0.0, 0.0)]
    local_peak == 0.0 && return candidates, intensity

    _pr_correlate!(y, buffer, x, axis, t, local_mean, fp)

    # the strongest maxima of the correlation become candidates
    imax[1] = 0
    maxn = fp.max_candidates
    @inbounds for i in 2:min(fp.maximum_lag, B)-1
        ri = y[B+1+i]
        rm = y[B+i]
        rp = y[B+2+i]
        (ri > 0.5 * fp.voicing_threshold && ri > rm && ri ≥ rp) || continue
        # parabolic estimate of the peak, its strength from the sinc interpolation
        dr = 0.5 * (rp - rm)
        d2r = 2.0 * ri - rm - rp
        freq_max = 1.0 / dx / (i + dr / d2r)
        strength_max = _pr_interpolate_sinc(y, 1.0 / dx / freq_max + B + 1, 30)
        strength_max > 1.0 && (strength_max = 1.0 / strength_max)
        # a free place, or the place of the weakest candidate if it is weaker
        place = 0
        if length(candidates) < maxn
            push!(candidates, _PrCand(0.0, 0.0))
            place = length(candidates)
        else
            weakest = 2.0
            for iweak in 2:maxn
                c = candidates[iweak]
                s = c.strength - fp.octave_cost * log2(fp.pitch_floor / c.frequency)
                if s < weakest
                    weakest = s
                    place = iweak
                end
            end
            if strength_max - fp.octave_cost * log2(fp.pitch_floor / freq_max) ≤ weakest
                place = 0
            end
        end
        if place != 0
            candidates[place] = _PrCand(freq_max, strength_max)
            imax[place] = i
        end
    end

    # second pass: refine every candidate by maximizing the sinc interpolation
    @inbounds for i in 2:length(candidates)
        _pr_refine(fp.method, candidates[i].frequency) || continue
        depth = candidates[i].frequency > 0.3 / dx ? 700 : _pr_brent_depth(fp.method)
        ymid, xmid = _pr_improve_maximum(y, imax[i] + B + 1, depth)
        xmid -= B + 1
        ymid > 1.0 && (ymid = 1.0 / ymid)
        candidates[i] = _PrCand(1.0 / dx / xmid, ymid)
    end
    return candidates, intensity
end

# Praat's Pitch_pathFinder: the Viterbi search for the cheapest path through the
# candidates; the chosen candidate of each frame is moved to the front. The costs are
# defined for a time step of 10 ms and scaled to `dt`. Harmonicity runs it with voicing
# threshold and every cost 0, which leaves, frame by frame, the voiced strengths against
# the unvoiced strength `max(0, 2 - intensity / silence_threshold)`.
function _pr_path_finder!(candidates::Vector{Vector{_PrCand}}, intensity::Vector{Float64},
    dt::Float64, silence_threshold::Float64, voicing_threshold::Float64,
    octave_cost::Float64, octave_jump_cost::Float64, voiced_unvoiced_cost::Float64,
    ceiling::Float64)
    nframes = length(candidates)
    nframes == 0 && return candidates
    maxn = maximum(length, candidates)
    voiced(f) = f > 0 && f < ceiling
    correction = 0.01 / dt
    octave_jump_cost *= correction
    voiced_unvoiced_cost *= correction
    delta = zeros(maxn, nframes)
    psi = zeros(Int, maxn, nframes)
    # local scores: the unvoiced strength for the unvoiced candidate, the strength minus
    # the octave cost for the voiced ones
    @inbounds for iframe in 1:nframes
        u = silence_threshold ≤ 0 ? 0.0 :
            2.0 - intensity[iframe] / (silence_threshold / (1.0 + voicing_threshold))
        u = voicing_threshold + max(0.0, u)
        for (icand, c) in enumerate(candidates[iframe])
            delta[icand, iframe] = voiced(c.frequency) ?
                c.strength - octave_cost * log2(ceiling / c.frequency) : u
        end
    end
    # forward pass: best predecessor of every candidate
    @inbounds for iframe in 2:nframes
        prev = candidates[iframe-1]
        cur = candidates[iframe]
        for icand2 in eachindex(cur)
            f2 = cur[icand2].frequency
            v2 = voiced(f2)
            best = -1e30
            place = 0
            for icand1 in eachindex(prev)
                f1 = prev[icand1].frequency
                v1 = voiced(f1)
                transition = !v2 ? (v1 ? voiced_unvoiced_cost : 0.0) :
                             !v1 ? voiced_unvoiced_cost :
                             octave_jump_cost * abs(log2(f1 / f2))
                value = delta[icand1, iframe-1] - transition + delta[icand2, iframe]
                if value > best
                    best = value
                    place = icand1
                end
            end
            delta[icand2, iframe] = best
            psi[icand2, iframe] = place
        end
    end
    # backtrack from the best end point
    place = 1
    best = delta[1, nframes]
    @inbounds for icand in 2:length(candidates[nframes])
        if delta[icand, nframes] > best
            place = icand
            best = delta[icand, nframes]
        end
    end
    @inbounds for iframe in nframes:-1:1
        c = candidates[iframe]
        c[1], c[place] = c[place], c[1]
        place = psi[place, iframe]
    end
    return candidates
end

# Praat's HNR of a normalized correlation r, clipped at ±150 dB.
@inline _pr_strength_to_hnr(r::Float64) =
    r ≤ 1e-15 ? -150.0 : r > 1.0 - 1e-15 ? 150.0 : 10.0 * log10(r / (1.0 - r))

# Praat's Sound_to_Harmonicity_cc / _ac: (time, hnr), the frame centres (s) and the HNR
# per frame (dB, −200 for silent frames).
function _pr_harmonicity(x::Vector{Float64}, sr::Float64, method, time_step::Float64,
    pitch_floor::Float64, silence_threshold::Float64, periods_per_window::Float64)
    axis = _pr_sound_axis(length(x), sr)
    dx = axis.dx
    ceiling = 0.5 / dx
    maxncand = max(15, floor(Int, ceiling / pitch_floor))
    # window geometry; Praat takes half the window one sample short
    periods = periods_per_window * _pr_window_factor(method)
    dt_window = periods / pitch_floor
    halfnsamp_window = floor(Int, dt_window / dx) ÷ 2 - 1
    nsamp_window = 2halfnsamp_window
    framing = _pr_framing(method, pitch_floor, dt_window)
    halfnsamp_window ≥ 2 || throw(ArgumentError("the analysis window ($dt_window s) is " *
        "too short for the sampling frequency $sr Hz"))
    duration = axis.nx * dx
    duration ≥ framing || throw(ArgumentError("the sound ($duration s) is shorter than " *
        "the harmonicity analysis window ($framing s)"))
    nsamp_period = floor(Int, 1.0 / dx / pitch_floor)
    maximum_lag = min(floor(Int, nsamp_window / periods) + 2, nsamp_window)

    # Praat's Sampled_shortTermAnalysis: as many frames as fit, centred in the sound
    nframes = floor(Int, (duration - framing) / time_step) + 1
    mid = axis.x1 - 0.5 * dx + 0.5 * duration
    t1 = mid - 0.5 * (nframes * time_step) + 0.5 * time_step
    time = [t1 + (i - 1) * time_step for i in 1:nframes]

    # largest deviation from the mean, the reference of the silence decision
    mean_x = sum(x) / length(x)
    global_peak = 0.0
    @inbounds for v in x
        global_peak = max(global_peak, abs(v - mean_x))
    end
    global_peak == 0.0 && return time, fill(-200.0, nframes)

    brent_ixmax = floor(Int, nsamp_window * _pr_interpolation_depth(method))
    fp = _PrFrameParams(method, pitch_floor, maxncand, 0.0, 0.0, dt_window, nsamp_window,
        halfnsamp_window, maximum_lag, nsamp_period, nsamp_period ÷ 2 + 1, brent_ixmax,
        global_peak)
    buffer = _pr_buffer(method, nsamp_window)
    y = zeros(2brent_ixmax + 1)
    imax = zeros(Int, maxncand)
    candidates = Vector{Vector{_PrCand}}(undef, nframes)
    intensity = Vector{Float64}(undef, nframes)
    for i in 1:nframes
        candidates[i], intensity[i] = _pr_pitch_frame(x, axis, time[i], fp, buffer, y, imax)
    end
    _pr_path_finder!(candidates, intensity, time_step, silence_threshold, 0.0, 0.0, 0.0, 0.0,
        ceiling)

    hnr = Vector{Float64}(undef, nframes)
    @inbounds for i in 1:nframes
        best = candidates[i][1]
        hnr[i] = best.frequency == 0.0 ? -200.0 : _pr_strength_to_hnr(best.strength)
    end
    return time, hnr
end

"""
    harmonicity_praat(data, sr::Int; method=:cc, time_step=0.01, pitch_floor=75.0,
                      silence_threshold=0.1, periods_per_window) -> (time, hnr)
    harmonicity_praat(data, pitch::Pitch; kwargs...) -> (time, hnr)

Praat's harmonics-to-noise ratio of `data` at `sr` Hz, per frame:
`Sound: To Harmonicity (cc)...` (`method = :cc`, Praat's recommendation and the one
its voice report uses) or `Sound: To Harmonicity (ac)...` (`method = :ac`).

Every `time_step` s, Praat's periodicity analysis (cross-correlation, or
autocorrelation under a Gaussian window) over `periods_per_window` periods of
`pitch_floor` (1.0 for `:cc`, 4.5 for `:ac`, which needs at least 3) finds the best
normalized correlation `r` of the frame, searched up to the Nyquist frequency, and
`HNR = 10 log10(r / (1 - r))` dB (clipped at ±150 dB). Frames whose local peak is too
low against `silence_threshold` (relative to the largest peak of the sound) are silent,
marked `-200` dB as in Praat.

Returns a named tuple: `time`, the frame centres in s (Praat's convention, sample `i` at
`(i - 0.5) / sr`), and `hnr`, the HNR per frame in dB.

The `Pitch` method takes `sr` from the track and `pitch_floor` from its search range,
`pitchrange[1]`. The analysis does not use the track's f0: Praat's harmonicity runs its
own periodicity analysis.

See also [`hnr`](@ref), the HNR at the f0 of a pitch track.

# References
- P. Boersma (1993), "Accurate short-term analysis of the fundamental frequency and the
  harmonics-to-noise ratio of a sampled sound", *Proceedings of the Institute of
  Phonetic Sciences* 17: 97–110.
- P. Boersma and D. Weenink, *Praat: doing phonetics by computer*,
  `Sound: To Harmonicity (cc)...`.
"""
function harmonicity_praat(
    data::AbstractVector{<:Real},
    sr::Int;
    method::Symbol=:cc,
    time_step::Real=0.01,
    pitch_floor::Real=75.0,
    silence_threshold::Real=0.1,
    periods_per_window::Real=method === :ac ? 4.5 : 1.0
)
    m = _pr_harmonicity_method(method)
    sr > 0 || throw(ArgumentError("sampling rate sr must be positive, got $sr"))
    isempty(data) && throw(ArgumentError("data must not be empty"))
    time_step > 0 || throw(ArgumentError("time_step must be positive, got $time_step"))
    pitch_floor > 0 || throw(ArgumentError("pitch_floor must be positive, got $pitch_floor"))
    isfinite(silence_threshold) || throw(ArgumentError("silence_threshold must be " *
        "finite, got $silence_threshold"))
    periods_per_window ≥ (m isa _PrAc ? 3 : 0) && periods_per_window > 0 ||
        throw(ArgumentError("periods_per_window must be positive (≥ 3 for :ac), got " *
            "$periods_per_window"))
    time, hnr = _pr_harmonicity(convert(Vector{Float64}, data), Float64(sr), m,
        Float64(time_step), Float64(pitch_floor), Float64(silence_threshold),
        Float64(periods_per_window))
    return (; time, hnr)
end

function harmonicity_praat(data::AbstractVector{<:Real}, pitch::Pitch; kwargs...)
    sr::Int = pitch.setup.sr
    return harmonicity_praat(data, sr; pitch_floor=pitch.setup.pitchrange[1], kwargs...)
end

harmonicity_praat(audio::AudioFile; kwargs...) =
    harmonicity_praat(get_data(audio), get_sr(audio); kwargs...)
harmonicity_praat(audio::AudioFile, pitch::Pitch; kwargs...) =
    harmonicity_praat(get_data(audio), pitch; kwargs...)
