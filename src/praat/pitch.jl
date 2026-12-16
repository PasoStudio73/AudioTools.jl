# Pitch analysis: translation of Praat's Sound_to_Pitch.cpp (autocorrelation and
# cross-correlation methods) and Pitch.cpp (Viterbi path finder).
#
# References:
#   P. Boersma (1993): "Accurate short-term analysis of the fundamental frequency and the
#   harmonics-to-noise ratio of a sampled sound."
#   Proc. Institute of Phonetic Sciences 17: 97–110.

abstract type AbstractPitchMethod end

struct PitchAcHanning <: AbstractPitchMethod end
struct PitchAcGauss <: AbstractPitchMethod end
struct PitchFccNormal <: AbstractPitchMethod end
struct PitchFccAccurate <: AbstractPitchMethod end

# cross-correlation (forward) methods vs. autocorrelation methods
_is_fcc(::Type{<:AbstractPitchMethod}) = false
_is_fcc(::Type{<:Union{PitchFccNormal,PitchFccAccurate}}) = true

struct PitchMethod{T<:AbstractFloat}
    brent_depth::Int
    interpolation_depth::T
    periods_per_window::Int

    PitchMethod{T}(::Type{PitchAcHanning}) where T = new(3, 0.5, 3)
    PitchMethod{T}(::Type{PitchAcGauss}) where T = new(4, 0.25, 6)
    PitchMethod{T}(::Type{PitchFccNormal}) where T = new(3, 1.0, 1)
    PitchMethod{T}(::Type{PitchFccAccurate}) where T = new(4, 1.0, 1)
end

get_brent_depth(m::PitchMethod) = m.brent_depth
get_interpolation_depth(m::PitchMethod) = m.interpolation_depth
get_periods_per_window(m::PitchMethod) = m.periods_per_window

# ---------------------------------------------------------------------------------------- #
#                                         setup                                            #
# ---------------------------------------------------------------------------------------- #
struct PitchSetup{T<:AbstractFloat,M<:AbstractPitchMethod}
    sr::T
    method::PitchMethod{T}
    time_step::T
    freq_range::FreqRange
    max_candidates::Int
    silence_threshold::T
    voicing_threshold::T
    octave_cost::T
    octave_jump_cost::T
    voiced_unvoiced_cost::T

    function PitchSetup{T}(
        sr::Real;
        method::Type{M},
        time_step::Real=0.0,
        freq_range::FreqRange=(75,600),
        max_candidates::Int=15,
        silence_threshold::Real=0.03,
        voicing_threshold::Real=0.45,
        octave_cost::Real=0.01,
        octave_jump_cost::Real=0.35,
        voiced_unvoiced_cost::Real=0.14
    ) where {T<:AbstractFloat, M<:AbstractPitchMethod}
    _check_args(freq_range, max_candidates)

    new{T,M}(
        sr,
        PitchMethod{T}(method),
        time_step,
        freq_range,
        max_candidates,
        silence_threshold,
        voicing_threshold,
        octave_cost,
        octave_jump_cost,
        voiced_unvoiced_cost
    )
    end
end

get_method(::PitchSetup{T,M}) where {T,M} = M
get_method_kwargs(s::PitchSetup) =
    s.method.brent_depth, s.method.interpolation_depth ,s.method.periods_per_window

"""
    PitchCandidate(frequency, strength)

One pitch candidate of an analysis frame. A `frequency` of `0` denotes the unvoiced candidate.
"""
struct PitchCandidate
    frequency::Float64
    strength::Float64
end

# ---------------------------------------------------------------------------------------- #
#                                        workspace                                         #
# ---------------------------------------------------------------------------------------- #
# Per-analysis constants and scratch buffers.
struct PitchWorkspace{T<:AbstractFloat,P1,P2}
    # method::Type{M}
    # low_freq::Int
    max_candidates::Int
    voicing_threshold::T
    octave_cost::T
    dt_window::T
    nsamp_window::Int
    halfnsamp_window::Int
    maximum_lag::Int
    nsamp_fft::Int
    nsamp_period::Int
    halfnsamp_period::Int
    brent_ixmax::Int
    brent_depth::Int
    global_peak::T
    window::Vector{T}
    windowR::Vector{T}
    frame::Vector{T}
    spectrum::Vector{ComplexF64}
    ac::Vector{T}
    y::Vector{T}          # y[lag + brent_ixmax + 1] == r[lag]
    imax::Vector{Int}
    fwd::P1
    bwd::P2
end

# ---------------------------------------------------------------------------------------- #
#                                       Pitch struct                                       #
# ---------------------------------------------------------------------------------------- #
"""
    Pitch

Result of [`to_pitch`](@ref). Fields:

- `xmin`, `xmax`: time domain of the analysed signal (s)
- `dt`: time step between frames (s); `time[i] = t1 + (i - 1) * dt`
- `ceiling`: pitch ceiling (Hz); candidates at or above it count as unvoiced
- `max_candidates`: maximum number of candidates per frame
- `time`: frame centre times (s)
- `frequency`: selected F0 per frame in Hz (`0.0` for unvoiced frames, as in Praat)
- `strength`: strength (periodicity, 0–1) of the selected candidate per frame
- `intensity`: relative local peak of each frame (0–1), used for the silence decision
- `candidates`: all candidates per frame; `candidates[i][1]` is the selected path
"""
struct Pitch{T<:AbstractFloat}
    xmin::T
    xmax::T
    time_step::T
    t1::T
    hi_freq::T
    max_candidates::Int
    times::Vector{T}
    frequency::Vector{T}
    strength::Vector{T}
    intensity::Vector{T}
    candidates::Vector{Vector{PitchCandidate}}

    function Pitch(
        ::Type{T},
        xmin::Real,
        xmax::Real,
        time_step::Real,
        t1::Real,
        hi_freq::Real,
        max_candidates::Int,
        times::Vector{<:Real},
        frequency::Vector{<:Real},
        strength::Vector{<:Real},
        intensity::Vector{<:Real},
        candidates::Vector{Vector{PitchCandidate}}
    ) where {T<:AbstractFloat}
        new{T}(
            xmin,
            xmax,
            time_step,
            t1,
            hi_freq,
            max_candidates,
            times,
            frequency,
            strength,
            intensity,
            candidates  
        )
    end
end

function Pitch(
    data::AbstractVector{T},
    setup::PitchSetup{T}
) where {T<:AbstractFloat}
    axis = sound_axis(length(data), setup.sr)
    dx = axis.dx

    # pitch_ceiling, pitch_floor = setup.pitch_ceiling, setup.pitch_floor
    low_freq, hi_freq = get_low(setup.freq_range), get_hi(setup.freq_range)
    method = get_method(setup)
    brent_depth, interpolation_depth, periods_per_window = get_method_kwargs(setup)

    max_candidates = setup.max_candidates < hi_freq / low_freq ?
        floor(Int, hi_freq / low_freq) : setup.max_candidates
    time_step = setup.time_step ≤ zero(T) ?
        periods_per_window / low_freq / T(4) : setup.time_step

    duration = dx * axis.nx

    low_freq < periods_per_window / duration &&
        throw(ArgumentError("to analyse this sound, low_freq must not be less than " *
            "$(periods_per_window / duration) Hz"))

    nsamp_period = floor(Int, one(T) / dx / low_freq)
    halfnsamp_period = nsamp_period ÷ 2 + 1
    hi_freq = min(hi_freq, T(0.5) / dx)

    dt_window = periods_per_window / low_freq
    nsamp_window = floor(Int, dt_window / dx)
    halfnsamp_window = nsamp_window ÷ 2 - 1
    halfnsamp_window < 2 && throw(ArgumentError("analysis window too short"))
    nsamp_window = halfnsamp_window * 2

    maximum_lag = min(floor(Int, nsamp_window / periods_per_window) + 2, nsamp_window)

    nframes, t1 = short_term_analysis(axis, _is_fcc(method) ?
        one(T) / low_freq + dt_window : dt_window, time_step)
    times = frame_times(nframes, time_step, t1)

    mean_data = mean(data)
    global_peak = maximum(d -> abs(d - mean_data), data; init = zero(T))

    if global_peak === zero(T)
        cands = [[PitchCandidate(zero(T), zero(T))] for _ in 1:nframes]
        return Pitch(
            T,
            axis.xmin,
            axis.xmax,
            time_step,
            t1,
            hi_freq,
            max_candidates,
            times,
            zeros(T, nframes),
            zeros(T, nframes),
            zeros(T, nframes),
            cands
        )
    end

    brent_ixmax = floor(Int, nsamp_window * interpolation_depth)

    if _is_fcc(method)
        nsamp_fft = 0
        window = T[]
        windowR = T[]
        frame = zeros(nsamp_window)
        spectrum = ComplexF64[]
        ac = T[]
        forward = nothing; backward = nothing
    else
        nsamp_fft = 1
        while nsamp_fft < nsamp_window * (1 + interpolation_depth)
            nsamp_fft *= 2
        end
        window = method === PitchAcGauss ?
            make_window(T, Gauss, nsamp_window, true) :
            make_window(T, Hanning, nsamp_window, true)

        frame = zeros(nsamp_fft)
        spectrum = zeros(ComplexF64, nsamp_fft ÷ 2 + 1)
        ac = zeros(nsamp_fft)
        fwd = plan_rfft(frame)
        bwd = plan_irfft(spectrum, nsamp_fft)
        # normalized autocorrelation of the window
        frame[1:nsamp_window] .= window
        mul!(spectrum, fwd, frame)
        @inbounds for k in eachindex(spectrum)
            spectrum[k] = abs2(spectrum[k])
        end
        windowR = bwd * spectrum
        w1 = windowR[1]
        @inbounds for i in 2:nsamp_window
            windowR[i] /= w1
        end
        windowR[1] = 1.0
        fill!(frame, 0.0)
    end

    @show length(window)
    @show length(windowR)
    @show length(frame)
    @show length(spectrum)
    @show length(ac)
    @show length(zeros(2 * brent_ixmax + 1))
    @show length(zeros(Int, max_candidates))
    @show typeof(fwd)
    @show typeof(bwd)

    ws = PitchWorkspace{T,typeof(fwd),typeof(bwd)}(
        # method,
        # low_freq,
        max_candidates,
        setup.voicing_threshold,
        setup.octave_cost,
        dt_window,
        nsamp_window,
        halfnsamp_window,
        maximum_lag,
        nsamp_fft,
        nsamp_period,
        halfnsamp_period,
        brent_ixmax,
        brent_depth,
        global_peak,
        window,
        windowR,
        frame,
        spectrum,
        ac,
        zeros(2 * brent_ixmax + 1),
        zeros(Int, max_candidates),
        fwd,
        bwd
    )

    candidates = Vector{Vector{PitchCandidate}}(undef, nframes)
    intensity = Vector{T}(undef, nframes)
    for iframe in 1:nframes
        candidates[iframe], intensity[iframe] = _pitch_frame(data, axis, times[iframe], setup, ws)
    end

    _pitch_path_finder!(
        candidates,
        intensity,
        time_step,
        setup.silence_threshold,
        setup.voicing_threshold,
        setup.octave_cost,
        setup.octave_jump_cost,
        setup.voiced_unvoiced_cost,
        hi_freq,
        false
    )

    frequency = Vector{T}(undef, nframes)
    strength = Vector{T}(undef, nframes)
    @inbounds for i in 1:nframes
        c = candidates[i][1]
        frequency[i] = is_voiced_frequency(c.frequency, hi_freq) ? c.frequency : 0.0
        strength[i] = c.strength
    end
    return Pitch(
        T,
        axis.xmin,
        axis.xmax,
        time_step,
        t1,
        hi_freq,
        max_candidates,
        times,
        frequency,
        strength,
        intensity,
        candidates
    )
end

"""
    to_pitch(
        data,
        sr,
        method=:ac;
        time_step=0.0,
        pitch_floor=75.0,
        pitch_ceiling=600.0,
        max_candidates=15,
        very_accurate=false,
        silence_threshold=0.03,
        voicing_threshold=0.45,
        octave_cost=0.01,
        octave_jump_cost=0.35,
        voiced_unvoiced_cost=0.14
    ) -> Pitch

Pitch (F0) analysis of the samples `data` at sampling frequency `sr` (Hz), following Praat's
`Sound: To Pitch (ac)...` (`method = :ac`, the default, 3 periods per window) or
`Sound: To Pitch (cc)...` (`method = :cc`, forward cross-correlation, 1 period per window).

`time_step = 0` selects Praat's automatic step (0.75/`pitch_floor` for `:ac`,
0.25/`pitch_floor` for `:cc`).
`very_accurate = true` uses a Gaussian window (`:ac`) or the accurate cross-correlation
variant (`:cc`).
The remaining keywords are Praat's path-finder costs.
"""
function Pitch(data::AbstractVector{T}, sr::Real; kwargs...) where {T<:AbstractFloat}
    setup = PitchSetup{T}(sr; kwargs...)
    
    return Pitch(data, setup)
end

Base.length(p::Pitch) = length(p.times)

# ---------------------------------------------------------------------------------------- #
#                                        base show                                         #
# ---------------------------------------------------------------------------------------- #
function Base.show(io::IO, p::Pitch{T}) where T
    nv = count(>(0), p.frequency)
    println(io, "Pitch{$T}:")
    println(io, "  Frames:    $(length(p))")
    println(io, "  Time Step: $(p.time_step) s")
    println(io, "  Voiced:    $(nv)")
    println(io, "  Max Freq:  $(p.hi_freq) Hz")
end
Base.show(io::IO, ::MIME"text/plain", p::Pitch) = show(io, p)

@inline is_voiced_frequency(f::Real, ceiling::Real) = f > 0 && f < ceiling

"Whether frame `i` of `p` is voiced."
isvoiced(p::Pitch, i::Int) = is_voiced_frequency(p.frequency[i], p.ceiling)

"""
    pitch_values(p::Pitch) -> Vector{Float64}

Selected F0 per frame with `NaN` for unvoiced frames.
"""
pitch_values(p::Pitch) = [is_voiced_frequency(f, p.ceiling) ? f : NaN for f in p.frequency]

_pitch_axis(p::Pitch) = SampledAxis(length(p.time), p.dt, p.t1, p.xmin, p.xmax)

"""
    pitch_at(p::Pitch, t; interpolate=true) -> Float64

F0 at time `t` (Praat's `Pitch_getValueAtTime` in Hertz): linear interpolation between
neighbouring voiced frames, `NaN` when unvoiced or outside the time domain.
"""
pitch_at(p::Pitch, t::Real; interpolate::Bool = true) =
    sampled_value_at(pitch_values(p), _pitch_axis(p), t; interpolate = interpolate)

# :ac
# 102.735 ms (25972 allocations: 2.65 MiB)
# 96.673 ms (13843 allocations: 2.28 MiB)
# 4044-element Vector{Float64}:
#  2.149184997401322e-7
#  0.000491947187945394
#  0.016505670655119684
#  0.01477845725027094
#  0.012016738075970012
#  0.006144433501524366
#  0.0044709509117494455
#  0.0009617171528088895
#  ⋮
#  0.002192523499157606
#  0.0012635143106632192
#  0.0015382432601799955
#  0.0011240386723632336
#  0.0017005247932181777
#  0.0015056020744717762
#  0.0013256800610484338
# :cc
# 535.503 ms (79019 allocations: 8.11 MiB)
# 491.163 ms (42618 allocations: 7.00 MiB)

# Analysis of one frame (Praat's Sound_into_PitchFrame); returns (candidates, intensity).
function _pitch_frame(
    data::Vector{Float64},
    axis::SampledAxis,
    t::Float64,
    setup::PitchSetup{T},
    ws::PitchWorkspace
) where {T<:AbstractFloat}
    nx = axis.nx
    dx = axis.dx
    B = ws.brent_ixmax
    y = ws.y
    frame = ws.frame
    nsamp_window = ws.nsamp_window
    left_sample = x_to_low_index(axis, t)
    right_sample = left_sample + 1
    method = get_method(setup)
    low_freq = get_low(setup.freq_range)

    # local mean, one longest period to both sides
    s0 = max(1, right_sample - ws.nsamp_period)
    s1 = min(nx, left_sample + ws.nsamp_period)
    local_mean = 0.0
    @inbounds for i in s0:s1
        local_mean += data[i]
    end
    local_mean /= 2 * ws.nsamp_period

    # copy a window to the frame and subtract the local mean
    start_sample = right_sample - ws.halfnsamp_window
    if !_is_fcc(method)
        @inbounds for j in 1:nsamp_window
            i = start_sample + j - 1
            frame[j] = (1 <= i <= nx ? data[i] - local_mean : 0.0) * ws.window[j]
        end
        @inbounds for j in nsamp_window+1:ws.nsamp_fft
            frame[j] = 0.0
        end
    else
        @inbounds for j in 1:nsamp_window
            i = start_sample + j - 1
            frame[j] = 1 <= i <= nx ? data[i] - local_mean : 0.0
        end
    end

    # local peak, half a longest period to both sides
    local_peak = 0.0
    j0 = max(1, ws.halfnsamp_window + 1 - ws.halfnsamp_period)
    j1 = min(nsamp_window, ws.halfnsamp_window + ws.halfnsamp_period)
    @inbounds for j in j0:j1
        local_peak = max(local_peak, abs(frame[j]))
    end
    intensity = local_peak > ws.global_peak ? 1.0 : local_peak / ws.global_peak

    cands = [PitchCandidate(0.0, 0.0)]
    local_peak == 0.0 && return cands, intensity

    # correlation into y (r[lag] == y[lag + B + 1])
    if _is_fcc(method)
        start_time = t - 0.5 * (1.0 / low_freq + ws.dt_window)
        ss = max(1, x_to_low_index(axis, start_time))
        local_span = min(ws.maximum_lag + nsamp_window, nx + 1 - ss)
        local_maximum_lag = local_span - nsamp_window
        offset = ss - 1
        sumx2 = 0.0
        @inbounds for i in 1:nsamp_window
            v = data[offset+i] - local_mean
            sumx2 += v * v
        end
        sumy2 = sumx2
        y[B+1] = 1.0
        @inbounds for i in 1:local_maximum_lag
            y0 = data[offset+i] - local_mean
            yZ = data[offset+i+nsamp_window] - local_mean
            sumy2 += yZ * yZ - y0 * y0
            product = 0.0
            for j in 1:nsamp_window
                product += (data[offset+j] - local_mean) * (data[offset+i+j] - local_mean)
            end
            r = product / sqrt(sumx2 * sumy2)
            y[B+1+i] = r
            y[B+1-i] = r
        end
    else
        mul!(ws.spectrum, ws.fwd, frame)
        @inbounds for k in eachindex(ws.spectrum)
            ws.spectrum[k] = abs2(ws.spectrum[k])
        end
        mul!(ws.ac, ws.bwd, ws.spectrum)
        ac = ws.ac
        y[B+1] = 1.0
        @inbounds for i in 1:B
            r = ac[i+1] / (ac[1] * ws.windowR[i+1])
            y[B+1+i] = r
            y[B+1-i] = r
        end
    end

    # find the strongest maxima and register them as candidates
    imax = ws.imax
    imax[1] = 0
    maxn = ws.max_candidates
    @inbounds for i in 2:min(ws.maximum_lag, B)-1
        ri = y[B+1+i]; rm = y[B+i]; rp = y[B+2+i]
        if ri > 0.5 * ws.voicing_threshold && ri > rm && ri >= rp
            place = 0
            dr = 0.5 * (rp - rm)
            d2r = 2.0 * ri - rm - rp
            freq_max = 1.0 / dx / (i + dr / d2r)
            strength_max = interpolate_sinc(y, 1.0 / dx / freq_max + B + 1, 30)
            strength_max > 1.0 && (strength_max = 1.0 / strength_max)
            if length(cands) < maxn
                push!(cands, PitchCandidate(0.0, 0.0))
                place = length(cands)
            else
                weakest = 2.0
                for iweak in 2:maxn
                    ls = cands[iweak].strength - ws.octave_cost * log2(low_freq / cands[iweak].frequency)
                    if ls < weakest
                        weakest = ls
                        place = iweak
                    end
                end
                if strength_max - ws.octave_cost * log2(low_freq / freq_max) <= weakest
                    place = 0
                end
            end
            if place != 0
                cands[place] = PitchCandidate(freq_max, strength_max)
                imax[place] = i
            end
        end
    end

    # second pass: maximize sinc interpolation for extra precision
    @inbounds for i in 2:length(cands)
        if method !== PitchAcHanning || cands[i].frequency > 0.0
            depth = cands[i].frequency > 0.3 / dx ? NUM_PEAK_INTERPOLATE_SINC700 : ws.brent_depth
            ymid, xmid = improve_maximum(y, imax[i] + B + 1, depth)
            xmid -= B + 1
            ymid > 1.0 && (ymid = 1.0 / ymid)
            cands[i] = PitchCandidate(1.0 / dx / xmid, ymid)
        end
    end
    return cands, intensity
end

# Praat's Pitch_pathFinder: Viterbi search through the candidates; afterwards the best
# candidate of each frame is swapped into position 1.
function _pitch_path_finder!(candidates::Vector{Vector{PitchCandidate}}, intensity::Vector{Float64}, dx::Float64,
                             silence_threshold::Float64, voicing_threshold::Float64, octave_cost::Float64,
                             octave_jump_cost::Float64, voiced_unvoiced_cost::Float64, ceiling::Float64,
                             pull_formants::Bool)
    nx = length(candidates)
    nx == 0 && return candidates
    maxn = maximum(length, candidates)
    ceiling2 = pull_formants ? 2.0 * ceiling : ceiling
    time_step_correction = 0.01 / dx
    octave_jump_cost *= time_step_correction
    voiced_unvoiced_cost *= time_step_correction
    delta = zeros(maxn, nx)
    psi = zeros(Int, maxn, nx)
    @inbounds for iframe in 1:nx
        unvoiced_strength = silence_threshold <= 0 ? 0.0 :
            2.0 - intensity[iframe] / (silence_threshold / (1.0 + voicing_threshold))
        unvoiced_strength = voicing_threshold + max(0.0, unvoiced_strength)
        for (icand, c) in enumerate(candidates[iframe])
            voiceless = !is_voiced_frequency(c.frequency, ceiling2)
            delta[icand, iframe] = voiceless ? unvoiced_strength :
                c.strength - octave_cost * log2(ceiling / c.frequency)
        end
    end
    @inbounds for iframe in 2:nx
        prev = candidates[iframe-1]
        cur = candidates[iframe]
        for icand2 in eachindex(cur)
            f2 = cur[icand2].frequency
            current_voiceless = !is_voiced_frequency(f2, ceiling2)
            maximum_ = -1e30
            place = 0
            for icand1 in eachindex(prev)
                f1 = prev[icand1].frequency
                previous_voiceless = !is_voiced_frequency(f1, ceiling2)
                transition_cost = if current_voiceless
                    previous_voiceless ? 0.0 : voiced_unvoiced_cost
                else
                    previous_voiceless ? voiced_unvoiced_cost : octave_jump_cost * abs(log2(f1 / f2))
                end
                value = delta[icand1, iframe-1] - transition_cost + delta[icand2, iframe]
                if value > maximum_
                    maximum_ = value
                    place = icand1
                end
            end
            delta[icand2, iframe] = maximum_
            psi[icand2, iframe] = place
        end
    end
    place = 1
    maximum_ = delta[1, nx]
    @inbounds for icand in 2:length(candidates[nx])
        if delta[icand, nx] > maximum_
            place = icand
            maximum_ = delta[icand, nx]
        end
    end
    @inbounds for iframe in nx:-1:1
        c = candidates[iframe]
        c[1], c[place] = c[place], c[1]
        place = psi[place, iframe]
    end
    if ceiling2 > ceiling
        for iframe in nx:-1:1
            c = candidates[iframe]
            f = c[1].frequency
            if f > ceiling && f < ceiling2
                for icand in 2:length(c)
                    if c[icand].frequency == 0.0
                        c[1], c[icand] = c[icand], c[1]
                        break
                    end
                end
            end
        end
    end
    return candidates
end

# ---------------------------------------------------------------------------
# Candidate bookkeeping of the spectral pitch analyses (dwtools/Pitch_extensions.cpp)
# ---------------------------------------------------------------------------

# Pitch_Frame_addPitch: append, or replace the weakest voiced candidate when full.
function _frame_add_pitch!(c::Vector{PitchCandidate}, f::Float64, strength::Float64, maxn::Int)
    if length(c) < maxn
        push!(c, PitchCandidate(f, strength))
        return c
    end
    pos = 0
    weakest = 1e308
    for i in 1:maxn
        if c[i].strength < weakest && c[i].frequency > 0.0
            weakest = c[i].strength
            pos = i
        end
    end
    strength < weakest && (pos = 0)
    pos > 0 && (c[pos] = PitchCandidate(f, strength))
    return c
end

# Pitch_Frame_getPitch: the strongest voiced candidate as (frequency, strength); the
# strength is -1 when there is none.
function _frame_get_pitch(c::Vector{PitchCandidate})
    pos = 1
    strength = -1.0
    for i in eachindex(c)
        if c[i].strength > strength && c[i].frequency > 0.0
            strength = c[i].strength
            pos = i
        end
    end
    return c[pos].frequency, strength
end

# Pitch_Frame_resizeStrengths: scale the strengths so that the strongest becomes
# `max_strength`, and move the winner (or the unvoiced candidate if `max_strength` is below
# `unvoiced_criterion`) to the front.
function _frame_resize_strengths!(c::Vector{PitchCandidate}, max_strength::Float64, unvoiced_criterion::Float64)
    pos = 1
    strongest = c[1].strength
    for i in 2:length(c)
        if c[i].strength > strongest
            strongest = c[i].strength
            pos = i
        end
    end
    if strongest != 0
        for i in eachindex(c)
            c[i] = PitchCandidate(c[i].frequency, c[i].strength * (max_strength / strongest))
        end
    end
    if max_strength < unvoiced_criterion
        for i in eachindex(c)
            if c[i].frequency == 0
                pos = i
                break
            end
        end
    end
    pos != 1 && ((c[1], c[pos]) = (c[pos], c[1]))
    return c
end

# Wrap per-frame candidate lists (selected candidate first) into a Pitch.
function _pitch_from_candidates(xmin, xmax, dt, t1, ceiling, maxn, times, intensity, cands)
    n = length(cands)
    freq = Vector{Float64}(undef, n)
    strength = Vector{Float64}(undef, n)
    for i in 1:n
        c = cands[i][1]
        freq[i] = is_voiced_frequency(c.frequency, ceiling) ? c.frequency : 0.0
        strength[i] = c.strength
    end
    return Pitch(Float64(xmin), Float64(xmax), Float64(dt), Float64(t1), Float64(ceiling), Int(maxn), times,
                 freq, strength, intensity, cands)
end

function _check_args(freq_range::FreqRange, max_candidates::Int)
    low_freq, hi_freq = get_low(freq_range), get_hi(freq_range)
    low_freq > 0 || throw(ArgumentError("low freq should be positive"))
    hi_freq > low_freq || throw(ArgumentError("hi freq should be greater than low freq"))
    max_candidates ≥ 2 || throw(ArgumentError("max_candidates should be at least 2"))

    return nothing
end