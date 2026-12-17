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
_is_ac(::Type{<:AbstractPitchMethod}) = true
_is_ac(::Type{<:Union{PitchFccNormal,PitchFccAccurate}}) = false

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
    sr::Int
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
        sr::Int;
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
        p_method = PitchMethod{T}(method)
        
        _check_args(sr, freq_range, max_candidates)

        iszero(time_step) && (time_step =
            p_method.periods_per_window / get_low(freq_range) / 4)

        new{T,M}(
            sr,
            p_method,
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
get_max_candidates(s::PitchSetup) = s.max_candidates

function _check_args(sr::Int, freq_range::FreqRange, max_candidates::Int)
    low_freq, hi_freq = get_low(freq_range), get_hi(freq_range)
    low_freq > 0 || throw(ArgumentError("low freq should be positive"))
    hi_freq > low_freq || throw(ArgumentError("hi freq should be greater than low freq"))
    hi_freq < sr ÷ 2 || throw(ArgumentError("hi freq should be less than the sr"))
    max_candidates ≥ 2 || throw(ArgumentError("max_candidates should be at least 2"))
    max_candidates ≥ hi_freq ÷ low_freq || throw(ArgumentError(
        "max_candidates should be at least hi freq ÷ low freq = $(hi_freq ÷ low_freq)"))

    return nothing
end

# ---------------------------------------------------------------------------------------- #
#                                     pitch candidate                                      #
# ---------------------------------------------------------------------------------------- #
# One pitch candidate of an analysis frame.
# A `frequency` of `0` denotes the unvoiced candidate.
struct PitchCandidate{T<:AbstractFloat}
    frequency::T
    strength::T

    function PitchCandidate(
        ::Type{T},
        frequency::Real,
        strength::Real
    ) where {T<:AbstractFloat}
        new{T}(frequency, strength)
    end
end

# ---------------------------------------------------------------------------------------- #
#                                        workspace                                         #
# ---------------------------------------------------------------------------------------- #
# Per-analysis constants and scratch buffers.
struct PitchWorkspace{T<:AbstractFloat,P1<:rFFTWPlan{T},P2<:ScaledPlan{Complex{T}}}
    axis::SampledAxis{T}
    dt_window::T
    nsamp_window::Int
    halfnsamp_window::Int
    maximum_lag::Int
    nsamp_period::Int
    halfnsamp_period::Int
    brent_ixmax::Int
    nfft::Int
    global_peak::T
    window::Vector{T}
    windowR::Vector{T}
    frame::Vector{T}
    spectrum::Vector{Complex{T}}
    ac::Vector{T}
    y::Vector{T}
    imax::Vector{Int}
    forward::P1
    backward::P2

    function PitchWorkspace(
        data::AbstractVector{T},
        setup::PitchSetup{T}
    ) where {T<:AbstractFloat}
        axis = SampledAxis(T, length(data), setup.sr)
        dx = axis.dx
        duration = dx * axis.nx

        _, interpolation_depth, periods_per_window = get_method_kwargs(setup)
        low_freq = get_low(setup.freq_range)

        low_freq < periods_per_window / duration &&
            throw(ArgumentError("to analyse this sound, low_freq must not be less than " *
                "$(periods_per_window / duration) Hz"))

        dt_window = periods_per_window / low_freq
        halfnsamp_window = floor(Int, dt_window / dx) ÷ 2 - 1
        halfnsamp_window < 2 && throw(ArgumentError("analysis window too short"))
        nsamp_window = halfnsamp_window * 2
        maximum_lag = min(floor(Int, nsamp_window / periods_per_window) + 2, nsamp_window)
        nsamp_period = floor(Int, 1 / dx / low_freq)
        halfnsamp_period = nsamp_period ÷ 2 + 1
        brent_ixmax = floor(Int, nsamp_window * interpolation_depth)

        # smallest power of 2 holding the window plus the lags searched, so the circular
        # autocorrelation does not wrap around (Praat's nsampFFT)
        nfft = nextpow2(ceil(Int, nsamp_window * (1 + interpolation_depth)))
        mean_data = mean(data)
        global_peak = maximum(d -> abs(d - mean_data), data; init = zero(T))

        frame = zeros(T, nfft)
        spectrum = zeros(Complex{T}, nfft ÷ 2 + 1)
        forward = plan_rfft(frame)
        backward = plan_irfft(spectrum, nfft)

        new{T,typeof(forward),typeof(backward)}(
            axis,
            dt_window,
            nsamp_window,
            halfnsamp_window,
            maximum_lag,
            nsamp_period,
            halfnsamp_period,
            brent_ixmax,
            nfft,
            global_peak,
            Vector{T}(undef, nsamp_window),
            Vector{T}(undef, nfft),
            frame,
            spectrum,
            Vector{T}(undef, nfft),
            Vector{T}(undef, 2 * brent_ixmax + 1),
            Vector{Int}(undef, get_max_candidates(setup)),
            forward,
            backward
        )
    end
end

# ---------------------------------------------------------------------------------------- #
#                                       Pitch struct                                       #
# ---------------------------------------------------------------------------------------- #
"""
    Pitch

Result of [`to_pitch`](@ref). Fields:

- `xmin`, `xmax`: time domain of the analysed signal (s)
- `time_step`: time step between frames (s); `time[i] = t1 + (i - 1) * time_step`
- `hi_freq`: pitch hi_freq (Hz); candidates at or above it count as unvoiced
- `max_candidates`: maximum number of candidates per frame
- `time`: frame centre times (s)
- `frequency`: selected F0 per frame in Hz (`0.0` for unvoiced frames, as in Praat)
- `strength`: strength (periodicity, 0–1) of the selected candidate per frame
- `intensity`: relative local peak of each frame (0–1), used for the silence decision
- `candidates`: `max_candidates × nframes` matrix; column `i` holds the candidates of
  frame `i` in rows `1:ncandidates[i]`, with `candidates[1, i]` the selected path
- `ncandidates`: number of valid candidates per frame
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
    candidates::Matrix{PitchCandidate{T}}
    ncandidates::Vector{Int}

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
        candidates::Matrix{PitchCandidate{T}},
        ncandidates::Vector{Int}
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
            candidates,
            ncandidates
        )
    end
end

function Pitch(
    data::AbstractVector{T},
    setup::PitchSetup{T},
    ws::PitchWorkspace{T,P1,P2}
) where {T<:AbstractFloat,P1<:rFFTWPlan{T},P2<:ScaledPlan{Complex{T}}}
    low_freq, hi_freq = get_low(setup.freq_range), get_hi(setup.freq_range)
    method = get_method(setup)

    max_candidates = setup.max_candidates
    time_step = setup.time_step

    nframes, t1 = short_term_analysis(ws.axis, _is_ac(method) ?
        ws.dt_window : one(T) / low_freq + ws.dt_window, time_step)
    times = frame_times(nframes, time_step, t1)

    if ws.global_peak === zero(T)
        cands = fill(PitchCandidate(T, zero(T), zero(T)), max_candidates, nframes)
        return Pitch(
            T,
            ws.axis.xmin,
            ws.axis.xmax,
            time_step,
            t1,
            hi_freq,
            max_candidates,
            times,
            zeros(T, nframes),
            zeros(T, nframes),
            zeros(T, nframes),
            cands,
            ones(Int, nframes)
        )
    end

    nsamp_window = ws.nsamp_window

    if _is_ac(method)
        ws.window[:] = method === PitchAcGauss ?
            make_window(T, Gauss, nsamp_window, true) :
            make_window(T, Hanning, nsamp_window, true)

        # normalized autocorrelation of the window
        ws.frame[1:nsamp_window] .= ws.window
        mul!(ws.spectrum, ws.forward, ws.frame)

        ws.spectrum .= abs2.(ws.spectrum)
        mul!(ws.windowR, ws.backward, ws.spectrum)

        ws.windowR[2:nsamp_window] ./= ws.windowR[1]
        ws.windowR[1] = one(T)
        fill!(ws.frame, zero(T))
    end

    # one column per frame, filled in place: no allocation inside the frame loop
    candidates = Matrix{PitchCandidate{T}}(undef, max_candidates, nframes)
    ncandidates = Vector{Int}(undef, nframes)
    intensity = Vector{T}(undef, nframes)

    for i in 1:nframes
        ncandidates[i], intensity[i] =
            _pitch_frame!(view(candidates, :, i), data, times[i], setup, ws)
    end

    _pitch_path_finder!(
        candidates,
        ncandidates,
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
        c = candidates[1, i]
        frequency[i] = is_voiced_frequency(c.frequency, hi_freq) ? c.frequency : zero(T)
        strength[i] = c.strength
    end

    return Pitch(
        T,
        ws.axis.xmin,
        ws.axis.xmax,
        time_step,
        t1,
        hi_freq,
        max_candidates,
        times,
        frequency,
        strength,
        intensity,
        candidates,
        ncandidates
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
    ws = PitchWorkspace(data, setup)
    
    return Pitch(data, setup, ws)
end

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

# ---------------------------------------------------------------------------------------- #
#                                         methods                                          #
# ---------------------------------------------------------------------------------------- #
Base.length(p::Pitch) = length(p.times)

# candidates of frame `i`, as a view into the candidate matrix
get_candidates(p::Pitch, i::Int) = view(p.candidates, 1:p.ncandidates[i], i)

@inline is_voiced_frequency(f::Real, hi_freq::Real) = f > 0 && f < hi_freq

"Whether frame `i` of `p` is voiced."
isvoiced(p::Pitch, i::Int) = is_voiced_frequency(p.frequency[i], p.hi_freq)

"""
    pitch_values(p::Pitch) -> Vector{T}

Selected F0 per frame with `NaN` for unvoiced frames.
"""
pitch_values(p::Pitch{T}) where {T<:AbstractFloat} =
    [is_voiced_frequency(f, p.hi_freq) ? f : T(NaN) for f in p.frequency]

_pitch_axis(p::Pitch{T}) where T = SampledAxis(T, length(p.times), p.time_step, p.t1, p.xmin, p.xmax)

"""
    pitch_at(p::Pitch, time; interpolate=true) -> Float64

F0 at time `time` (Praat's `Pitch_getValueAtTime` in Hertz): linear interpolation between
neighbouring voiced frames, `NaN` when unvoiced or outside the time domain.
"""
pitch_at(p::Pitch, time::Real; interpolate::Bool = true) =
    sampled_value_at(pitch_values(p), _pitch_axis(p), time; interpolate = interpolate)

# ---------------------------------------------------------------------------------------- #
#                                          praat                                           #
# ---------------------------------------------------------------------------------------- #
# Analysis of one frame (Praat's Sound_into_PitchFrame). Writes the candidates into
# `cands` (one column of the candidate matrix) and returns (ncandidates, intensity).
function _pitch_frame!(
    cands::AbstractVector{PitchCandidate{T}},
    data::AbstractVector{T},
    time::T,
    setup::PitchSetup{T},
    ws::PitchWorkspace{T,P1,P2}
) where {T<:AbstractFloat,P1<:rFFTWPlan{T},P2<:ScaledPlan{Complex{T}}}
    nx = ws.axis.nx
    dx = ws.axis.dx
    B = ws.brent_ixmax
    y = ws.y
    frame = ws.frame
    nsamp_window = ws.nsamp_window
    left_sample = floor(Int, x_to_index(ws.axis, time))
    right_sample = left_sample + 1
    method = get_method(setup)
    low_freq = get_low(setup.freq_range)

    # local mean, one longest period to both sides
    s0 = max(1, right_sample - ws.nsamp_period)
    s1 = min(nx, left_sample + ws.nsamp_period)
    local_mean = sum(view(data, s0:s1)) / (2 * ws.nsamp_period)

    # copy a window to the frame and subtract the local mean
    start_sample = right_sample - ws.halfnsamp_window
    off = start_sample - 1                              # data index = j + off
    j_lo = clamp(2 - start_sample, 1, nsamp_window + 1) # first j with data[j+off] valid
    j_hi = clamp(nx - off, j_lo - 1, nsamp_window)      # last  j with data[j+off] valid
    inside = j_lo:j_hi
    src = view(data, inside .+ off)

    fill!(view(frame, 1:j_lo-1), zero(T))
    if _is_ac(method)
        view(frame, inside) .= (src .- local_mean) .* view(ws.window, inside)
    else
        view(frame, inside) .= src .- local_mean
    end
    fill!(view(frame, j_hi+1:nsamp_window), zero(T))
    _is_ac(method) && fill!(view(frame, nsamp_window+1:ws.nfft), zero(T))

    # local peak, half a longest period to both sides
    j0 = max(1, ws.halfnsamp_window + 1 - ws.halfnsamp_period)
    j1 = min(nsamp_window, ws.halfnsamp_window + ws.halfnsamp_period)
    local_peak = maximum(abs, view(frame, j0:j1); init = zero(T))
    intensity = min(one(T), local_peak / ws.global_peak)

    cands[1] = PitchCandidate(T, zero(T), zero(T))
    n = 1
    iszero(local_peak) && return n, intensity

    # correlation into y (r[lag] == y[lag + B + 1])
    if _is_ac(method)
        mul!(ws.spectrum, ws.forward, frame)
        ws.spectrum .= abs2.(ws.spectrum)
        mul!(ws.ac, ws.backward, ws.spectrum)

        lags = 2:B+1
        right = view(y, B+2:2B+1)
        right .= view(ws.ac, lags) ./ (ws.ac[1] .* view(ws.windowR, lags))
        y[B+1] = one(T)
        view(y, B:-1:1) .= right                # mirror: y[B+1-i] = y[B+1+i]
    else
        start_time = time - (one(T) / low_freq + ws.dt_window) / 2
        ss = max(1, floor(Int, x_to_index(ws.axis, start_time)))
        local_span = min(ws.maximum_lag + nsamp_window, nx + 1 - ss)
        local_maximum_lag = local_span - nsamp_window

        # centre the span once; `frame` is free here and nfft ≥ 2nsamp_window ≥ local_span
        xc = view(frame, 1:local_span)
        xc .= view(data, ss:ss+local_span-1) .- local_mean
        x0 = view(xc, 1:nsamp_window)

        sumx2 = dot(x0, x0)
        sumy2 = sumx2
        y[B+1] = one(T)
        @inbounds for i in 1:local_maximum_lag
            sumy2 += xc[i+nsamp_window]^2 - xc[i]^2
            r = dot(x0, view(xc, i+1:i+nsamp_window)) / sqrt(sumx2 * sumy2)
            y[B+1+i] = r
            y[B+1-i] = r
        end
    end

    # find the strongest maxima and register them as candidates
    imax = ws.imax
    imax[1] = 0
    maxn = setup.max_candidates
    octave_cost = setup.octave_cost
    min_peak = setup.voicing_threshold / 2
    # octave-cost-adjusted strength, used to rank candidates
    localized(f, s) = s - octave_cost * log2(low_freq / f)

    @inbounds for i in 2:min(ws.maximum_lag, B)-1
        rm, ri, rp = y[B+i], y[B+1+i], y[B+2+i]
        (ri > min_peak && ri > rm && ri >= rp) || continue

        xpeak = i + (rp - rm) / (2 * (2ri - rm - rp))          # parabolic peak, in lags
        freq_max = one(T) / (dx * xpeak)
        strength_max = T(interpolate_sinc(y, xpeak + B + 1, 30))
        strength_max > 1 && (strength_max = inv(strength_max))

        if n < maxn
            n += 1
            place = n
        else
            weakest, k = findmin(c -> localized(c.frequency, c.strength), view(cands, 2:maxn))
            localized(freq_max, strength_max) > weakest || continue
            place = k + 1
        end
        cands[place] = PitchCandidate(T, freq_max, strength_max)
        imax[place] = i
    end

    # second pass: maximize sinc interpolation for extra precision
    @inbounds for i in 2:n
        if method !== PitchAcHanning || cands[i].frequency > 0
            depth = cands[i].frequency > T(0.3) / dx ?
                NpeakInterpolateSinc700 : setup.method.brent_depth
            ymid, xmid = improve_maximum(y, imax[i] + B + 1, depth)
            xmid -= B + 1
            ymid > 1 && (ymid = 1 / ymid)
            cands[i] = PitchCandidate(T, one(T) / dx / xmid, ymid)
        end
    end
    return n, intensity
end

# Praat's Pitch_pathFinder: Viterbi search through the candidates; afterwards the best
# candidate of each frame is swapped into row 1 of its column.
function _pitch_path_finder!(
    candidates::AbstractMatrix{PitchCandidate{T}},
    ncandidates::AbstractVector{Int},
    intensity::Vector{T},
    dx::T,
    silence_threshold::T,
    voicing_threshold::T,
    octave_cost::T,
    octave_jump_cost::T,
    voiced_unvoiced_cost::T,
    hi_freq::Int,
    pull_formants::Bool
) where {T<:AbstractFloat}
    nx = length(ncandidates)
    nx === 0 && return candidates

    maxn = maximum(ncandidates)
    ceiling2 = T(pull_formants ? 2ceiling : hi_freq)
    time_step_correction = T(0.01) / dx
    octave_jump_cost *= time_step_correction

    voiced_unvoiced_cost *= time_step_correction
    unvoiced_scale = (1 + voicing_threshold) / silence_threshold

    delta = zeros(T, maxn, nx)
    psi = zeros(Int, maxn, nx)

    @inbounds for iframe in 1:nx
        unvoiced_strength = silence_threshold ≤ 0 ?
            zero(T) : T(2) - intensity[iframe] * unvoiced_scale
        unvoiced_strength = voicing_threshold + max(zero(T), unvoiced_strength)

        for icand in 1:ncandidates[iframe]
            c = candidates[icand, iframe]
            voiceless = !is_voiced_frequency(c.frequency, ceiling2)
            delta[icand, iframe] = voiceless ? unvoiced_strength :
                c.strength - octave_cost * log2(hi_freq / c.frequency)
        end
    end

    @inbounds for iframe in 2:nx
        for icand2 in 1:ncandidates[iframe]
            f2 = candidates[icand2, iframe].frequency
            current_voiceless = !is_voiced_frequency(f2, ceiling2)
            maximum_ = typemin(T)
            place = 0
            for icand1 in 1:ncandidates[iframe-1]
                f1 = candidates[icand1, iframe-1].frequency
                previous_voiceless = !is_voiced_frequency(f1, ceiling2)
                transition_cost = if current_voiceless
                    previous_voiceless ? zero(T) : voiced_unvoiced_cost
                else
                    previous_voiceless ?
                        voiced_unvoiced_cost : octave_jump_cost * abs(log2(f1 / f2))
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

    @inbounds for icand in 2:ncandidates[nx]
        if delta[icand, nx] > maximum_
            place = icand
            maximum_ = delta[icand, nx]
        end
    end
    @inbounds for iframe in nx:-1:1
        candidates[1, iframe], candidates[place, iframe] =
            candidates[place, iframe], candidates[1, iframe]
        place = psi[place, iframe]
    end

    if ceiling2 > hi_freq
        for iframe in nx:-1:1
            f = candidates[1, iframe].frequency
            if f > hi_freq && f < ceiling2
                for icand in 2:ncandidates[iframe]
                    if iszero(candidates[icand, iframe].frequency)
                        candidates[1, iframe], candidates[icand, iframe] =
                            candidates[icand, iframe], candidates[1, iframe]
                        break
                    end
                end
            end
        end
    end
    return candidates
end
