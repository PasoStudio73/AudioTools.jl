# Praat's pitch analysis: `Sound: To Pitch (ac)...` and `Sound: To Pitch (cc)...`
# (Sound_to_Pitch.cpp, Pitch.cpp), ported from JuliaPraat (pitch.jl).
#
# Every frame runs Praat's periodicity analysis (autocorrelation under a Hanning or
# Gaussian window, or forward cross-correlation) and keeps up to `max_candidates` maxima
# of the correlation, plus an unvoiced candidate; the Viterbi path finder then picks one
# candidate per frame, weighing strengths against octave, octave-jump and voicing-change
# costs. The frame analysis is shared with harmonicity_praat.jl (src/statistics/), which
# runs it without costs.
#
# The frames follow the grid of the other estimators (frame k centred on sample
# 1 + (k - 1) * winstep) instead of Praat's grid centred in the sound. A frame whose
# analysis window (`framing` s) does not fit inside the sound is not analysed and gets
# only the unvoiced candidate, as if silent; Praat has no such frames.
#
# Computed in Float64 whatever the signal type: the candidates are maxima of a
# sinc-interpolated correlation, located by Brent's method.

# ---------------------------------------------------------------------------------------- #
#                                         setup                                            #
# ---------------------------------------------------------------------------------------- #
struct PraatSetup{T<:AbstractFloat} <: AbstractSetup{T}
    sr::Int
    pitchrange::Tuple{Int,Int}
    winstep::Int
    method::Symbol
    accurate::Bool
    max_candidates::Int
    silence_thresh::T
    voicing_thresh::T
    octave_cost::T
    octave_jump_cost::T
    voiced_unvoiced_cost::T

    function PraatSetup{T}(
        sr::Int,
        pitchrange::Tuple{Int,Int},
        winstep::Int,
        method::Symbol,
        accurate::Bool,
        max_candidates::Int,
        silence_thresh::Real,
        voicing_thresh::Real,
        octave_cost::Real,
        octave_jump_cost::Real,
        voiced_unvoiced_cost::Real
    ) where {T<:AbstractFloat}
        _check_praat_pitch_args(sr, pitchrange, winstep, method, accurate, max_candidates,
            silence_thresh, voicing_thresh, octave_cost, octave_jump_cost,
            voiced_unvoiced_cost)
        new{T}(sr, pitchrange, winstep, method, accurate, max_candidates, silence_thresh,
            voicing_thresh, octave_cost, octave_jump_cost, voiced_unvoiced_cost)
    end
end

struct PraatAc <: AbstractPitchAlgo end
struct PraatCc <: AbstractPitchAlgo end

# ---------------------------------------------------------------------------------------- #
#                                           show                                           #
# ---------------------------------------------------------------------------------------- #
_praat_method_name(s::PraatSetup) =
    s.method === :ac ? (s.accurate ? "ac, Gaussian window" : "ac, Hanning window") :
    (s.accurate ? "cc, accurate" : "cc")

function Base.show(io::IO, s::PraatSetup{T}) where T
    print(io, "PraatSetup{$T}($(_praat_method_name(s)), sr=$(s.sr) Hz, " *
        "f0 $(s.pitchrange[1])-$(s.pitchrange[2]) Hz, winstep=$(s.winstep))")
end

function Base.show(io::IO, ::MIME"text/plain", s::PraatSetup{T}) where T
    println(io, "PraatSetup{$T}")
    println(io, "  Analysis:")
    println(io, "    Method:              $(_praat_method_name(s))")
    println(io, "    Sample rate:         $(s.sr) Hz")
    println(io, "    f0 range:            $(s.pitchrange[1]) - $(s.pitchrange[2]) Hz")
    println(io, "    Hop size:            $(s.winstep) samples")
    println(io, "    Max candidates:      $(s.max_candidates)")
    println(io, "  Path finder:")
    println(io, "    Silence threshold:   $(s.silence_thresh)")
    println(io, "    Voicing threshold:   $(s.voicing_thresh)")
    println(io, "    Octave cost:         $(s.octave_cost)")
    println(io, "    Octave-jump cost:    $(s.octave_jump_cost)")
    print(io,   "    Voicing-change cost: $(s.voiced_unvoiced_cost)")
end

# ---------------------------------------------------------------------------------------- #
#                                         utils                                            #
# ---------------------------------------------------------------------------------------- #
function _check_praat_pitch_args(
    sr::Int,
    pitchrange::Tuple{Int,Int},
    winstep::Int,
    method::Symbol,
    accurate::Bool,
    max_candidates::Int,
    silence_thresh::Real,
    voicing_thresh::Real,
    octave_cost::Real,
    octave_jump_cost::Real,
    voiced_unvoiced_cost::Real
)
    method in (:ac, :cc) || throw(ArgumentError("method must be :ac or :cc, got :$method"))
    m = _praat_pitch_method(method, accurate)
    _check_frame_args(sr, pitchrange, winstep, _praat_window(m, pitchrange[1], sr)[2])
    _praat_window(m, pitchrange[1], sr)[3] ≥ 2 || throw(ArgumentError("the analysis " *
        "window is too short for the sampling rate $sr Hz; lower pitchrange[1]"))
    max_candidates ≥ 2 || throw(ArgumentError("max_candidates must be at least 2, " *
        "got $max_candidates"))
    for (name, v) in (("silence_thresh", silence_thresh),
        ("voicing_thresh", voicing_thresh), ("octave_cost", octave_cost), ("octave_jump_cost", octave_jump_cost),
        ("voiced_unvoiced_cost", voiced_unvoiced_cost))
        isfinite(v) || throw(ArgumentError("$name must be finite, got $v"))
    end
    return nothing
end

_praat_pitch_method(method::Symbol, accurate::Bool) =
    method === :ac ? (accurate ? _PrAc() : _PrAcHanning()) :
    (accurate ? _PrCc() : _PrCcNormal())

# nominal periods of the pitch floor per window: 3 for ac, 1 for cc (the method types
# are defined in src/statistics/harmonicity_praat.jl, included later)
_praat_periods(method) = method isa _PrCcMethod ? 1.0 : 3.0

# Window geometry at `sr`: (dt_window, nsamp_window, halfnsamp_window, framing); Praat
# takes half the window one sample short.
function _praat_window(method, pitch_floor::Real, sr::Real)
    dx = 1 / Float64(sr)
    periods = _praat_periods(method) * _pr_window_factor(method)
    dt_window = periods / pitch_floor
    halfnsamp_window = floor(Int, dt_window / dx) ÷ 2 - 1
    framing = _pr_framing(method, Float64(pitch_floor), dt_window)
    return dt_window, 2halfnsamp_window, halfnsamp_window, framing
end

# Praat's Sound_to_Pitch_any at the frame centres `times` (s, Praat's time axis) with time
# step `dt` for the path-finder costs: (frequency, strength, local_strength) per frame.
# `frequency` is the f0 of the chosen candidate (0 when unvoiced) and `strength` its
# strength; `local_strength` is the strongest candidate below the ceiling when the frame's
# intensity reaches `silence_threshold`, 0 otherwise (Praat's voice report calls a frame
# locally voiced when it reaches `voicing_threshold`). With `edges = true` the frames
# whose window does not fit inside the sound get only the unvoiced candidate.
function _pr_pitch(x::Vector{Float64}, sr::Float64, method, times::Vector{Float64},
    dt::Float64, pitch_floor::Float64, pitch_ceiling::Float64, max_candidates::Int,
    silence_threshold::Float64, voicing_threshold::Float64, octave_cost::Float64,
    octave_jump_cost::Float64, voiced_unvoiced_cost::Float64; edges::Bool=true)
    axis = _pr_sound_axis(length(x), sr)
    dx = axis.dx
    maxncand = max(max_candidates, floor(Int, pitch_ceiling / pitch_floor))
    ceiling = min(pitch_ceiling, 0.5 / dx)
    dt_window, nsamp_window, halfnsamp_window, framing = _praat_window(method, pitch_floor,
        sr)
    periods = _praat_periods(method) * _pr_window_factor(method)
    nsamp_period = floor(Int, 1.0 / dx / pitch_floor)
    maximum_lag = min(floor(Int, nsamp_window / periods) + 2, nsamp_window)
    nframes = length(times)

    frequency = zeros(nframes)
    strength = zeros(nframes)
    local_strength = zeros(nframes)

    # largest deviation from the mean, the reference of the silence decision
    mean_x = sum(x) / length(x)
    global_peak = 0.0
    @inbounds for v in x
        global_peak = max(global_peak, abs(v - mean_x))
    end
    global_peak == 0.0 && return frequency, strength, local_strength

    brent_ixmax = floor(Int, nsamp_window * _pr_interpolation_depth(method))
    fp = _PrFrameParams(method, pitch_floor, maxncand, voicing_threshold, octave_cost,
        dt_window, nsamp_window, halfnsamp_window, maximum_lag, nsamp_period,
        nsamp_period ÷ 2 + 1, brent_ixmax, global_peak)
    buffer = _pr_buffer(method, nsamp_window)
    y = zeros(2brent_ixmax + 1)
    imax = zeros(Int, maxncand)
    candidates = Vector{Vector{_PrCand}}(undef, nframes)
    intensity = zeros(nframes)
    for i in 1:nframes
        t = times[i]
        if edges && (_pr_low_index(axis, t - 0.5 * framing) < 1 ||
                     _pr_high_index(axis, t + 0.5 * framing) > axis.nx)
            candidates[i] = [_PrCand(0.0, 0.0)]
            continue
        end
        candidates[i], intensity[i] = _pr_pitch_frame(x, axis, t, fp, buffer, y, imax)
    end

    # voice report's local voicing, before the path finder reorders the candidates
    @inbounds for i in 1:nframes
        intensity[i] ≥ silence_threshold || continue
        for c in candidates[i]
            0 < c.frequency < pitch_ceiling && (local_strength[i] =
                max(local_strength[i], c.strength))
        end
    end

    _pr_path_finder!(candidates, intensity, dt, silence_threshold, voicing_threshold,
        octave_cost, octave_jump_cost, voiced_unvoiced_cost, ceiling)
    @inbounds for i in 1:nframes
        c = candidates[i][1]
        frequency[i] = 0 < c.frequency < ceiling ? c.frequency : 0.0
        strength[i] = c.strength
    end
    return frequency, strength, local_strength
end

# ---------------------------------------------------------------------------------------- #
#                                         praat                                            #
# ---------------------------------------------------------------------------------------- #
function _calc_praat_pitch(
    method::Symbol,
    data::Vector{T},
    sr::Int;
    pitchrange::Tuple{Int,Int}=(75, 600),
    accurate::Bool=false,
    winstep::Int=max(1, round(Int, (method === :ac ? 3 : 1) / pitchrange[1] / 4 * sr)),
    max_candidates::Int=15,
    silence_thresh::Real=0.03,
    voicing_thresh::Real=0.45,
    octave_cost::Real=0.01,
    octave_jump_cost::Real=0.35,
    voiced_unvoiced_cost::Real=0.14
) where {T<:AbstractFloat}
    setup = PraatSetup{T}(sr, pitchrange, winstep, method, accurate, max_candidates,
        silence_thresh, voicing_thresh, octave_cost, octave_jump_cost,
        voiced_unvoiced_cost)
    n = length(data)
    nframes = _nframes(n, winstep)
    axis = _pr_sound_axis(n, sr)
    times = [_pr_index_to_x(axis, 1 + (k - 1) * winstep) for k in 1:nframes]
    frequency, strength, local_strength = nframes == 0 ? (Float64[], Float64[], Float64[]) :
        _pr_pitch(convert(Vector{Float64}, data), Float64(sr),
        _praat_pitch_method(method, accurate), times, winstep / sr,
        Float64(pitchrange[1]), Float64(pitchrange[2]), max_candidates,
        Float64(silence_thresh), Float64(voicing_thresh), Float64(octave_cost),
        Float64(octave_jump_cost), Float64(voiced_unvoiced_cost))
    voiced = frequency .> 0
    f0 = T[v ? f : T(NaN) for (f, v) in zip(frequency, voiced)]
    voicing = T[v ? s : l for (s, l, v) in zip(strength, local_strength, voiced)]
    return _pitch_track(f0, voiced, voicing, data, setup)
end

"""
    Pitch(x::Vector{T}, sr::Int, PraatAc; kwargs...) -> Pitch{T}
    Pitch(x::Vector{T}, sr::Int, PraatCc; kwargs...) -> Pitch{T}

Praat's pitch analysis (Boersma 1993): `Sound: To Pitch (ac)...` (`PraatAc`) and
`Sound: To Pitch (cc)...` (`PraatCc`). Each frame is correlated over a window of 3
(`PraatAc`) or 1 (`PraatCc`) periods of `pitchrange[1]`: the normalized autocorrelation
under a Hanning window (a Gaussian window twice as long with `accurate = true`), or the
forward cross-correlation. Its strongest maxima below the Nyquist frequency, refined by
sinc interpolation, become up to `max_candidates` voiced candidates, scored by their
strength minus `octave_cost` per octave below `pitchrange[2]`; an unvoiced candidate is
scored by the frame's peak amplitude relative to the whole sound (`silence_thresh`) and
`voicing_thresh`. The Viterbi path finder then picks one candidate per frame, charging
`octave_jump_cost` per octave of f0 change and `voiced_unvoiced_cost` per voicing
change (costs defined per 10 ms, scaled to `winstep`). Candidates at or above
`pitchrange[2]` count as unvoiced.

Voicing: for a voiced frame, the strength (normalized correlation) of the chosen
candidate, the quantity Praat's voice report averages; for an unvoiced frame, the
strongest candidate below `pitchrange[2]`, or 0 when the frame is quieter than
`silence_thresh` (Praat's voice report counts a frame as locally voiced when this
reaches `voicing_thresh`).

Frame `k` is centred on sample `1 + (k - 1) * winstep`, as for the other estimators,
instead of Praat's grid centred in the sound. Frames closer to the edges than half the
analysis window (1.5 periods of `pitchrange[1]` for `PraatAc`, 1 period for `PraatCc`)
are not analysed and stay unvoiced; at Praat's frame times the analysis is Praat's.

# Keyword arguments

* `pitchrange = (75, 600)`: pitch floor and ceiling in Hz (integers;
  `pitchrange[2] < sr / 2`). The floor sets the window length.
* `accurate = false`: Praat's "very accurate": Gaussian window (`PraatAc`) or deeper
  interpolation (`PraatCc`).
* `winstep`: frame hop in samples; Praat's automatic step, 0.75 / `pitchrange[1]` s for
  `PraatAc` and 0.25 / `pitchrange[1]` s for `PraatCc`.
* `max_candidates = 15`: candidates per frame (at least 2; raised to
  `pitchrange[2] / pitchrange[1]`).
* `silence_thresh = 0.03`, `voicing_thresh = 0.45`, `octave_cost = 0.01`,
  `octave_jump_cost = 0.35`, `voiced_unvoiced_cost = 0.14`: Praat's defaults. Praat's
  voice report uses `pitchrange = (40, 450)` with `PraatAc`.

# References
- P. Boersma (1993), "Accurate short-term analysis of the fundamental frequency and the
  harmonics-to-noise ratio of a sampled sound", *Proceedings of the Institute of
  Phonetic Sciences* 17: 97–110.
- P. Boersma and D. Weenink, *Praat: doing phonetics by computer*,
  `Sound: To Pitch (ac)...`, `Sound: To Pitch (cc)...`.
"""
_calc_pitch(::Type{PraatAc}, data::Vector{T}, sr::Int; kwargs...) where {T<:AbstractFloat} =
    _calc_praat_pitch(:ac, data, sr; kwargs...)

_calc_pitch(::Type{PraatCc}, data::Vector{T}, sr::Int; kwargs...) where {T<:AbstractFloat} =
    _calc_praat_pitch(:cc, data, sr; kwargs...)
