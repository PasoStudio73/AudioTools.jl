# ---------------------------------------------------------------------------------------- #
#                                   praat voice breaks                                     #
# ---------------------------------------------------------------------------------------- #
# Praat's voice breaks (PointProcess_getCountAndFractionOfVoiceBreaks, manual page
# "Voice 1. Voice breaks") on the glottal pulses of [`praat_pulses`](@ref), ported from
# JuliaPraat (voice.jl).

"""
    breaks_praat(pulses::Vector{Float64}, total_duration::Real; pitch_floor=75.0)
        -> (count, duration, degree)
    breaks_praat(data, pitch::Pitch) -> (count, duration, degree)

Praat's voice breaks over the whole signal, from the glottal pulse times `pulses` (s,
sorted) of [`praat_pulses`](@ref) of a signal lasting `total_duration` s, or computed
from `data` and `pitch` (any algorithm). An interval between consecutive pulses longer
than `1.25 / pitch_floor` is a break; for a `Pitch`, `pitch_floor` is the lowest f0 of
its search range, `pitchrange[1]`.

Returns a named tuple:
* `count::Int`: number of voice breaks (a run of consecutive long intervals counts once);
* `duration::Float64`: their total duration in s;
* `degree::Float64`: `duration / total_duration`, Praat's "degree of voice breaks", a
  fraction (0.1 = 10 %); `NaN` with fewer than two pulses.

As in Praat, the interval before the last pulse is not examined, and the unvoiced time
before the first pulse and after the last one is not a break.

# References
- P. Boersma and D. Weenink, *Praat: doing phonetics by computer*, manual page
  "Voice 1. Voice breaks".
"""
function breaks_praat(pulses::Vector{Float64}, total_duration::Real;
    pitch_floor::Real=75.0)
    pitch_floor > 0 || throw(ArgumentError("pitch_floor must be positive, got $pitch_floor"))
    total_duration ≥ 0 || throw(ArgumentError("total_duration must be ≥ 0, got " *
        "$total_duration"))
    maximum_period = 1.25 / pitch_floor
    n = length(pulses)
    count = 0
    duration = 0.0
    total = 0.0
    if n > 1
        total = Float64(total_duration)
        previous_voiced = true
        for i in 2:n-1
            period = pulses[i] - pulses[i-1]
            if period > maximum_period
                duration += period
                if previous_voiced
                    count += 1
                    previous_voiced = false
                end
            else
                previous_voiced = true
            end
        end
    end
    degree = total > 0 ? duration / total : NaN
    return (; count, duration, degree)
end

function breaks_praat(data::AbstractVector{<:Real}, pitch::Pitch)
    sr::Int = pitch.setup.sr
    return breaks_praat(praat_pulses(data, pitch), length(data) / sr;
        pitch_floor=pitch.setup.pitchrange[1])
end

breaks_praat(audio::AudioFile, pitch::Pitch) = breaks_praat(get_data(audio), pitch)
