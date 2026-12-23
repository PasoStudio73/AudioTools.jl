# ---------------------------------------------------------------------------------------- #
#                                    praat intensity                                       #
# ---------------------------------------------------------------------------------------- #
# Praat's intensity contour, `Sound: To Intensity...` (Sound_to_Intensity.cpp), ported from
# JuliaPraat (intensity.jl, utils/numerics.jl): each frame is the Kaiser-windowed
# (β = 2π² + 0.5) mean square of the signal, in dB relative to the auditory threshold of
# 2·10⁻⁵ Pa.
#
# Needs the axis helpers of praat_pulses.jl.

# Praat's NUMbessel_i0_f: the polynomial approximations 9.8.1 and 9.8.2 of Abramowitz &
# Stegun for the modified Bessel function I₀.
function _pr_bessel_i0(x::Float64)
    x < 0 && return _pr_bessel_i0(-x)
    if x < 3.75
        t = (x / 3.75)^2
        return 1.0 + t * (3.5156229 + t * (3.0899424 + t * (1.2067492 + t * (0.2659732 +
               t * (0.0360768 + t * 0.0045813)))))
    end
    t = 3.75 / x
    return exp(x) / sqrt(x) * (0.39894228 + t * (0.01328592 + t * (0.00225319 +
           t * (-0.00157565 + t * (0.00916281 + t * (-0.02057706 + t * (0.02635537 +
           t * (-0.01647633 + t * 0.00392377))))))))
end

# Praat's Sound_to_Intensity: (time, intensity), the frame centres (s) and the intensity
# per frame (dB re 2·10⁻⁵ Pa, -300 for digital silence). The sums run in Float64: a frame
# half over silence has a mean square a few ulps of a Float32 sum away.
function _pr_intensity(x::AbstractVector{<:Real}, sr::Float64, pitch_floor::Float64,
    time_step::Float64, subtract_mean::Bool)
    axis = _pr_sound_axis(length(x), sr)
    dx = axis.dx
    logical_window = 3.2 / pitch_floor
    dt = time_step == 0 ? logical_window / 4.0 : time_step
    physical_window = 2.0 * logical_window
    duration = axis.nx * dx
    duration ≥ physical_window || throw(ArgumentError("the sound ($duration s) is " *
        "shorter than the intensity window 6.4 / pitch_floor ($physical_window s)"))
    half_window = 0.5 * physical_window
    half_samples = floor(Int, half_window / dx)
    nwin = 2 * half_samples + 1
    centre = half_samples + 1
    # Kaiser window with β = 2π² + 0.5
    window = Vector{Float64}(undef, nwin)
    @inbounds for i in 1:nwin
        u = (i - centre) * dx / half_window
        window[i] = _pr_bessel_i0((2.0 * π * π + 0.5) * sqrt(max(0.0, 1.0 - u * u)))
    end
    # Praat's Sampled_shortTermAnalysis: as many frames as fit, centred in the sound
    nframes = floor(Int, (duration - physical_window) / dt) + 1
    mid = axis.x1 - 0.5 * dx + 0.5 * duration
    t1 = mid - 0.5 * (nframes * dt) + 0.5 * dt
    time = [t1 + (i - 1) * dt for i in 1:nframes]
    intensity = Vector{Float64}(undef, nframes)
    nx = axis.nx
    @inbounds for iframe in 1:nframes
        csample = _pr_nearest_index(axis, time[iframe])
        left = max(1, csample - half_samples)
        right = min(nx, csample + half_samples)
        offset = centre - csample
        # local mean (DC) of the window
        m = 0.0
        if subtract_mean
            for i in left:right
                m += Float64(x[i])
            end
            m /= right - left + 1
        end
        # windowed mean square, in dB re (2·10⁻⁵ Pa)²
        sumxw = 0.0
        sumw = 0.0
        for i in left:right
            w = window[offset+i]
            v = Float64(x[i]) - m
            sumxw += v * v * w
            sumw += w
        end
        intensity_rel = (sumxw / sumw) / 4.0e-10
        intensity[iframe] = intensity_rel < 1.0e-30 ? -300.0 : 10.0 * log10(intensity_rel)
    end
    return time, intensity
end

"""
    intensity_praat(data, sr::Int; pitch_floor=100.0, time_step=0.0, subtract_mean=true)
        -> (time, intensity)
    intensity_praat(data, pitch::Pitch; kwargs...) -> (time, intensity)

Praat's intensity contour of `data` (in Pa) at `sr` Hz (`Sound: To Intensity...`): every
`time_step` s (`0`: `0.8 / pitch_floor`), the mean square of the signal under a Kaiser
window (β = 2π² + 0.5) `6.4 / pitch_floor` s long (effectively 3.2 periods of
`pitch_floor`), after removing the local mean when `subtract_mean`, in dB relative to
(2·10⁻⁵ Pa)².

Returns a named tuple: `time`, the frame centres in s (Praat's convention, sample `i` at
`(i - 0.5) / sr`), and `intensity`, in dB (`-300` for digital silence). Throws an
`ArgumentError` when the sound is shorter than the window.

The `Pitch` method takes `sr` from the track and `pitch_floor` from its search range,
`pitchrange[1]`.

See also [`mean_intensity_praat`](@ref).

# References
- P. Boersma and D. Weenink, *Praat: doing phonetics by computer*,
  `Sound: To Intensity...`.
"""
function intensity_praat(
    data::AbstractVector{<:Real},
    sr::Int;
    pitch_floor::Real=100.0,
    time_step::Real=0.0,
    subtract_mean::Bool=true
)
    sr > 0 || throw(ArgumentError("sampling rate sr must be positive, got $sr"))
    isempty(data) && throw(ArgumentError("data must not be empty"))
    pitch_floor > 0 || throw(ArgumentError("pitch_floor must be positive, got $pitch_floor"))
    isfinite(time_step) && time_step ≥ 0 || throw(ArgumentError("time_step must be " *
        "finite and ≥ 0, got $time_step"))
    time, intensity = _pr_intensity(data, Float64(sr), Float64(pitch_floor),
        Float64(time_step), subtract_mean)
    return (; time, intensity)
end

function intensity_praat(data::AbstractVector{<:Real}, pitch::Pitch; kwargs...)
    sr::Int = pitch.setup.sr
    return intensity_praat(data, sr; pitch_floor=pitch.setup.pitchrange[1], kwargs...)
end

intensity_praat(audio::AudioFile; kwargs...) =
    intensity_praat(get_data(audio), get_sr(audio); kwargs...)
intensity_praat(audio::AudioFile, pitch::Pitch; kwargs...) =
    intensity_praat(get_data(audio), pitch; kwargs...)

"""
    mean_intensity_praat(intensity::AbstractVector; averaging=:energy) -> Float64

Mean of an intensity contour in dB (Praat's `Intensity: Get mean...`), over all frames:
`averaging = :energy` averages `10^(dB/10)` (Praat's default), `:sones` averages
`2^(dB/10)`, `:db` the dB values themselves; each converted back to dB. `NaN` for an
empty contour. Silent frames (-300 dB) count, as in Praat: with `:energy` they add
almost nothing, with `:db` they pull the mean far down.
"""
function mean_intensity_praat(intensity::AbstractVector{<:Real}; averaging::Symbol=:energy)
    averaging in (:energy, :sones, :db) || throw(ArgumentError("averaging must be " *
        ":energy, :sones or :db, got :$averaging"))
    isempty(intensity) && return NaN
    n = length(intensity)
    averaging === :db && return sum(Float64, intensity) / n
    averaging === :energy &&
        return 10.0 * log10(sum(d -> 10.0^(0.1 * Float64(d)), intensity) / n)
    return 10.0 * log2(sum(d -> 2.0^(0.1 * Float64(d)), intensity) / n)
end
