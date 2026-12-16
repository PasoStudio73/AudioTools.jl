# ---------------------------------------------------------------------------
# Sampled time axis
# ---------------------------------------------------------------------------

"""
    SampledAxis(nx, dx, x1, xmin, xmax)

Internal description of a regularly sampled axis, equivalent to Praat's `Sampled`
(number of samples, step, centre of first sample, domain).
"""
struct SampledAxis
    nx::Int
    dx::Float64
    x1::Float64
    xmin::Float64
    xmax::Float64
end

"Axis of a sound of `n` samples at sampling frequency `fs`, starting at time 0 (Praat convention)."
sound_axis(n::Integer, fs::Real) = SampledAxis(n, 1 / fs, 0.5 / fs, 0.0, n / fs)

@inline index_to_x(a::SampledAxis, i) = a.x1 + (i - 1) * a.dx
@inline x_to_index(a::SampledAxis, x) = (x - a.x1) / a.dx + 1.0
@inline x_to_low_index(a::SampledAxis, x) = floor(Int, x_to_index(a, x))
@inline x_to_high_index(a::SampledAxis, x) = ceil(Int, x_to_index(a, x))
@inline x_to_nearest_index(a::SampledAxis, x) = round_tie_up(x_to_index(a, x))

"Praat's `Melder_iround`: round half up."
@inline round_tie_up(x::Real) = floor(Int, x + 0.5)
"Praat's `Melder_iround_tieDown`: round half down."
@inline round_tie_down(x::Real) = ceil(Int, x - 0.5)

"""
    window_samples(axis, xmin, xmax) -> (imin, imax, n)

Praat's `Sampled_getWindowSamples`: indices of the samples whose centres lie within
`[xmin, xmax]`, clipped to the axis.
"""
@inline function window_samples(a::SampledAxis, xmin, xmax)
    imin = max(1, x_to_high_index(a, xmin))
    imax = min(a.nx, x_to_low_index(a, xmax))
    return imin, imax, imax - imin + 1
end

"""
    short_term_analysis(axis, window_duration, time_step) -> (nframes, t1)

Praat's `Sampled_shortTermAnalysis`: fit as many analysis frames as possible symmetrically
in the total duration.
"""
function short_term_analysis(a::SampledAxis, window_duration::Real, time_step::Real)
    duration = a.dx * a.nx
    window_duration > duration &&
        throw(ArgumentError("the sound ($(duration) s) is shorter than the analysis window ($(window_duration) s)"))
    nframes = floor(Int, (duration - window_duration) / time_step) + 1
    mid = a.x1 - 0.5 * a.dx + 0.5 * duration
    t1 = mid - 0.5 * (nframes * time_step) + 0.5 * time_step
    return nframes, t1
end

"Frame centre times `t1 + (i-1)*dt` for `i = 1:n`."
frame_times(n::Integer, dt::Real, t1::Real) = [t1 + (i - 1) * dt for i in 1:n]