# Pitch analysis: translation of Praat's Sound_to_Pitch.cpp (autocorrelation and
# cross-correlation methods) and Pitch.cpp (Viterbi path finder).
#
# Reference: P. Boersma (1993): "Accurate short-term analysis of the fundamental frequency
# and the harmonics-to-noise ratio of a sampled sound." Proc. Institute of Phonetic
# Sciences 17: 97–110.
#
# The analysis computes in Float64 whatever the setup's float type: the candidates are
# maxima of a sinc-interpolated correlation, located by Brent's method, whose tolerance
# is `sqrt(eps(T))` times the index into the lag buffer (lag + half its length), about
# 0.2% of the period in Float32, as large as the jitter it feeds. The outputs are
# converted to `T` at the end.

# ---------------------------------------------------------------------------------------- #
#                                   periodicity methods                                    #
# ---------------------------------------------------------------------------------------- #
"""
    AcHanning <: AbstractPitchMethod

Autocorrelation with a Hanning window of 3 periods of the pitch floor, Praat's
`To Pitch (ac)` (the default of [`PitchSetup`](@ref)).

See also [`AcGaussian`](@ref), [`CcNormal`](@ref), [`CcAccurate`](@ref).
"""
struct AcHanning <: AbstractPitchMethod end

"""
    AcGaussian <: AbstractPitchMethod

Autocorrelation with a Gaussian window of 6 periods of the pitch floor, Praat's
`To Pitch (ac)` with "very accurate" on, and the method of `To Harmonicity (ac)`.

See also [`AcHanning`](@ref), [`CcNormal`](@ref), [`CcAccurate`](@ref).
"""
struct AcGaussian <: AbstractPitchMethod end

"""
    CcNormal <: AbstractPitchMethod

Forward cross-correlation over 1 period of the pitch floor, Praat's `To Pitch (cc)`.

See also [`CcAccurate`](@ref), [`AcHanning`](@ref), [`AcGaussian`](@ref).
"""
struct CcNormal <: AbstractPitchMethod end

"""
    CcAccurate <: AbstractPitchMethod

Forward cross-correlation with a deeper sinc interpolation of the peaks, Praat's
`To Pitch (cc)` with "very accurate" on, and the method of `To Harmonicity (cc)`.

See also [`CcNormal`](@ref), [`AcHanning`](@ref), [`AcGaussian`](@ref).
"""
struct CcAccurate <: AbstractPitchMethod end

# periods of the pitch floor in the nominal analysis window
@inline periods_per_window(::Union{Type{AcHanning},Type{AcGaussian}}) = 3
@inline periods_per_window(::Union{Type{CcNormal},Type{CcAccurate}}) = 1
# the Gaussian window is physically twice as long as the nominal window
@inline window_factor(::Type{AcGaussian}) = 2
@inline window_factor(::Type{M}) where {M<:AbstractPitchMethod} = 1
# peak refinement of the candidates
@inline brent_peak(::Union{Type{AcHanning},Type{CcNormal}}) = SincPeak{70}()
@inline brent_peak(::Union{Type{AcGaussian},Type{CcAccurate}}) = SincPeak{700}()
# part of the window over which the correlation is computed and interpolated
@inline interpolation_depth(::Type{AcHanning}) = 0.5
@inline interpolation_depth(::Type{AcGaussian}) = 0.25
@inline interpolation_depth(::Union{Type{CcNormal},Type{CcAccurate}}) = 1.0
# duration of the sound needed per frame: the cross-correlation reaches one longest period
# beyond the window
@inline framing_duration(
    ::Union{Type{AcHanning},Type{AcGaussian}}, ::Int, dt_window::Float64
) = dt_window
@inline framing_duration(
    ::Union{Type{CcNormal},Type{CcAccurate}}, pitch_low::Int, dt_window::Float64
) = 1.0 / pitch_low + dt_window
# Praat refines only the voiced candidates of the Hanning method; for the others every
# candidate after the first (the unvoiced one) is refined
@inline refine_candidate(::Type{AcHanning}, frequency::Float64) = frequency > 0.0
@inline refine_candidate(::Type{M}, ::Float64) where {M<:AbstractPitchMethod} = true

# ---------------------------------------------------------------------------------------- #
#                                          setup                                           #
# ---------------------------------------------------------------------------------------- #
"""
    PitchSetup(; kwargs...)

Parameters of the autocorrelation and cross-correlation pitch analyses (Praat's
`Sound: To Pitch (ac)...` and `Sound: To Pitch (cc)...`), run by [`Pitch`](@ref).

# Keywords
- `method::AbstractPitchMethod=AcHanning()`: [`AcHanning`](@ref) and
  [`AcGaussian`](@ref) (autocorrelation, 3 periods per window), [`CcNormal`](@ref) and
  [`CcAccurate`](@ref) (cross-correlation, 1 period per window).
- `time_step::Real=0.0`: time between frames in s; `0` selects Praat's automatic step of a
  quarter window (0.75/`pitch_floor` for the ac methods, 0.25/`pitch_floor` for cc).
  Must be finite and ≥ 0.
- `pitch_floor::Real=75.0`: lowest pitch in Hz; sets the window length. Must be > 0.
- `pitch_ceiling::Real=600.0`: highest pitch in Hz; must exceed `pitch_floor`.
  Candidates at or above it count as unvoiced. It is lowered to the Nyquist frequency.
- `max_candidates::Integer=15`: candidates kept per frame; must be ≥ 2. It is raised to
  `pitch_ceiling / pitch_floor` when that is larger.
- `silence_threshold::Real=0.03`, `voicing_threshold::Real=0.45`,
  `octave_cost::Real=0.01`, `octave_jump_cost::Real=0.35`,
  `voiced_unvoiced_cost::Real=0.14`: Praat's path-finder parameters; must be finite.
- `resolution::Type=Float32`: the float type `T` of the results.

Every invalid value throws an `ArgumentError`. The real parameters are stored in Float64
whatever `T`: frame counts and times are derived from them, and a Float32 time step such
as `0.005f0` is not 0.005.

# Examples
```julia
setup = PitchSetup(; method=CcNormal(), pitch_floor=60, resolution=Float64)
pitch = Pitch(x, fs, setup)
```

See also [`Pitch`](@ref), [`PitchShsSetup`](@ref), [`PitchSpinetSetup`](@ref).
"""
struct PitchSetup{T<:AbstractFloat,M<:AbstractPitchMethod} <: AbstractSetup{T}
    periods_per_window::Int
    time_step::T
    pitchrange::FreqRange
    max_candidates::Int
    silence_threshold::T
    voicing_threshold::T
    octave_cost::T
    octave_jump_cost::T
    voiced_unvoiced_cost::T

    function PitchSetup(;
        method::Type{M}=AcHanning,
        time_step::Real=0.0,
        pitchrange::FreqRange=(40,450),
        max_candidates::Int=15,
        silence_threshold::Real=0.03,
        voicing_threshold::Real=0.45,
        octave_cost::Real=0.01,
        octave_jump_cost::Real=0.35,
        voiced_unvoiced_cost::Real=0.14,
        resolution::Type{T}=Float32
    ) where {T<:AbstractFloat,M<:AbstractPitchMethod}
        # check args
        time_step ≥ 0 || throw(ArgumentError("time_step must be ≥ 0, got $value"))
        pitchrange[1] > 0 || throw(ArgumentError("pitch_low must be > 0, got $value"))
        pitchrange[1] < pitchrange[2] || throw(ArgumentError("pitch_low ($value1) " *
            "must be smaller than pitch_hi ($value2)"))
        max_candidates ≥ 2 || throw(ArgumentError("max_candidates must be ≥ 2, got $value"))

        new{resolution,method}(
            periods_per_window(method),
            time_step,
            pitchrange,
            max_candidates,
            silence_threshold,
            voicing_threshold,
            octave_cost,
            octave_jump_cost,
            voiced_unvoiced_cost
        )
    end
end

get_method(::PitchSetup{T,M}) where {T,M<:AbstractPitchMethod} = M

# ---------------------------------------------------------------------------------------- #
#                                         results                                          #
# ---------------------------------------------------------------------------------------- #
"""
    PitchCandidate{T}(frequency, strength)

One pitch candidate of an analysis frame: `frequency` in Hz (`0` for the unvoiced
candidate) and `strength`, its periodicity (0–1). Read its fields directly.

See also [`Pitch`](@ref), [`get_candidates`](@ref).
"""
struct PitchCandidate{T<:AbstractFloat}
    frequency::T
    strength::T
end

Base.convert(::Type{PitchCandidate{T}}, c::PitchCandidate) where {T} =
    PitchCandidate{T}(c.frequency, c.strength)

"""
    Pitch(x, fs, setup::AbstractSetup)
    Pitch(x, fs; kwargs...)

Pitch (F0) contour of the samples `x` at sampling frequency `fs` (Hz). The setup selects
the analysis: [`PitchSetup`](@ref) for Praat's autocorrelation and cross-correlation
methods (with the Viterbi path finder), [`PitchShsSetup`](@ref) for subharmonic summation
and [`PitchSpinetSetup`](@ref) for SPINET. The keyword form passes `kwargs` to
[`PitchSetup`](@ref).

# Arguments
- `x::AbstractVector{<:Real}`: the samples (Pa); converted to the setup's float type when
  needed. Must be non-empty and finite.
- `fs::Real`: sampling frequency in Hz; must be positive and finite.

Throws an `ArgumentError` for invalid samples or `fs`, and when the sound is too short for
the analysis window.

# Outputs
Read with [`get_setup`](@ref), [`get_xmin`](@ref), [`get_xmax`](@ref) (time domain, s),
[`get_dt`](@ref), [`get_t1`](@ref) (time step and first frame centre, s),
[`get_ceiling`](@ref) (Hz), [`get_max_candidates`](@ref), [`get_time`](@ref) (frame
centres), [`get_frequency`](@ref) (F0 per frame, 0 when unvoiced), [`get_strength`](@ref),
[`get_intensity`](@ref) and [`get_candidates`](@ref).

# Examples
```julia
pitch = Pitch(x, 16000; method=CcNormal(), resolution=Float64)
f0 = pitch_values(pitch)
```

See also [`pitch_values`](@ref), [`pitch_at`](@ref), [`isvoiced`](@ref).
"""
struct Pitch{T, S<:AbstractSetup{T}} <: AbstractResult{T}
    setup::S
    xmin::Float64
    xmax::Float64
    dt::Float64
    t1::Float64
    ceiling::Float64
    max_candidates::Int
    time::Vector{T}
    frequency::Vector{T}
    strength::Vector{T}
    intensity::Vector{T}
    candidates::Vector{Vector{PitchCandidate{T}}}
end

function Base.show(io::IO, p::Pitch{T}) where {T}
    nvoiced = count(>(0), p.frequency)
    print(io, "Pitch{$T}(", length(p.time), " frames, dt = ", p.dt, " s, ", nvoiced,
          " voiced, ceiling = ", p.ceiling, " Hz)")
end

# The Float64 output of one periodicity analysis, before conversion to the setup's type.
# Fields as in `Pitch`; `candidates[i][1]` is the candidate the path finder selected.
struct _PitchTrack
    xmin::Float64
    xmax::Float64
    dt::Float64
    t1::Float64
    ceiling::Float64
    max_candidates::Int
    time::Vector{Float64}
    frequency::Vector{Float64}
    strength::Vector{Float64}
    intensity::Vector{Float64}
    candidates::Vector{Vector{PitchCandidate{Float64}}}
end

# The fields of a `Pitch{T}` (after the setup) from a track; no copies when `T` is Float64.
pitch_fields(::Type{T}, tr::_PitchTrack) where {T} =
    (tr.xmin, tr.xmax, tr.dt, tr.t1, tr.ceiling, tr.max_candidates,
     convert(Vector{T}, tr.time), convert(Vector{T}, tr.frequency),
     convert(Vector{T}, tr.strength), convert(Vector{T}, tr.intensity),
     convert(Vector{Vector{PitchCandidate{T}}}, tr.candidates))

# The Float64 track of a pitch contour, for the analyses that take a `Pitch` as input.
_PitchTrack(p::Pitch) =
    _PitchTrack(p.xmin, p.xmax, p.dt, p.t1, p.ceiling, p.max_candidates,
               convert(Vector{Float64}, p.time), convert(Vector{Float64}, p.frequency),
               convert(Vector{Float64}, p.strength), convert(Vector{Float64}, p.intensity),
               convert(Vector{Vector{PitchCandidate{Float64}}}, p.candidates))

# Axis of the frames of a pitch contour (Praat's `Sampled` of a `Pitch`).
pitch_axis(p::Union{Pitch, _PitchTrack}) =
    SampledAxis(length(p.time), p.dt, p.t1, p.xmin, p.xmax)

# ---------------------------------------------------------------------------------------- #
#                                      public methods                                      #
# ---------------------------------------------------------------------------------------- #
function Pitch(x::AbstractVector{T}, fs::Real, setup::PitchSetup{T}) where {T}
    check_signal(x)
    check_sampling_frequency(fs)
    check_pitch_duration(length(x), fs, setup)
    return Pitch(setup, _Pitch(x, Float64(fs), setup)...)
end

# other element types are converted, then forwarded to the core-format method
Pitch(x::AbstractVector, fs::Real, setup::AbstractSetup{T}) where {T} =
    Pitch(convert_signal(T, x), fs, setup)

# convenience: keywords go straight to the setup
Pitch(x::AbstractVector, fs::Real; kwargs...) = Pitch(x, fs, PitchSetup(; kwargs...))

# Core of `Pitch` for `PitchSetup`: the fields of the result after the setup.
function _Pitch(x::AbstractVector{T}, fs::Float64, setup::PitchSetup{T}) where {T}
    track = pitch_track(convert(Vector{Float64}, x), fs, setup)
    return pitch_fields(T, track)
end

# check_signal(x): a sound must be non-empty and hold finite samples only.
function check_signal(x::AbstractVector)
    isempty(x) && throw(ArgumentError("the signal must not be empty"))
    @inbounds for i in eachindex(x)
        v = x[i]
        (v === missing || v === nothing) &&
            throw(ArgumentError("the signal must not contain $(repr(v)), found at " *
                                "index $i"))
        isfinite(v) || throw(ArgumentError("the signal must be finite, got $v at index $i"))
    end
    return nothing
end

# convert_signal(T, x) -> Vector{T}: the samples converted to the setup's float type.
# `missing` and `nothing` are rejected first, since they cannot be converted; NaN and Inf
# are left to `check_signal` in the core-format method, so every sample is checked once.
function convert_signal(::Type{T}, x::AbstractVector) where {T<:AbstractFloat}
    @inbounds for i in eachindex(x)
        v = x[i]
        (v === missing || v === nothing) &&
            throw(ArgumentError("the signal must not contain $(repr(v)), found at " *
                                "index $i"))
    end
    return T.(x)
end

# check_sampling_frequency(fs): a positive, finite sampling frequency in Hz.
function check_sampling_frequency(fs::Real)
    isfinite(fs) && fs > 0 ||
        throw(ArgumentError("the sampling frequency must be positive and finite, got $fs"))
    return nothing
end

# check_pitch_duration(nx, fs, params): the sound must hold one frame of the periodicity
# analysis (Pitch, Harmonicity) and the window must span at least four samples.
function check_pitch_duration(nx::Int, fs::Real, params)
    window = PitchWindow(params, 1 / Float64(fs))
    check_duration(nx, fs, window.framing, "the pitch analysis window")
    window.halfnsamp_window ≥ 2 ||
        throw(ArgumentError("the analysis window ($(window.dt_window) s) is too short " *
                            "for the sampling frequency $fs Hz"))
    return nothing
end

# check_duration(nx, fs, min_duration, what): the sound of `nx` samples at `fs` Hz must last
# at least `min_duration` seconds, the physical length of the analysis window `what`.
# The duration is `nx * (1 / fs)`, as the analyses compute it from the sampling period.
function check_duration(nx::Int, fs::Real, min_duration::Real, what::AbstractString)
    duration = nx * (1 / Float64(fs))
    duration ≥ min_duration ||
        throw(ArgumentError("the sound ($duration s) is shorter than $what " *
                            "($min_duration s)"))
    return nothing
end

# ---------------------------------------------------------------------------------------- #
#                                     pitch queries                                        #
# ---------------------------------------------------------------------------------------- #
@inline is_voiced_frequency(f::Real, ceiling::Real) = f > 0 && f < ceiling

"""
    isvoiced(p::Pitch, i::Integer) -> Bool

Whether frame `i` of `p` is voiced: its F0 is positive and below the pitch ceiling.

See also [`pitch_values`](@ref).
"""
isvoiced(p::Pitch, i::Integer) = is_voiced_frequency(p.frequency[i], p.ceiling)

"""
    pitch_values(p::Pitch{T}) -> Vector{T}

Selected F0 of every frame in Hz, with `NaN` for the unvoiced frames.

See also [`pitch_at`](@ref), [`get_frequency`](@ref).
"""
pitch_values(p::Pitch{T}) where {T} = voiced_values(p.frequency, p.ceiling)

voiced_values(frequency::Vector{T}, ceiling::Real) where {T} =
    T[is_voiced_frequency(f, ceiling) ? f : T(NaN) for f in frequency]

"""
    pitch_at(p::Pitch{T}, t::Real; interpolate::Bool=true) -> T

F0 in Hz at time `t` (Praat's `Pitch: Get value at time...` in Hertz). With
`interpolate = true` it is linearly interpolated between neighbouring voiced frames,
otherwise it is the value of the nearest frame. `NaN` when unvoiced or outside the time
domain.

See also [`pitch_values`](@ref).
"""
pitch_at(p::Pitch, t::Real; interpolate::Bool = true) =
    sampled_value_at(pitch_values(p), pitch_axis(p), t, interpolate)

# ---------------------------------------------------------------------------------------- #
#                                   periodicity analysis                                   #
# ---------------------------------------------------------------------------------------- #

# Window geometry of a periodicity analysis at sampling period `dx`.
# - `periods_per_window`: effective number (doubled for `AcGaussian`).
# - `dt_window`: window duration (s); `nsamp_window = 2 halfnsamp_window` its number of
#   samples, where Praat takes `halfnsamp_window` one sample short of half the window.
# - `framing`: duration of sound each frame needs (s).
struct PitchWindow
    periods_per_window::Float64
    dt_window::Float64
    nsamp_window::Int
    halfnsamp_window::Int
    framing::Float64
end

function PitchWindow(setup::PitchSetup, dx::Float64)
    method = get_method(setup)
    pitch_low = get_low(setup.pitchrange)
    periods = setup.periods_per_window * window_factor(method)
    dt_window = periods / pitch_low
    halfnsamp_window = floor(Int, dt_window / dx) ÷ 2 - 1
    framing = framing_duration(method, pitch_low, dt_window)
    return PitchWindow(periods, dt_window, 2halfnsamp_window, halfnsamp_window, framing)
end

# Constants of one analysis, shared by every frame.
# - `nsamp_period`: samples in one period of the pitch floor; `halfnsamp_period` half of
#   it plus one. They bound the local mean and the local peak.
# - `maximum_lag`: largest lag of the candidates (samples).
# - `brent_ixmax`: lags `-brent_ixmax:brent_ixmax` of the correlation are kept in `y`.
# - `global_peak`: largest absolute deviation of the sound from its mean.
struct PitchFrameParams{T<:AbstractFloat,M<:AbstractPitchMethod}
    method::Type{M}
    pitch_floor::Int
    max_candidates::Int
    voicing_threshold::T
    octave_cost::T
    dt_window::Float64
    nsamp_window::Int
    halfnsamp_window::Int
    maximum_lag::Int
    nsamp_period::Int
    halfnsamp_period::Int
    brent_ixmax::Int
    global_peak::Float64
end

# Scratch memory of the autocorrelation methods, shared by every frame.
# - `window::Vector{Float64}`: the analysis window, length `nsamp_window`.
# - `window_r::Vector{Float64}`: normalized autocorrelation of the window, indexed by lag
#   + 1; the first `nsamp_window` entries are used.
# - `frame::Vector{Float64}`: windowed frame zero-padded to `nsamp_fft` samples.
# - `spectrum::Vector{ComplexF64}`: its spectrum, then its power spectrum (`nsamp_fft ÷ 2
#   + 1` bins).
# - `ac::Vector{Float64}`: the frame's autocorrelation, indexed by lag + 1 (`nsamp_fft`).
# - `forward`, `backward`: FFTW plans between `frame` and `spectrum`.
struct AcBuffer{P1, P2}
    window::Vector{Float64}
    window_r::Vector{Float64}
    frame::Vector{Float64}
    spectrum::Vector{ComplexF64}
    ac::Vector{Float64}
    forward::P1
    backward::P2
end

function AcBuffer(method::Union{Type{AcHanning},Type{AcGaussian}}, nsamp_window::Int)
    # the FFT must hold the window plus the interpolated part of the correlation
    nsamp_fft = 1
    while nsamp_fft < nsamp_window * (1 + interpolation_depth(method))
        nsamp_fft *= 2
    end
    window = analysis_window(method, nsamp_window)
    frame = zeros(nsamp_fft)
    spectrum = zeros(ComplexF64, nsamp_fft ÷ 2 + 1)
    forward = plan_rfft(frame)
    backward = plan_irfft(spectrum, nsamp_fft)
    # normalized autocorrelation of the window, which the frame's is divided by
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
    return AcBuffer(window, window_r, frame, spectrum, zeros(nsamp_fft), forward, backward)
end

@inline analysis_window(::Type{AcHanning}, n::Int) = hanning_window(Float64, n)
@inline analysis_window(::Type{AcGaussian}, n::Int) = gaussian_window(Float64, n)

# Scratch memory of the cross-correlation methods: the frame (mean-subtracted samples,
# length `nsamp_window`), used for the local peak only.
struct CcBuffer
    frame::Vector{Float64}
end

@inline pitch_buffer(method::Union{Type{AcHanning},Type{AcGaussian}}, nsamp_window::Int) =
    AcBuffer(method, nsamp_window)
@inline pitch_buffer(::Union{Type{CcNormal},Type{CcAccurate}}, nsamp_window::Int) =
    CcBuffer(zeros(nsamp_window))

# pitch_track(x, fs, params) -> _PitchTrack: Praat's `Sound_to_Pitch_any`, the candidates
# of every frame and the Viterbi path through them. The caller has checked the duration
# (`check_pitch_duration`).
function pitch_track(x::Vector{Float64}, fs::Float64, setup::PitchSetup)
    axis = sound_axis(length(x), fs)
    dx = axis.dx
    pitch_low = get_low(setup.pitchrange)
    pitch_hi = get_hi(setup.pitchrange)
    maxncand = setup.max_candidates
    if maxncand < pitch_hi / pitch_low
        maxncand = floor(Int, pitch_hi / pitch_low)
    end
    # the automatic time step uses the nominal window, before the Gaussian doubling
    dt = setup.time_step > 0 ? setup.time_step :
         setup.periods_per_window / pitch_low / 4.0
    win = PitchWindow(setup, dx)
    nsamp_period = floor(Int, 1.0 / dx / pitch_low)
    pitch_ceiling = min(pitch_hi, 0.5 / dx)
    maximum_lag = min(floor(Int, win.nsamp_window / win.periods_per_window) + 2,
                      win.nsamp_window)
    nframes, t1 = short_term_analysis(axis, win.framing, dt)
    times = frame_times(Float64, nframes, dt, t1)

    # largest deviation from the mean, the reference of the silence decision
    mean_x = sum(x) / length(x)
    global_peak = 0.0
    @inbounds for v in x
        global_peak = max(global_peak, abs(v - mean_x))
    end
    if global_peak == 0.0
        candidates = [[PitchCandidate(0.0, 0.0)] for _ in 1:nframes]
        return _PitchTrack(axis.xmin, axis.xmax, dt, t1, pitch_ceiling, maxncand, times,
                          zeros(nframes), zeros(nframes), zeros(nframes), candidates)
    end

    method = get_method(setup)
    brent_ixmax = floor(Int, win.nsamp_window * interpolation_depth(method))
    frame_params = PitchFrameParams(method, pitch_low, maxncand, setup.voicing_threshold,
                                    setup.octave_cost, win.dt_window, win.nsamp_window,
                                    win.halfnsamp_window, maximum_lag, nsamp_period,
                                    nsamp_period ÷ 2 + 1, brent_ixmax, global_peak)
    buffer = pitch_buffer(method, win.nsamp_window)
    y = zeros(2brent_ixmax + 1)
    imax = zeros(Int, maxncand)

    # candidates of every frame; each frame's candidate list is part of the output
    candidates = Vector{Vector{PitchCandidate{Float64}}}(undef, nframes)
    intensity = Vector{Float64}(undef, nframes)
    for iframe in 1:nframes
        candidates[iframe], intensity[iframe] =
            pitch_frame(x, axis, times[iframe], frame_params, buffer, y, imax)
    end

    # the best path through the candidates
    pitch_path_finder!(candidates, intensity, dt, setup.silence_threshold,
                       setup.voicing_threshold, setup.octave_cost,
                       setup.octave_jump_cost, setup.voiced_unvoiced_cost, pitch_ceiling)
    frequency = Vector{Float64}(undef, nframes)
    strength = Vector{Float64}(undef, nframes)
    @inbounds for i in 1:nframes
        c = candidates[i][1]
        frequency[i] = is_voiced_frequency(c.frequency, pitch_ceiling) ? c.frequency : 0.0
        strength[i] = c.strength
    end
    return _PitchTrack(axis.xmin, axis.xmax, dt, t1, pitch_ceiling, maxncand, times,
                      frequency, strength, intensity, candidates)
end

# Copy the frame centred at `right_sample` into the buffer, minus the local mean; the
# autocorrelation methods also apply the window and zero-pad to the FFT length.
function fill_frame!(buffer::AcBuffer, x::Vector{Float64}, start_sample::Int,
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

function fill_frame!(buffer::CcBuffer, x::Vector{Float64}, start_sample::Int,
                     local_mean::Float64, nsamp_window::Int)
    frame = buffer.frame
    nx = length(x)
    @inbounds for j in 1:nsamp_window
        i = start_sample + j - 1
        frame[j] = 1 ≤ i ≤ nx ? x[i] - local_mean : 0.0
    end
    return frame
end

# Normalized autocorrelation of the windowed frame into `y` (`r[lag] == y[lag + B + 1]`
# for `|lag| ≤ B`), divided by the window's own autocorrelation.
function correlate!(y::Vector{Float64}, buffer::AcBuffer, ::Vector{Float64}, ::SampledAxis,
                    ::Float64, ::Float64, fp::PitchFrameParams)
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
function correlate!(y::Vector{Float64}, ::CcBuffer, x::Vector{Float64}, axis::SampledAxis,
                    t::Float64, local_mean::Float64, fp::PitchFrameParams)
    nsamp_window = fp.nsamp_window
    B = fp.brent_ixmax
    start_time = t - 0.5 * (1.0 / fp.pitch_floor + fp.dt_window)
    first_sample = max(1, x_to_low_index(axis, start_time))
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
        # the running sum `sumy2` can drift just below zero by cancellation over
        # (near-)silent stretches; C's sqrt would give NaN there, Julia's throws
        denom = sumx2 * sumy2
        r = denom > 0.0 ? product / sqrt(denom) : 0.0
        y[B+1+i] = r
        y[B+1-i] = r
    end
    return y
end

# pitch_frame(x, axis, t, fp, buffer, y, imax) -> (candidates, intensity): Praat's
# `Sound_into_PitchFrame`, the candidates of the frame centred at `t` (the unvoiced one
# first) and its relative local peak.
function pitch_frame(x::Vector{Float64}, axis::SampledAxis, t::Float64,
                     fp::PitchFrameParams, buffer, y::Vector{Float64}, imax::Vector{Int})
    nx = axis.nx
    dx = axis.dx
    B = fp.brent_ixmax
    nsamp_window = fp.nsamp_window
    left_sample = x_to_low_index(axis, t)
    right_sample = left_sample + 1

    # local mean, over one longest period to both sides
    s0 = max(1, right_sample - fp.nsamp_period)
    s1 = min(nx, left_sample + fp.nsamp_period)
    local_mean = 0.0
    @inbounds for i in s0:s1
        local_mean += x[i]
    end
    local_mean /= 2 * fp.nsamp_period

    # the frame, mean-subtracted (and windowed for the ac methods)
    frame = fill_frame!(buffer, x, right_sample - fp.halfnsamp_window, local_mean,
                        nsamp_window)

    # local peak, over half a longest period to both sides
    local_peak = 0.0
    j0 = max(1, fp.halfnsamp_window + 1 - fp.halfnsamp_period)
    j1 = min(nsamp_window, fp.halfnsamp_window + fp.halfnsamp_period)
    @inbounds for j in j0:j1
        local_peak = max(local_peak, abs(frame[j]))
    end
    intensity = local_peak > fp.global_peak ? 1.0 : local_peak / fp.global_peak

    # the unvoiced candidate; the list is the frame's output, so it is allocated per frame
    candidates = [PitchCandidate(0.0, 0.0)]
    local_peak == 0.0 && return candidates, intensity

    correlate!(y, buffer, x, axis, t, local_mean, fp)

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
        strength_max = interpolate_sinc(y, 1.0 / dx / freq_max + B + 1, 30)
        strength_max > 1.0 && (strength_max = 1.0 / strength_max)
        # a free place, or the place of the weakest candidate if it is weaker
        place = 0
        if length(candidates) < maxn
            push!(candidates, PitchCandidate(0.0, 0.0))
            place = length(candidates)
        else
            weakest = 2.0
            for iweak in 2:maxn
                c = candidates[iweak]
                local_strength = c.strength -
                                 fp.octave_cost * log2(fp.pitch_floor / c.frequency)
                if local_strength < weakest
                    weakest = local_strength
                    place = iweak
                end
            end
            if strength_max - fp.octave_cost * log2(fp.pitch_floor / freq_max) ≤ weakest
                place = 0
            end
        end
        if place != 0
            candidates[place] = PitchCandidate(freq_max, strength_max)
            imax[place] = i
        end
    end

    # second pass: refine every candidate by maximizing the sinc interpolation
    @inbounds for i in 2:length(candidates)
        refine_candidate(fp.method, candidates[i].frequency) || continue
        ymid, xmid = candidates[i].frequency > 0.3 / dx ?
            improve_extremum(y, imax[i] + B + 1, SincPeak{700}(), true) :
            improve_extremum(y, imax[i] + B + 1, brent_peak(fp.method), true)
        xmid -= B + 1
        ymid > 1.0 && (ymid = 1.0 / ymid)
        candidates[i] = PitchCandidate(1.0 / dx / xmid, ymid)
    end
    return candidates, intensity
end

# pitch_path_finder!(candidates, intensity, dt, ...): Praat's `Pitch_pathFinder`, the
# Viterbi search for the cheapest path through the candidates; afterwards the candidate on
# the path is swapped into the first place of each frame.
function pitch_path_finder!(
    candidates::Vector{Vector{PitchCandidate{Float64}}},
    intensity::Vector{Float64},
    dt::Float64,
    silence_threshold::T,
    voicing_threshold::T,
    octave_cost::T,
    octave_jump_cost::T,
    voiced_unvoiced_cost::T,
    ceiling::Float64
) where {T<:AbstractFloat}
    nframes = length(candidates)
    nframes == 0 && return candidates
    maxn = maximum(length, candidates)
    # the costs are defined for a time step of 10 ms
    time_step_correction = 0.01 / dt
    octave_jump_cost *= time_step_correction
    voiced_unvoiced_cost *= time_step_correction
    delta = zeros(maxn, nframes)
    psi = zeros(Int, maxn, nframes)
    # local scores: the voicing strength for the unvoiced candidate, the strength minus the
    # octave cost for the voiced ones
    @inbounds for iframe in 1:nframes
        unvoiced_strength = silence_threshold ≤ 0 ? 0.0 :
            2.0 - intensity[iframe] / (silence_threshold / (1.0 + voicing_threshold))
        unvoiced_strength = voicing_threshold + max(0.0, unvoiced_strength)
        for (icand, c) in enumerate(candidates[iframe])
            voiceless = !is_voiced_frequency(c.frequency, ceiling)
            delta[icand, iframe] = voiceless ? unvoiced_strength :
                c.strength - octave_cost * log2(ceiling / c.frequency)
        end
    end
    # forward pass: best predecessor of every candidate
    @inbounds for iframe in 2:nframes
        prev = candidates[iframe-1]
        cur = candidates[iframe]
        for icand2 in eachindex(cur)
            f2 = cur[icand2].frequency
            current_voiceless = !is_voiced_frequency(f2, ceiling)
            best = -1e30
            place = 0
            for icand1 in eachindex(prev)
                f1 = prev[icand1].frequency
                previous_voiceless = !is_voiced_frequency(f1, ceiling)
                transition_cost = if current_voiceless
                    previous_voiceless ? 0.0 : voiced_unvoiced_cost
                else
                    previous_voiceless ? voiced_unvoiced_cost :
                        octave_jump_cost * abs(log2(f1 / f2))
                end
                value = delta[icand1, iframe-1] - transition_cost + delta[icand2, iframe]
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

# ---------------------------------------------------------------------------------------- #
#                  candidate bookkeeping of the spectral pitch analyses                    #
# ---------------------------------------------------------------------------------------- #
# Translations of `dwtools/Pitch_extensions.cpp`, used by SHS and SPINET.

# Pitch_Frame_addPitch: append a candidate, or replace the weakest voiced one when full.
function frame_add_pitch!(c::Vector{PitchCandidate{Float64}}, f::Float64,
                          strength::Float64, maxn::Int)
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
function frame_get_pitch(c::Vector{PitchCandidate{Float64}})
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
# `max_strength`, and move the winner (or the unvoiced candidate when `max_strength` is
# below `unvoiced_criterion`) to the front.
function frame_resize_strengths!(c::Vector{PitchCandidate{Float64}}, max_strength::Float64,
                                 unvoiced_criterion::Float64)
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
            c[i] = PitchCandidate(c[i].frequency,
                                  c[i].strength * (max_strength / strongest))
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

# The track of per-frame candidate lists whose first candidate is the selected one.
function track_from_candidates(xmin::Float64, xmax::Float64, dt::Float64, t1::Float64,
                               ceiling::Float64, maxn::Int, times::Vector{Float64},
                               intensity::Vector{Float64},
                               candidates::Vector{Vector{PitchCandidate{Float64}}})
    n = length(candidates)
    frequency = Vector{Float64}(undef, n)
    strength = Vector{Float64}(undef, n)
    for i in 1:n
        c = candidates[i][1]
        frequency[i] = is_voiced_frequency(c.frequency, ceiling) ? c.frequency : 0.0
        strength[i] = c.strength
    end
    return _PitchTrack(xmin, xmax, dt, t1, ceiling, maxn, times, frequency, strength,
                      intensity, candidates)
end
