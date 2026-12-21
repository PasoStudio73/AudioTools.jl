# SPINET pitch analysis: translation of Praat's Sound_to_Pitch_SPINET, Sound_to_SPINET and
# SPINET_to_Pitch (dwtools/Sound_to_Pitch2.cpp, Sound_to_SPINET.cpp, SPINET_to_Pitch.cpp).
#
# Reference: M. Cohen, S. Grossberg & L. Wyse (1995): "A spectral network model of pitch
# perception." Journal of the Acoustical Society of America 98: 862–879.
#
# Note on fidelity: Praat's Sound_to_SPINET calls Sound_createGammaTone with the frequency
# and bandwidth arguments swapped (a 1.02 Hz "carrier" whose envelope decays with the
# filter's centre frequency). This translation reproduces that behaviour so that the
# results agree with Praat and Parselmouth.
# Praat also accumulates the excitatory and inhibitory normalisation sums in uninitialised
# memory (`raw_VEC`), which makes its output depend on leftover heap contents. Here the
# sums start at zero, the evident intent; with that one line fixed in Praat, both agree to
# ~1e-12.
#
# Computed in Float64, like the other pitch analyses (see pitch_shs.jl).

# ---------------------------------------------------------------------------------------- #
#                                          setup                                           #
# ---------------------------------------------------------------------------------------- #
"""
    PitchSpinetSetup(; kwargs...)

Parameters of the pitch analysis with the SPINET spatial pitch network (Praat's
`Sound: To Pitch (SPINET)...`, Cohen, Grossberg & Wyse 1995), run by [`Pitch`](@ref): a
bank of gammatone filters equally spaced on the ERB scale, on-centre off-surround
interactions between the filter energies, and weighted harmonic summation on a
logarithmic frequency axis. No path finder is applied; a frame whose relative strength is
below 0.45 is unvoiced.

# Keywords
- `time_step::Real=0.005`: time between frames in s (at least one sample); must be > 0.
- `window_length::Real=0.04`: length of the Gaussian analysis window in s; must be > 0.
- `minimum_filter_frequency::Real=70.0`: centre of the lowest filter (Hz); must be > 0,
  below `maximum_filter_frequency` and below `pitch_ceiling`.
- `maximum_filter_frequency::Real=5000.0`: centre of the highest filter (Hz), lowered to
  the Nyquist frequency.
- `number_of_filters::Integer=250`: must be ≥ 2.
- `pitch_ceiling::Real=500.0`: highest pitch in Hz.
- `max_candidates::Integer=15`: candidates per frame; must be ≥ 1.
- `resolution::Type=Float32`: the float type `T` of the results.

Every invalid value throws an `ArgumentError`; so does an all-zero sound.

# Examples
```julia
pitch = Pitch(x, fs, PitchSpinetSetup(; number_of_filters=100))
```

See also [`Pitch`](@ref), [`PitchSetup`](@ref), [`PitchShsSetup`](@ref).
"""
struct PitchSpinetSetup{T} <: AbstractPitchSetup{T}
    time_step::Float64
    window_length::Float64
    minimum_filter_frequency::Float64
    maximum_filter_frequency::Float64
    number_of_filters::Int
    pitch_ceiling::Float64
    max_candidates::Int

    function PitchSpinetSetup(;
        time_step::Real = 0.005,
        window_length::Real = 0.04,
        minimum_filter_frequency::Real = 70.0,
        maximum_filter_frequency::Real = 5000.0,
        number_of_filters::Integer = 250,
        pitch_ceiling::Real = 500.0,
        max_candidates::Integer = 15,
        resolution::Type{T} = Float32
    ) where {T<:AbstractFloat}
        check_positive(:time_step, time_step)
        check_positive(:window_length, window_length)
        check_positive(:minimum_filter_frequency, minimum_filter_frequency)
        check_finite(:maximum_filter_frequency, maximum_filter_frequency)
        check_less(:minimum_filter_frequency, minimum_filter_frequency,
                   :maximum_filter_frequency, maximum_filter_frequency)
        check_finite(:pitch_ceiling, pitch_ceiling)
        check_less(:minimum_filter_frequency, minimum_filter_frequency,
                   :pitch_ceiling, pitch_ceiling)
        check_at_least(:number_of_filters, number_of_filters, 2)
        check_at_least(:max_candidates, max_candidates, 1)
        new{T}(time_step, window_length, minimum_filter_frequency, maximum_filter_frequency,
               number_of_filters, pitch_ceiling, max_candidates)
    end
end

# ---------------------------------------------------------------------------------------- #
#                                      public methods                                      #
# ---------------------------------------------------------------------------------------- #
function Pitch(x::AbstractVector{T}, fs::Real, setup::PitchSpinetSetup{T}) where {T}
    check_signal(x)
    check_sampling_frequency(fs)
    check_not_silent(x)
    check_duration(length(x), fs, setup.window_length, "the SPINET analysis window")
    check_spinet_frequencies(fs, setup)
    return Pitch(setup, _Pitch(x, Float64(fs), setup)...)
end

# Core of `Pitch` for `PitchSpinetSetup`.
function _Pitch(x::AbstractVector{T}, fs::Float64, setup::PitchSpinetSetup{T}) where {T}
    return pitch_fields(T, spinet_track(convert(Vector{Float64}, x), fs, setup))
end

# ---------------------------------------------------------------------------------------- #
#                                        algorithm                                         #
# ---------------------------------------------------------------------------------------- #

# Exponent of the on-centre off-surround kernels (and order of the gammatone filters).
const SPINET_GAMMA = 4

@inline spinet_kernel(x::Float64) = 1.0 / (1.0 + x * x)^SPINET_GAMMA

# The ERB grid of the filter bank: lowest ERB rate, step, and the highest centre (Hz).
function spinet_erb_grid(fs::Float64, setup::PitchSpinetSetup)
    fmax = min(setup.maximum_filter_frequency, fs / 2.0)
    min_erb = hertz_to_erb(setup.minimum_filter_frequency)
    max_erb = hertz_to_erb(fmax)
    derb = (max_erb - min_erb) / setup.number_of_filters
    return min_erb, derb
end

# Points of the log2 frequency axis of `SPINET_to_Pitch` (48 per octave) between the
# lowest and the highest filter.
function spinet_points(min_erb::Float64, derb::Float64, nfilters::Int)
    fmin_hz = erb_to_hertz(min_erb)
    fmax_hz = erb_to_hertz(min_erb + (nfilters - 1) * derb)
    return (praat_log2(fmax_hz) - praat_log2(fmin_hz)) * 48
end

# spinet_track(x, fs, setup) -> PitchTrack: Praat's `Sound_to_Pitch_SPINET`.
function spinet_track(x::Vector{Float64}, fs::Float64, setup::PitchSpinetSetup)
    axis = sound_axis(length(x), fs)
    dx = axis.dx
    nfilters = setup.number_of_filters
    maxn = setup.max_candidates
    ceiling = setup.pitch_ceiling
    window_duration = setup.window_length
    gamma = SPINET_GAMMA
    b = 1.02
    excitation_erb = 0.4
    inhibition_erb = 0.6
    dt = max(setup.time_step, dx)
    nframes, t1 = short_term_analysis(axis, window_duration, dt)
    times = frame_times(Float64, nframes, dt, t1)
    min_erb, derb = spinet_erb_grid(fs, setup)
    f = [erb_to_hertz(min_erb + (i - 1) * derb) for i in 1:nfilters]
    bw = [2π * b * (fi * (6.23e-6 * fi + 93.39e-3) + 28.52) for fi in f]

    # cochlear filter bank: the energy of every gammatone filter output per frame,
    # filtering by FFT convolution with 0.1 s of impulse response
    nwin = round(Int, window_duration * fs, RoundNearestTiesAway)
    window = gaussian_window(Float64, nwin)
    ngt = round_tie_up(0.1 * fs)
    n3 = axis.nx + ngt - 1
    nfft = nextpow2(n3)
    buf = zeros(nfft)
    plan = plan_rfft(buf)
    copyto!(buf, x)
    signal_spectrum = plan * buf
    filter_spectrum = similar(signal_spectrum)
    filtered = Vector{Float64}(undef, nfft)
    iplan = plan_irfft(filter_spectrum, nfft)
    # the domain of Praat's Sounds_convolve
    faxis = SampledAxis(n3, dx, 2 * axis.x1, 0.0, axis.xmax + 0.1)
    y = zeros(nfilters, nframes)
    for i in 1:nfilters
        fi = f[i]
        bb = (fi / 1000.0) * exp(-fi / 1000.0)
        tgamma_max = (gamma - 1) / bw[i]
        gamma_max_amplitude = ((gamma - 1) / (ℯ * bw[i]))^(gamma - 1)
        time_correction = tgamma_max - window_duration / 2.0
        fill!(buf, 0.0)
        for k in 1:ngt
            t = (k - 0.5) * dx
            buf[k] = t^(gamma - 1) * exp(-2π * fi * t) * cos(2π * b * t)   # sic, see above
        end
        mul!(filter_spectrum, plan, buf)
        filter_spectrum .*= signal_spectrum
        mul!(filtered, iplan, filter_spectrum)
        for j in 1:nframes
            index = x_to_nearest_index(faxis, times[j] + time_correction)
            s2 = 0.0
            @inbounds for k in 1:nwin
                jj = index - 1 + k
                v = (jj < 1 || jj > n3 ? 0.0 : filtered[jj]) * window[k]
                s2 += v * v
            end
            power = sqrt(s2) * dx / window_duration
            y[i, j] = power * bb / gamma_max_amplitude
        end
    end

    # on-centre off-surround interactions: `weights[k, i]` is the weight of filter k for i
    weights = Matrix{Float64}(undef, nfilters, nfilters)
    excitation = Vector{Float64}(undef, nfilters)
    inhibition = Vector{Float64}(undef, nfilters)
    for i in 1:nfilters
        for k in 1:nfilters
            fr = (f[k] - f[i]) / bw[i]
            excitation[k] = spinet_kernel(fr / excitation_erb)
            inhibition[k] = spinet_kernel(fr / inhibition_erb)
        end
        aex = sum(excitation)
        ain = sum(inhibition)
        for k in 1:nfilters
            weights[k, i] = excitation[k] / aex - inhibition[k] / ain
        end
    end
    sp = Matrix{Float64}(undef, nfilters, nframes)
    for j in 1:nframes, i in 1:nfilters
        acc = 0.0
        @inbounds for k in 1:nfilters
            acc += y[k, j] * weights[k, i]
        end
        sp[i, j] = acc > 0.0 ? acc : 0.0
    end

    # SPINET_to_Pitch: from the ERB axis to a log2 axis and weighted harmonic summation
    falloff = 0.15
    ppo = 48
    fmin_hz = erb_to_hertz(min_erb)
    fmax_hz = erb_to_hertz(min_erb + (nfilters - 1) * derb)
    fminl2 = praat_log2(fmin_hz)
    points = spinet_points(min_erb, derb, nfilters)
    dfl2 = (praat_log2(fmax_hz) - fminl2) / (points - 1)
    nfreq = floor(Int, points)
    max_harmonic = floor(Int, fmax_hz / fmin_hz)
    fl2 = [praat_log2(erb_to_hertz(min_erb + (i - 1) * derb)) for i in 1:nfilters]
    power = [sum(view(sp, :, j)) for j in 1:nframes]
    max_power = maximum(power; init = 0.0)
    y2 = Vector{Float64}(undef, nfilters)
    u = Vector{Float64}(undef, nfilters - 1)
    pitchv = Vector{Float64}(undef, nfreq)
    sumspec = Vector{Float64}(undef, nfreq)
    column = Vector{Float64}(undef, nfilters)
    candidates = Vector{Vector{PitchCandidate{Float64}}}(undef, nframes)
    intensity = power ./ max_power
    max_strength = 0.0
    for j in 1:nframes
        copyto!(column, view(sp, :, j))
        spline_second_derivatives!(y2, fl2, column, u)
        for k in 1:nfreq
            pitchv[k] = spline_interpolate(fl2, column, y2, fminl2 + (k - 1) * dfl2)
            sumspec[k] = 0.0
        end
        for m in 1:max_harmonic
            hm = 1 - falloff * praat_log2(m)
            kb = 1 + floor(Int, ppo * praat_log2(m))
            @inbounds for k in kb:nfreq
                pitchv[k] > 0.0 && (sumspec[k-kb+1] += pitchv[k] * hm)
            end
        end
        # parabolic maxima of the sum are the candidates; the list is the frame's output
        c = PitchCandidate{Float64}[]
        frame_add_pitch!(c, 0.0, 0.0, maxn)
        @inbounds for k in 2:nfreq-1
            y1 = sumspec[k-1]
            ym = sumspec[k]
            y3 = sumspec[k+1]
            (ym > y1 && ym ≥ y3) || continue
            denum = y1 - 2.0 * ym + y3
            tmp = y3 - 4.0 * ym
            xoff = dfl2 * (y1 - y3) / (2 * denum)
            fr = 2.0^(fminl2 + (k - 1) * dfl2 + xoff)
            strength = (2.0 * y1 * (4.0 * ym + y3) - y1 * y1 - tmp * tmp) / (8.0 * denum)
            strength > max_strength && (max_strength = strength)
            frame_add_pitch!(c, fr, strength, maxn)
        end
        candidates[j] = c
    end
    for j in 1:nframes
        _, local_strength = frame_get_pitch(candidates[j])
        frame_resize_strengths!(candidates[j], local_strength / max_strength, 0.45)
    end
    return track_from_candidates(axis.xmin, axis.xmax, dt, t1, ceiling, maxn, times,
                                 intensity, candidates)
end
