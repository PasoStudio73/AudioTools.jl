# Subharmonic-summation pitch analysis: translation of Praat's Sound_to_Pitch_shs
# (dwtools/Sound_to_Pitch2.cpp).
#
# Reference: D. J. Hermes (1988): "Measurement of pitch by subharmonic summation."
# Journal of the Acoustical Society of America 83: 257–264.
#
# Computed in Float64, like the other pitch analyses: the candidates are parabolic peaks
# of a sum of spline-interpolated spectra, and their selection compares strengths that are
# often equal to many digits.

# ---------------------------------------------------------------------------------------- #
#                                          setup                                           #
# ---------------------------------------------------------------------------------------- #
"""
    PitchShsSetup(; kwargs...)

Parameters of the pitch analysis by subharmonic summation (Praat's
`Sound: To Pitch (shs)...`, Hermes 1988), run by [`Pitch`](@ref). The signal is resampled
to `2 maximum_frequency_component`; each frame of `2 / pitch_floor` s is Hamming-windowed,
its amplitude spectrum peak-enhanced, smoothed, interpolated on a logarithmic frequency
axis, weighted by an auditory sensitivity curve and summed over octave-shifted copies.
Candidate strengths are scaled by the correlation between two consecutive periods; a frame
whose correlation is below 0.52 is unvoiced. No path finder is applied.

# Keywords
- `time_step::Real=0.01`: time between frames in s; must be > 0.
- `pitch_floor::Real=50.0`: lowest pitch in Hz; must be > 0 and below `pitch_ceiling`.
- `max_candidates::Integer=15`: candidates per frame; must be ≥ 1.
- `maximum_frequency_component::Real=1250.0`: highest frequency analysed (Hz); must be
  ≥ `pitch_ceiling`.
- `max_subharmonics::Integer=15`: number of subharmonics summed; must be ≥ 0.
- `compression_factor::Real=0.84`: weight ratio of successive subharmonics; must be finite.
- `pitch_ceiling::Real=600.0`: highest pitch in Hz.
- `points_per_octave::Integer=48`: resolution of the logarithmic frequency axis; must be
  ≥ 1, and the axis from `pitch_floor` to `maximum_frequency_component` must hold at
  least 3 points.
- `resolution::Type=Float32`: the float type `T` of the results.

Every invalid value throws an `ArgumentError`.

# Examples
```julia
pitch = Pitch(x, fs, PitchShsSetup(; pitch_ceiling=400))
```

See also [`Pitch`](@ref), [`PitchSetup`](@ref), [`PitchSpinetSetup`](@ref).
"""
struct PitchShsSetup{T} <: AbstractPitchSetup{T}
    time_step::Float64
    pitch_floor::Float64
    max_candidates::Int
    maximum_frequency_component::Float64
    max_subharmonics::Int
    compression_factor::Float64
    pitch_ceiling::Float64
    points_per_octave::Int

    function PitchShsSetup(;
        time_step::Real = 0.01,
        pitch_floor::Real = 50.0,
        max_candidates::Integer = 15,
        maximum_frequency_component::Real = 1250.0,
        max_subharmonics::Integer = 15,
        compression_factor::Real = 0.84,
        pitch_ceiling::Real = 600.0,
        points_per_octave::Integer = 48,
        resolution::Type{T} = Float32
    ) where {T<:AbstractFloat}
        check_positive(:time_step, time_step)
        check_positive(:pitch_floor, pitch_floor)
        check_finite(:pitch_ceiling, pitch_ceiling)
        check_less(:pitch_floor, pitch_floor, :pitch_ceiling, pitch_ceiling)
        check_finite(:maximum_frequency_component, maximum_frequency_component)
        check_at_least(:maximum_frequency_component, maximum_frequency_component,
                       pitch_ceiling)
        check_at_least(:max_candidates, max_candidates, 1)
        check_at_least(:max_subharmonics, max_subharmonics, 0)
        check_finite(:compression_factor, compression_factor)
        check_at_least(:points_per_octave, points_per_octave, 1)
        check_shs_frequency_axis(pitch_floor, maximum_frequency_component,
                                 points_per_octave)
        new{T}(time_step, pitch_floor, max_candidates, maximum_frequency_component,
               max_subharmonics, compression_factor, pitch_ceiling, points_per_octave)
    end
end

# number of points of the logarithmic frequency axis from `fmin` to `fmax` Hz
shs_nfreq(fmin::Real, fmax::Real, points_per_octave::Integer) =
    floor(Int, (praat_log2(fmax) - praat_log2(fmin)) * points_per_octave)

# ---------------------------------------------------------------------------------------- #
#                                      public methods                                      #
# ---------------------------------------------------------------------------------------- #
function Pitch(x::AbstractVector{T}, fs::Real, setup::PitchShsSetup{T}) where {T}
    check_signal(x)
    check_sampling_frequency(fs)
    check_resampled_duration(length(x), fs, 2.0 * setup.maximum_frequency_component,
                             2.0 / setup.pitch_floor, "the SHS analysis window")
    return Pitch(setup, _Pitch(x, Float64(fs), setup)...)
end

# Core of `Pitch` for `PitchShsSetup`.
function _Pitch(x::AbstractVector{T}, fs::Float64, setup::PitchShsSetup{T}) where {T}
    return pitch_fields(T, shs_track(convert(Vector{Float64}, x), fs, setup))
end

# ---------------------------------------------------------------------------------------- #
#                                        algorithm                                         #
# ---------------------------------------------------------------------------------------- #

# Approximate mean of the samples between two times (Sound_approximateLocalSampleMean).
function local_sample_mean(x::Vector{Float64}, a::SampledAxis, t1::Float64, t2::Float64)
    n1 = max(1, x_to_nearest_index(a, t1))
    n2 = min(x_to_nearest_index(a, t2), a.nx)
    n1 > n2 && return NaN
    total = 0.0
    @inbounds for i in n1:n2
        total += x[i]
    end
    return total / (n2 - n1 + 1)
end

# Largest absolute deviation from `reference` between two times (Sound_localPeak).
function local_peak(x::Vector{Float64}, a::SampledAxis, t1::Float64, t2::Float64,
                    reference::Float64)
    peak = -1e308
    t1 ≤ t2 || return peak
    n1 = max(1, x_to_nearest_index(a, t1))
    n2 = min(x_to_nearest_index(a, t2), a.nx)
    @inbounds for i in n1:n2
        d = abs(x[i] - reference)
        d > peak && (peak = d)
    end
    return peak
end

# Pearson correlation of two stretches of `duration` s of the signal starting at `tx` and
# `ty` (Sound_correlateParts), both clipped to the signal by the same amount.
function correlate_parts(x::Vector{Float64}, a::SampledAxis, tx::Float64, ty::Float64,
                         duration::Float64)
    ty < tx && ((tx, ty) = (ty, tx))
    nbx = x_to_nearest_index(a, tx)
    nby = x_to_nearest_index(a, ty)
    ney = x_to_nearest_index(a, ty + duration)
    increment = nbx < 1 ? 1 - nbx : 0
    decrement = ney > a.nx ? ney - a.nx : 0
    ns = floor(Int, duration / a.dx) - increment - decrement
    ns < 1 && return 0.0
    ox = nbx + increment - 1
    oy = nby + increment - 1
    xmean = 0.0
    ymean = 0.0
    @inbounds for i in 1:ns
        xmean += x[ox+i]
        ymean += x[oy+i]
    end
    xmean /= ns
    ymean /= ns
    sxx = syy = sxy = 0.0
    @inbounds for i in 1:ns
        xt = x[ox+i] - xmean
        yt = x[oy+i] - ymean
        sxx += xt * xt
        syy += yt * yt
        sxy += xt * yt
    end
    denum = sxx * syy
    return denum > 0.0 ? sxy / sqrt(denum) : 0.0
end

# Peak enhancement of the amplitude spectrum: zero everything more than two bins away from
# a local maximum (spec_enhance_SHS). `posmax` is scratch space for the maxima.
function shs_enhance!(a::Vector{Float64}, posmax::Vector{Int})
    n = length(a)
    empty!(posmax)
    a[1] > a[2] && push!(posmax, 1)
    @inbounds for i in 2:n-1
        (a[i] > a[i-1] && a[i] ≥ a[i+1]) && push!(posmax, i)
    end
    a[n] > a[n-1] && push!(posmax, n)
    if length(posmax) == 1
        p = posmax[1]
        a[1:p-3] .= 0.0
        a[p+3:n] .= 0.0
    else
        for i in 2:length(posmax)
            a[posmax[i-1]+3:posmax[i]-3] .= 0.0
        end
    end
    return a
end

# In-place smoothing with the kernel (0.25, 0.5, 0.25) (spec_smoooth_SHS).
function shs_smooth!(a::Vector{Float64})
    n = length(a)
    prev = 0.0
    @inbounds for i in 1:n-1
        ai = a[i]
        a[i] = 0.25 * (prev + 2.0 * ai + a[i+1])
        prev = ai
    end
    a[n] = 0.25 * (prev + 2.0 * a[n])
    return a
end

# Scratch memory of one SHS analysis, shared by every frame.
# - `fftframe::Vector{Float64}`: Hamming-windowed frame zero-padded to `nfft`.
# - `spectrum::Vector{ComplexF64}`: its spectrum (`nfft2 = nfft ÷ 2 + 1` bins).
# - `amplitude::Vector{Float64}`: amplitude spectrum, enhanced and smoothed in place.
# - `fl2::Vector{Float64}`: log2 frequency of every bin (bin 1 extrapolated).
# - `y2`, `u::Vector{Float64}`: spline second derivatives and their scratch space.
# - `al2`, `sumspec::Vector{Float64}`: spectrum on the log2 axis and the subharmonic sum
#   (`nfreq` points).
# - `posmax::Vector{Int}`: local maxima of the amplitude spectrum.
struct ShsBuffer{P}
    fftframe::Vector{Float64}
    spectrum::Vector{ComplexF64}
    amplitude::Vector{Float64}
    fl2::Vector{Float64}
    y2::Vector{Float64}
    u::Vector{Float64}
    al2::Vector{Float64}
    sumspec::Vector{Float64}
    posmax::Vector{Int}
    plan::P
end

function ShsBuffer(nfft::Int, nfreq::Int, df::Float64)
    nfft2 = nfft ÷ 2 + 1
    fftframe = zeros(nfft)
    fl2 = Vector{Float64}(undef, nfft2)
    for i in 2:nfft2
        fl2[i] = praat_log2((i - 1) * df)
    end
    fl2[1] = 2.0 * fl2[2] - fl2[3]
    return ShsBuffer(fftframe, Vector{ComplexF64}(undef, nfft2),
                     Vector{Float64}(undef, nfft2),
                     fl2, Vector{Float64}(undef, nfft2), Vector{Float64}(undef, nfft2 - 1),
                     Vector{Float64}(undef, nfreq), Vector{Float64}(undef, nfreq), Int[],
                     plan_rfft(fftframe))
end

# shs_track(x, fs, setup) -> PitchTrack: Praat's `Sound_to_Pitch_shs`.
function shs_track(x::Vector{Float64}, fs::Float64, setup::PitchShsSetup)
    maxn = setup.max_candidates
    ppo = setup.points_per_octave
    pitch_floor = setup.pitch_floor
    time_step = setup.time_step
    original = sound_axis(length(x), fs)
    new_fs = 2.0 * setup.maximum_frequency_component
    window_duration = 2.0 / pitch_floor
    half_window = 0.5 * window_duration
    atans = ppo * praat_log2(65.0 / 50.0) - 1.0
    nsamp = round_tie_up(window_duration * new_fs)
    nfft = max(256, nextpow2(nsamp))
    nfft2 = nfft ÷ 2 + 1
    df = new_fs / nfft
    fminl2 = praat_log2(pitch_floor)
    fmaxl2 = praat_log2(setup.maximum_frequency_component)
    nfreq = shs_nfreq(pitch_floor, setup.maximum_frequency_component, ppo)
    dfl2 = (fmaxl2 - fminl2) / (nfreq - 1)

    s, a = sound_resample(x, original, new_fs, 50)
    nframes, t1 = short_term_analysis(a, window_duration, time_step)
    times = frame_times(Float64, nframes, time_step, t1)

    hamming = [0.54 - 0.46 * cos((i - 1) * 2π / (nsamp - 1)) for i in 1:nsamp]
    # auditory sensitivity of every point of the log2 axis
    arctg = [0.5 + atan(3.0 * (i - atans) / ppo) / π for i in 1:nfreq]
    buffer = ShsBuffer(nfft, nfreq, df)
    fftframe = buffer.fftframe
    amplitude = buffer.amplitude
    sumspec = buffer.sumspec
    al2 = buffer.al2

    global_mean = local_sample_mean(s, a, a.xmin, a.xmax)
    global_peak = local_peak(s, a, a.xmin, a.xmax, global_mean)

    candidates = Vector{Vector{PitchCandidate{Float64}}}(undef, nframes)
    intensity = Vector{Float64}(undef, nframes)
    correlation = zeros(nframes)
    for iframe in 1:nframes
        tmid = times[iframe]
        # the Hamming-windowed frame and its relative local peak
        index = x_to_nearest_index(a, tmid - half_window)
        @inbounds for i in 1:nsamp
            j = index - 1 + i
            fftframe[i] = (j < 1 || j > a.nx ? 0.0 : s[j]) * hamming[i]
        end
        local_mean = local_sample_mean(s, a, tmid - 3.0 * half_window,
                                       tmid + 3.0 * half_window)
        peak = local_peak(s, a, tmid - half_window, tmid + half_window, local_mean)
        intensity[iframe] = peak > global_peak ? 1.0 : peak / global_peak

        # amplitude spectrum (Praat's Sound_to_Spectrum scaling), enhanced and smoothed
        mul!(buffer.spectrum, buffer.plan, fftframe)
        @inbounds for j in 1:nfft2
            re = real(buffer.spectrum[j]) * a.dx
            im = (j == 1 || j == nfft2) ? 0.0 : imag(buffer.spectrum[j]) * a.dx
            amplitude[j] = hypot(re, im)
        end
        shs_enhance!(amplitude, buffer.posmax)
        shs_smooth!(amplitude)

        # on the log2 axis, weighted by the auditory sensitivity
        spline_second_derivatives!(buffer.y2, buffer.fl2, amplitude, buffer.u)
        @inbounds for j in 1:nfreq
            v = spline_interpolate(buffer.fl2, amplitude, buffer.y2,
                                   fminl2 + (j - 1) * dfl2)
            al2[j] = v > 0.0 ? v * arctg[j] : 0.0
        end

        # subharmonic summation: the spectrum shifted down by log2(m), weighted by
        # compression_factor^(m - 1)
        fill!(sumspec, 0.0)
        hm = 1.0
        for m in 1:setup.max_subharmonics+1
            kb = 1 + floor(Int, ppo * praat_log2(m))
            @inbounds for k in kb:nfreq
                sumspec[k-kb+1] += al2[k] * hm
            end
            hm *= setup.compression_factor
        end

        # parabolic maxima of the sum are the candidates; the list is the frame's output
        c = PitchCandidate{Float64}[]
        frame_add_pitch!(c, 0.0, 0.0, maxn)
        @inbounds for k in 2:nfreq-1
            y1 = sumspec[k-1]
            y2 = sumspec[k]
            y3 = sumspec[k+1]
            (y2 > y1 && y2 ≥ y3) || continue
            denum = y1 - 2.0 * y2 + y3
            tmp = y3 - 4.0 * y2
            xoff = dfl2 * (y1 - y3) / (2.0 * denum)
            f = 2.0^(fminl2 + (k - 1) * dfl2 + xoff)
            strength = (2.0 * y1 * (4.0 * y2 + y3) - y1 * y1 - tmp * tmp) / (8.0 * denum)
            frame_add_pitch!(c, f, strength, maxn)
        end
        # correlation of the two periods around the frame centre
        f0, _ = frame_get_pitch(c)
        if f0 > 0.0
            correlation[iframe] = correlate_parts(s, a, tmid - 1.0 / f0, tmid, 1.0 / f0)
        end
        candidates[iframe] = c
    end
    for i in 1:nframes
        frame_resize_strengths!(candidates[i], correlation[i], 0.52)
    end
    return track_from_candidates(original.xmin, original.xmax, time_step, t1,
                                 setup.pitch_ceiling, maxn, times, intensity, candidates)
end
