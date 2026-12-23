# ---------------------------------------------------------------------------------------- #
#                                       pitch frames                                       #
# ---------------------------------------------------------------------------------------- #
# pitch_frame(data, buffer, t, fp, y, imax) -> (candidates, intensity): Praat's
# `Sound_into_PitchFrame`, the candidates of the frame centred at `t` (the unvoiced one
# first) and its relative local peak.
function pitch_frame(
    setup::PitchSetup{T,M},
    data::Vector{T},
    buffer::PitchBuffer{T,M,S},
    iframe::Int
) where {T,M<:AbstractPitchMethod,S}
    sr = setup.sr
    max_candidates = setup.max_candidates

    n = buffer.n
    halfnsamp_window = buffer.nsamp_window ÷ 2
    halfnsamp_period = buffer.nsamp_period ÷ 2 + 1
    t = buffer.times[iframe]
    y = buffer.y
    imax = buffer.imax
    brent_ixmax = buffer.brent_ixmax
    nsamp_window = buffer.nsamp_window

    left_sample = x_to_low_index(buffer, t)
    right_sample = left_sample + 1

    # local mean, over one longest period to both sides
    local_mean = zero(T)
    s0 = max(1, right_sample - buffer.nsamp_period)
    s1 = min(n, left_sample + buffer.nsamp_period)
    @inbounds for i in s0:s1
        local_mean += data[i]
    end
    local_mean /= 2 * buffer.nsamp_period

    # the frame, mean-subtracted (and windowed for the ac methods)
    frame = fill_frame!(
        buffer, data, right_sample - halfnsamp_window, local_mean, nsamp_window
    )

    # local peak, over half a longest period to both sides
    local_peak = zero(T)
    j0 = max(1, halfnsamp_window + 1 - halfnsamp_period)
    j1 = min(nsamp_window, halfnsamp_window + halfnsamp_period)
    @inbounds for j in j0:j1
        local_peak = max(local_peak, abs(frame[j]))
    end
    intensity = local_peak > buffer.global_peak ? one(T) : local_peak / buffer.global_peak

    # the unvoiced candidate; the list is the frame's output, so it is allocated per frame
    local_peak == 0.0 && return [PitchCandidate{T}(0, 0)], intensity

    correlate!(setup, data, buffer, local_mean, iframe)

    # # this frame's candidates, the unvoiced one first; part of the output, so one per frame
    # candidates = sizehint!([PitchCandidate{T}(0, 0)], setup.max_candidates)

    # # the strongest maxima of the correlation become candidates
    # imax[1] = 0
    # @inbounds for i in 2:min(buffer.maximum_lag, brent_ixmax)-1
    #     ri = y[brent_ixmax+1+i]
    #     rm = y[brent_ixmax+i]
    #     rp = y[brent_ixmax+2+i]

    #     (ri > 0.5 * setup.voicing_threshold && ri > rm && ri ≥ rp) || continue

    #     # parabolic estimate of the peak, its strength from the sinc interpolation
    #     dr = 0.5 * (rp - rm)
    #     d2r = 2.0 * ri - rm - rp
    #     freq_max = T(sr / (i + dr / d2r))
    #     strength_max = interpolate_sinc(y, sr / freq_max + brent_ixmax + 1, 30)
    #     strength_max > 1.0 && (strength_max = one(T) / strength_max)
    #     # a free place, or the place of the weakest candidate if it is weaker
    #     place = 0

    #     if length(candidates) < max_candidates
    #         push!(candidates, PitchCandidate{T}(0.0, 0.0))
    #         place = length(candidates)
    #     else
    #         weakest = 2.0
    #         for iweak in 2:max_candidates
    #             c = candidates[iweak]
    #             local_strength =
    #                 c.strength - setup.octave_cost *
    #                     log2(get_low(setup.pitchrange) / c.frequency)
    #             if local_strength < weakest
    #                 weakest = local_strength
    #                 place = iweak
    #             end
    #         end
    #         if strength_max - setup.octave_cost * 
    #             log2(get_low(setup.pitchrange) / freq_max) ≤ weakest
    #             place = 0
    #         end
    #     end
    #     if place != 0
    #         candidates[place] = PitchCandidate{T}(freq_max, strength_max)
    #         imax[place] = i
    #     end
    # end

    # # second pass: refine every candidate by maximizing the sinc interpolation
    # @inbounds for i in 2:length(candidates)
    #     refine_candidate(get_method(setup), candidates[i].frequency) || continue
    #     ymid, xmid = candidates[i].frequency > 0.3 * sr ?
    #         improve_extremum(y, imax[i] + brent_ixmax + 1, SincPeak{700}(), true) :
    #         improve_extremum(y, imax[i] + brent_ixmax + 1, brent_peak(get_method(setup)), true)
    #     xmid -= brent_ixmax + 1
    #     ymid > 1.0 && (ymid = 1.0 / ymid)
    #     candidates[i] = PitchCandidate{T}(sr / xmid, ymid)
    # end
    # return candidates, intensity
end

# ---------------------------------------------------------------------------------------- #
#                                       fill buffer                                        #
# ---------------------------------------------------------------------------------------- #
# Copy the frame centred at `right_sample` into the buffer, minus the local mean; the
# autocorrelation methods also apply the window and zero-pad to the FFT length.
function fill_frame!(
    buffer::PitchBuffer{T,M},
    data::Vector{T},
    start_sample::Int,
    local_mean::T,
    nsamp_window::Int
) where {T<:AbstractFloat,M<:Union{AcHanning,AcGaussian}}
    n = buffer.n
    frame = buffer.frame

    @inbounds for j in 1:nsamp_window
        i = start_sample + j - 1
        frame[j] = (1 ≤ i ≤ n ? data[i] - local_mean : zero(T)) * buffer.window[j]
    end
    @inbounds for j in nsamp_window+1:length(frame)
        frame[j] = zero(T)
    end

    return frame
end

function fill_frame!(
    buffer::PitchBuffer{T,M},
    data::Vector{T},
    start_sample::Int,
    local_mean::T,
    nsamp_window::Int
) where {T<:AbstractFloat,M<:Union{CcNormal,CcAccurate}}
    n = buffer.n
    frame = buffer.frame

    @inbounds for j in 1:nsamp_window
        i = start_sample + j - 1
        frame[j] = 1 ≤ i ≤ n ? data[i] - local_mean : 0.0
    end

    return frame
end

# ---------------------------------------------------------------------------------------- #
#                                        correlate                                        #
# ---------------------------------------------------------------------------------------- #
# Normalized autocorrelation of the windowed frame into `y` (`r[lag] == y[lag + brent_ixmax + 1]`
# for `|lag| ≤ brent_ixmax`), divided by the window's own autocorrelation.
function correlate!(
    ::PitchSetup{T,M},
    ::Vector{T},
    buffer::PitchBuffer{T,M},
    ::T,
    ::Int
) where {T,M<:Union{AcHanning,AcGaussian}}
    y = buffer.y
    ac = buffer.ac
    brent_ixmax = buffer.brent_ixmax

    mul!(buffer.spectrum, buffer.forward, buffer.frame)

    @inbounds for k in eachindex(buffer.spectrum)
        buffer.spectrum[k] = abs2(buffer.spectrum[k])
    end

    mul!(buffer.ac, buffer.backward, buffer.spectrum)

    y[brent_ixmax+1] = one(T)

    # @inbounds for i in 1:brent_ixmax
    #     r = ac[i+1] / (ac[1] * buffer.window_r[i+1])
    #     y[brent_ixmax+1+i] = r
    #     y[brent_ixmax+1-i] = r
    # end

    # return nothing
end

# Forward cross-correlation of the window with the stretch `lag` samples later,
# normalized by both energies (running sum for the lagged one), into `y` as above.
# The span is mean-subtracted once into `ac`, so each lag is one BLAS `dot` of views.
function correlate!(
    setup::PitchSetup{T,M},
    data::Vector{T},
    buffer::PitchBuffer{T,M},
    local_mean::T,
    iframe::Int
) where {T,M<:Union{CcNormal,CcAccurate}}
    y = buffer.y
    span = buffer.ac
    t = buffer.times[iframe]
    nsamp_window = buffer.nsamp_window
    brent_ixmax = buffer.brent_ixmax

    start_time = t - 0.5 * (one(T) / setup.pitchrange[1] + buffer.dt_window)
    first_sample = max(1, x_to_low_index(buffer, start_time))
    local_span = min(buffer.maximum_lag + nsamp_window, buffer.n + 1 - first_sample)
    local_maximum_lag = local_span - nsamp_window
    offset = first_sample - 1

    @inbounds for i in 1:local_span
        span[i] = data[offset+i] - local_mean
    end

    x = view(span, 1:nsamp_window)
    sumx2 = dot(x, x)
    sumy2 = sumx2
    y[brent_ixmax+1] = one(T)

    @inbounds for i in 1:local_maximum_lag
        y0 = span[i]
        yz = span[i+nsamp_window]
        sumy2 += yz * yz - y0 * y0
        product = dot(x, view(span, i+1:i+nsamp_window))
        # the running sum `sumy2` can drift just below zero by cancellation over
        # (near-)silent stretches; C's sqrt would give NaN there, Julia's throws
        denom = sumx2 * sumy2
        r = denom > 0.0 ? product / sqrt(denom) : 0.0
        y[brent_ixmax+1+i] = r
        y[brent_ixmax+1-i] = r
    end

    return nothing
end