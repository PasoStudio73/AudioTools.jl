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
    frame_buffer::FrameBuffer,
    iframe::Int
) where {T,M<:AbstractPitchMethod,S}
    sr = setup.sr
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

    correlate!(setup, y, data, buffer, t, local_mean)

    # this frame's candidates, the unvoiced one first; part of the output, so one per frame
    candidates = sizehint!([PitchCandidate{T}(0, 0)], setup.max_candidates)

    # the strongest maxima of the correlation become candidates
    imax[1] = 0
    max_candidates = setup.max_candidates
    @inbounds for i in 2:min(buffer.maximum_lag, brent_ixmax)-1
        ri = y[brent_ixmax+1+i]
        rm = y[brent_ixmax+i]
        rp = y[brent_ixmax+2+i]
        (ri > 0.5 * setup.voicing_threshold && ri > rm && ri ≥ rp) || continue
        # parabolic estimate of the peak, its strength from the sinc interpolation
        dr = 0.5 * (rp - rm)
        d2r = 2.0 * ri - rm - rp
        freq_max = sr / (i + dr / d2r)
        strength_max = interpolate_sinc(y, sr / freq_max + brent_ixmax + 1, 30)
        strength_max > 1.0 && (strength_max = 1.0 / strength_max)
        # a free place, or the place of the weakest candidate if it is weaker
        place = 0
        if length(candidates) < max_candidates
            push!(candidates, PitchCandidate(0.0, 0.0))
            place = length(candidates)
        else
            weakest = 2.0
            for iweak in 2:max_candidates
                c = candidates[iweak]
                local_strength = c.strength -
                                 setup.octave_cost * log2(get_low(setup.pitchrange) / c.frequency)
                if local_strength < weakest
                    weakest = local_strength
                    place = iweak
                end
            end
            if strength_max - setup.octave_cost * log2(get_low(setup.pitchrange) / freq_max) ≤ weakest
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
        refine_candidate(get_method(setup), candidates[i].frequency) || continue
        ymid, xmid = candidates[i].frequency > 0.3 * sr ?
            improve_extremum(y, imax[i] + brent_ixmax + 1, SincPeak{700}(), true) :
            improve_extremum(y, imax[i] + brent_ixmax + 1, brent_peak(get_method(setup)), true)
        xmid -= brent_ixmax + 1
        ymid > 1.0 && (ymid = 1.0 / ymid)
        candidates[i] = PitchCandidate(sr / xmid, ymid)
    end
    return candidates, intensity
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
    frame = buffer.frame
    n = buffer.n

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
    frame = buffer.frame
    n = buffer.n

    @inbounds for j in 1:nsamp_window
        i = start_sample + j - 1
        frame[j] = 1 ≤ i ≤ n ? data[i] - local_mean : 0.0
    end

    return frame
end