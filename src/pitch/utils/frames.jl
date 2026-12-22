# ---------------------------------------------------------------------------------------- #
#                                       pitch frames                                       #
# ---------------------------------------------------------------------------------------- #
# pitch_frame(x, buffer, t, fp, y, imax) -> (candidates, intensity): Praat's
# `Sound_into_PitchFrame`, the candidates of the frame centred at `t` (the unvoiced one
# first) and its relative local peak.
function pitch_frame(
    setup::PitchSetup{T,M},
    x::Vector{T},
    buffer::PitchBuffer{T,M,S},
    iframe::Int
) where {T,M<:AbstractPitchMethod,S}
    sr = setup.sr
    nx = buffer.nx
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
    s0 = max(1, right_sample - buffer.nsamp_period)
    s1 = min(nx, left_sample + buffer.nsamp_period)
    local_mean = 0.0
    @inbounds for i in s0:s1
        local_mean += x[i]
    end
    local_mean /= 2 * buffer.nsamp_period

    # the frame, mean-subtracted (and windowed for the ac methods)
    frame = fill_frame!(buffer, x, right_sample - halfnsamp_window, local_mean,
                        nsamp_window)

    # local peak, over half a longest period to both sides
    local_peak = 0.0
    
    j0 = max(1, halfnsamp_window + 1 - halfnsamp_period)
    j1 = min(nsamp_window, halfnsamp_window + halfnsamp_period)
    @inbounds for j in j0:j1
        local_peak = max(local_peak, abs(frame[j]))
    end
    intensity = local_peak > buffer.global_peak ? 1.0 : local_peak / buffer.global_peak

    # the unvoiced candidate; the list is the frame's output, so it is allocated per frame
    candidates = [PitchCandidate(0.0, 0.0)]
    local_peak == 0.0 && return candidates, intensity

    correlate!(setup, y, x, buffer, t, local_mean)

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