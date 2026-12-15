# ---------------------------------------------------------------------------------------- #
#                               rhythm: speech, syllables, rates                           #
# ---------------------------------------------------------------------------------------- #
# All functions work on the frame grid of a `PitchTrack`, using its frame amplitudes
# (`get_amp`) for the intensity contour and its voicing decisions.

# intensity contour in dB of the frames of `p`
_intensity_db(p::PitchTrack{T}) where T = T[20 * log10(a + eps(T)) for a in p.amp]

"""
    speech_mask(p::PitchTrack; silence_db=30) -> BitVector

The frames of `p` that are speech rather than pause: frames whose intensity
(from `get_amp(p)`) is within `silence_db` dB of the loudest frame. Unlike
`get_voiced(p)` it also includes unvoiced consonants. A silent signal has no
speech frames.
"""
function speech_mask(p::PitchTrack{T}; silence_db::Real=30) where T
    isempty(p.amp) && return falses(0)
    maximum(p.amp) > 0 || return falses(length(p))
    db = _intensity_db(p)
    return db .≥ maximum(db) - T(silence_db)
end

"""
    syllables(p::PitchTrack; silence_db=30, peak_dip_db=2) -> Vector{Int}

Frame indices of the syllable nuclei of `p` (de Jong & Wempe 2009, simplified):
peaks of the intensity contour smoothed over 5 frames that are voiced, at or above
the median smoothed intensity of the speech frames (see [`speech_mask`](@ref)),
and separated from the previous nucleus by a dip of at least `peak_dip_db` dB
below the lower of the two peaks; between two peaks without such a dip only the
higher one is kept.
"""
function syllables(p::PitchTrack{T}; silence_db::Real=30, peak_dip_db::Real=2) where T
    speech = speech_mask(p; silence_db)
    any(speech) || return Int[]
    db = _intensity_db(p)
    n = length(db)
    sm = T[mean(view(db, max(1, t - 2):min(n, t + 2))) for t in 1:n]
    thr = median(sm[speech])
    dip_db = T(peak_dip_db)

    peaks = Int[]
    for t in 2:n-1
        (p.voiced[t] && sm[t] > sm[t-1] && sm[t] ≥ sm[t+1] && sm[t] ≥ thr) || continue
        if isempty(peaks)
            push!(peaks, t)
            continue
        end
        last = peaks[end]
        if minimum(view(sm, last:t)) ≤ min(sm[last], sm[t]) - dip_db
            push!(peaks, t)
        elseif sm[t] > sm[last]
            peaks[end] = t # same syllable, higher peak
        end
    end
    return peaks
end

"""
    rhythm(p::PitchTrack; silence_db=30, peak_dip_db=2) -> NamedTuple

Rhythm and rate measures of `p`, from its speech frames ([`speech_mask`](@ref)),
voiced frames and syllable nuclei ([`syllables`](@ref)):

* `intensity_std`: standard deviation in dB of the intensity of the speech frames;
* `pause_ratio`: fraction of the frames that are pauses;
* `voicing_ratio`: fraction of the speech frames that are voiced (voiced frames
  quieter than the speech threshold are not counted, so it stays in `[0, 1]`);
* `speech_rate`: syllables per second of signal;
* `articulation_rate`: syllables per second of speech (pauses excluded).

The signal duration is taken as `nframes * winstep / sr` (exact to within one
hop). Measures that are undefined (no speech, fewer than two speech frames) are 0.
"""
function rhythm(p::PitchTrack{T}; silence_db::Real=30, peak_dip_db::Real=2) where T
    sr, step = p.setup.sr, p.setup.winstep
    nframes = length(p)
    speech = speech_mask(p; silence_db)
    nspeech = count(speech)
    nsyll = length(syllables(p; silence_db, peak_dip_db))
    duration = nframes * step / sr
    speech_time = nspeech * step / sr

    return (
        intensity_std = nspeech ≥ 2 ? T(std(_intensity_db(p)[speech])) : zero(T),
        pause_ratio = nframes > 0 ? T(1 - nspeech / nframes) : zero(T),
        voicing_ratio = nspeech > 0 ? T(count(p.voiced .& speech) / nspeech) : zero(T),
        speech_rate = duration > 0 ? T(nsyll / duration) : zero(T),
        articulation_rate = speech_time > 0 ? T(nsyll / speech_time) : zero(T),
    )
end
