# ---------------------------------------------------------------------------------------- #
#                               rhythm: speech, syllables, rates                           #
# ---------------------------------------------------------------------------------------- #
# The functions work on the frame grid of a `Pitch`, using its frame amplitudes
# (`get_amp`) for the intensity contour and its voicing decisions; only `spectral_change`
# starts from a spectrogram.

# intensity contour in dB of the frames of `p`
_intensity_db(p::Pitch{T}) where T = T[20 * log10(a + eps(T)) for a in p.amp]

"""
    speech_mask(p::Pitch; silence_db=30) -> BitVector

The frames of `p` that are speech rather than pause: frames whose intensity
(from `get_amp(p)`) is within `silence_db` dB of the loudest frame. Unlike
`get_voiced(p)` it also includes unvoiced consonants. A silent signal has no
speech frames.
"""
function speech_mask(p::Pitch{T}; silence_db::Real=30) where T
    isempty(p.amp) && return falses(0)
    maximum(p.amp) > 0 || return falses(length(p))
    db = _intensity_db(p)
    return db .≥ maximum(db) - T(silence_db)
end

"""
    syllables(p::Pitch; silence_db=30, peak_dip_db=2) -> Vector{Int}

Frame indices of the syllable nuclei of `p` (de Jong & Wempe 2009, simplified):
peaks of the intensity contour smoothed over 5 frames that are voiced, at or above
the median smoothed intensity of the speech frames (see [`speech_mask`](@ref)),
and separated from the previous nucleus by a dip of at least `peak_dip_db` dB
below the lower of the two peaks; between two peaks without such a dip only the
higher one is kept.
"""
function syllables(p::Pitch{T}; silence_db::Real=30, peak_dip_db::Real=2) where T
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
    rhythm(p::Pitch; silence_db=30, peak_dip_db=2) -> NamedTuple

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
function rhythm(p::Pitch{T}; silence_db::Real=30, peak_dip_db::Real=2) where T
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

"""
    intensity_change(p::Pitch; silence_db=30, span=0.03) -> T

How fast the loudness of the speech of `p` moves, in dB per second: the mean absolute change of
the intensity over `span` seconds, between frames that are both speech
([`speech_mask`](@ref)). Syllables spoken faster, or with a harder attack, raise it. The level
of the recording does not matter; noise fills the dips between syllables and lowers it. A steady
voice is not exactly 0: the short frames of the pitch trackers hold a fraction of a period more or
less, a ripple of up to 10 dB per second, against more than 100 of speech. 0 when there is nothing
to compare.
"""
function intensity_change(p::Pitch{T}; silence_db::Real=30, span::Real=0.03) where T
    span > 0 || throw(ArgumentError("span must be positive, got $span"))
    sr, step = p.setup.sr, p.setup.winstep
    h = max(1, round(Int, span * sr / step))
    speech, db = speech_mask(p; silence_db), _intensity_db(p)
    total, n = zero(T), 0
    for t in 1:length(p)-h
        speech[t] && speech[t+h] || continue
        total += abs(db[t+h] - db[t])
        n += 1
    end
    return n == 0 ? zero(T) : T(total / n * sr / (h * step))
end

"""
    spectral_change(s::Stft; nbands=20, freqrange=(100, 7000), span=0.04, silence_db=30,
                    dynamic_range=50) -> T

How fast the sounds of speech follow each other, in dB per second: a measure of the speaking
rate that needs neither syllables nor pitch. The log energies of `nbands` mel bands, without
their mean (the loudness of the frame), are compared `span` seconds apart: the root mean square
of the differences over the bands is averaged over the speech frames, those within `silence_db`
dB of the loudest. Bands more than `dynamic_range` dB below the loudest are taken as silent.

On windows of 2 s it follows a change of rate better than counting syllables
([`rhythm`](@ref)), where one syllable more or less is already 10%. It is not a count, though:
clear articulation raises it too, and background noise lowers it. So it is meant to be compared
with the usual value of the same speaker.

`s` needs a hop of at most half of `span` (10 ms is usual, with windows of about 25 ms). The
frames whose neighbours fall outside the signal are left out; 0 without speech.
"""
function spectral_change(
    s::Stft{T};
    nbands::Int=20,
    freqrange::Tuple{Int,Int}=(100, min(7000, get_sr(s) ÷ 2)),
    span::Real=0.04,
    silence_db::Real=30,
    dynamic_range::Real=50
) where T
    sr, step = get_sr(s), get_winstep(s)
    0 < 2step ≤ span * sr || throw(ArgumentError("spectral_change compares frames $span s " *
        "apart: the hop must be at most half of it, got $(step / sr) s"))
    bands = get_data(MelSpec(s; nbands, freqrange))
    nframes = size(bands, 1)
    loudest = isempty(bands) ? zero(T) : maximum(bands)
    loudest > 0 || return zero(T)

    db = 10 .* log10.(max.(bands, loudest * T(10.0^(-dynamic_range / 10))))
    db .-= mean(db; dims=2)
    power = vec(sum(bands; dims=2))
    floor_ = maximum(power) * T(10.0^(-silence_db / 10))

    h = max(1, round(Int, span * sr / 2step))
    total, n = zero(T), 0
    for t in 1+h:nframes-h
        power[t] ≥ floor_ || continue
        d = zero(T)
        @inbounds for b in 1:nbands
            d += abs2(db[t+h, b] - db[t-h, b])
        end
        total += sqrt(d / nbands)
        n += 1
    end
    return n == 0 ? zero(T) : T(total / n * sr / (2h * step))
end
