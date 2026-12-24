# ---------------------------------------------------------------------------------------- #
#                                   praat voice report                                     #
# ---------------------------------------------------------------------------------------- #
# The voicing and harmonicity values of Praat's voice report (`Voice report`,
# VoiceAnalysis.cpp), ported from JuliaPraat (voice.jl): the fraction of locally unvoiced
# frames and the mean pitch strength of the voiced frames as an autocorrelation, a
# noise-to-harmonics ratio and an HNR. The pitch, pulse, jitter, shimmer and voice-break
# values of the report are pitch statistics and jitter_praat, shimmer_praat, breaks_praat.

# Praat's Pitch_getMeanStrength units of a strength `r`, clipped near 0 and 1.
@inline _pr_strength_to_nhr(r::Float64) =
    r ≤ 1e-15 ? 1e15 : r > 1.0 - 1e-15 ? 1e-15 : (1.0 - r) / r

# frames of a track that its algorithm analysed: for PraatAc / PraatCc, those whose
# window fits inside the `n` samples (see src/pitch/algos/praat.jl); all for the others
function _pr_analysed_frames(p::Pitch, n::Int)
    s = p.setup
    s isa PraatSetup || return trues(length(p))
    framing = _praat_window(_praat_pitch_method(s.method, s.accurate), s.pitchrange[1],
        s.sr)[4]
    axis = _pr_sound_axis(n, s.sr)
    return BitVector([begin
        t = _pr_index_to_x(axis, 1 + (k - 1) * s.winstep)
        _pr_low_index(axis, t - 0.5 * framing) ≥ 1 &&
            _pr_high_index(axis, t + 0.5 * framing) ≤ n
    end for k in 1:length(p)])
end

"""
    voice_report_praat(data, pitch::Pitch; voicing_threshold)
        -> (fraction_unvoiced, mean_autocorrelation, mean_nhr, mean_hnr)

The voicing and harmonicity values of Praat's voice report from the pitch track `pitch`
of `data`:

* `fraction_unvoiced`: the fraction of locally unvoiced frames, those whose voicing
  strength is below `voicing_threshold` (silent frames have strength 0);
* `mean_autocorrelation`: the mean voicing strength of the voiced frames;
* `mean_nhr`: their mean noise-to-harmonics ratio `(1 - r) / r`;
* `mean_hnr`: their mean harmonics-to-noise ratio `10 log10(r / (1 - r))` dB.

The values are Praat's with a track of [`PraatAc`](@ref Pitch) (the voice report uses
`pitchrange = (40, 450)`) or `PraatCc`, whose voicing is Praat's pitch strength. Their
frames too close to the edges for the analysis window are left out of the fraction, as
Praat has none. `voicing_threshold` defaults to the track's `voicing_thresh` (Praat's
0.45). With another algorithm the values summarise that algorithm's own voicing score
(see [`Pitch`](@ref)) and `voicing_threshold` defaults to 0.45.

`NaN` for a value with no frame to average. `data` only gives the length of the sound.

On a `PraatAc`/`PraatCc` track the means are Praat's, and `fraction_unvoiced` can differ
slightly. Praat calls a frame locally voiced when it is loud enough and any of its
candidates reaches `voicing_threshold`, and the track keeps that strongest candidate
only for unvoiced frames: a voiced frame counts by the candidate the path finder chose.

# References
- P. Boersma and D. Weenink, *Praat: doing phonetics by computer*, `Voice report`.
"""
function voice_report_praat(data::AbstractVector{<:Real}, pitch::Pitch;
    voicing_threshold::Real=pitch.setup isa PraatSetup ? pitch.setup.voicing_thresh : 0.45)
    isfinite(voicing_threshold) || throw(ArgumentError("voicing_threshold must be " *
        "finite, got $voicing_threshold"))
    analysed = _pr_analysed_frames(pitch, length(data))
    nframes = count(analysed)
    nunvoiced = count(k -> analysed[k] && pitch.voicing[k] < voicing_threshold,
        eachindex(pitch.voicing))
    fraction_unvoiced = nframes > 0 ? nunvoiced / nframes : NaN
    r = Float64[pitch.voicing[k] for k in eachindex(pitch.voiced) if pitch.voiced[k]]
    nr = length(r)
    mean_autocorrelation = nr == 0 ? NaN : sum(r) / nr
    mean_nhr = nr == 0 ? NaN : sum(_pr_strength_to_nhr, r) / nr
    mean_hnr = nr == 0 ? NaN : sum(_pr_strength_to_hnr, r) / nr
    return (; fraction_unvoiced, mean_autocorrelation, mean_nhr, mean_hnr)
end

voice_report_praat(audio::AudioFile, pitch::Pitch; kwargs...) =
    voice_report_praat(get_data(audio), pitch; kwargs...)
