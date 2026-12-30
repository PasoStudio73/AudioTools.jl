# ---------------------------------------------------------------------------------------- #
#                 voice dynamics: the measures of one window, for realtime use             #
# ---------------------------------------------------------------------------------------- #

"""
    VOICE_DYNAMICS

The names of the measures of [`voice_dynamics`](@ref), in order.
"""
const VOICE_DYNAMICS =
    (:pitch_jumps, :pitch_speed, :pitch_range, :speech_change, :intensity_change, :cpp)

"""
    voice_dynamics(data::Vector{T}, sr::Int; pitchrange=(60, 450)) -> NamedTuple
    voice_dynamics(audio::AudioFile; kwargs...) -> NamedTuple

How the voice moves in `data`, a window of about 2 s of speech, and how clean it is. Meant to be
repeated a few times per second (some 5 ms each), beside the measures of the spectral balance,
which cannot tell an angry voice from a hoarse one:

* `pitch_jumps`: sudden changes of the pitch, of 3 semitones or more, per second
  ([`pitch_jumps`](@ref));
* `pitch_speed`: how fast the pitch moves, in semitones per second, and
* `pitch_range`: how far, in semitones ([`pitch_dynamics`](@ref));
* `speech_change`: how fast the sounds follow each other, in dB per second, which grows with
  the speaking rate ([`spectral_change`](@ref));
* `intensity_change`: how fast the loudness moves, in dB per second
  ([`intensity_change`](@ref));
* `cpp`: cepstral peak prominence in dB ([`cpp`](@ref)), the third quartile over the frames, so
  that of the voiced ones: low when the voice is hoarse or breathy, or buried in noise.

None depends on the level of the recording. The pitch comes from [`Rapt`](@ref) with a hop of
10 ms. A window that is silent, or shorter than 0.1 s, has every measure 0.
"""
function voice_dynamics(data::Vector{T}, sr::Int;
    pitchrange::Tuple{Int,Int}=(60, 450)) where {T<:AbstractFloat}
    (length(data) < sr ÷ 10 || all(iszero, data)) &&
        return NamedTuple{VOICE_DYNAMICS}(ntuple(_ -> zero(T), length(VOICE_DYNAMICS)))

    hop = round(Int, 0.01 * sr)
    pitch = Pitch(data, sr, Rapt; pitchrange, winstep=hop)
    moves = pitch_dynamics(pitch)

    winsize = round(Int, 0.025 * sr)
    fine = Stft(data, sr; winsize, winstep=hop, nfft=nextpow(2, winsize))
    # frames of 64 ms: at least 3 periods of a voice of 50 Hz
    long = nextpow(2, round(Int, 0.05 * sr))
    coarse = Stft(data, sr; winsize=long, winstep=long ÷ 2, nfft=long)

    return NamedTuple{VOICE_DYNAMICS}((
        moves.jump_rate,
        moves.speed,
        moves.range,
        spectral_change(fine),
        intensity_change(pitch),
        T(quantile(cpp(coarse; pitchrange), 0.75)),
    ))
end

voice_dynamics(audio::AudioFile; kwargs...) =
    voice_dynamics(get_data(audio), get_sr(audio); kwargs...)
