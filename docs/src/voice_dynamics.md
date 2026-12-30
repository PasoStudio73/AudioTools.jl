# Voice dynamics

How a voice moves in time, on a few seconds of speech: the pitch that jumps, the speech that
speeds up. The measures are meant for a service that listens in realtime and repeats them a few
times per second on the last 2 s or so, and compares them with the usual values of the speaker.

```julia
using AudioTools

d = voice_dynamics(x, 16000)     # x: the last 2 s; one named tuple, see VOICE_DYNAMICS
d.pitch_jumps, d.speech_change

p = Pitch(x, 16000, Rapt; pitchrange=(60, 450), winstep=160)
semitones(p)                     # the pitch in semitones, octave errors folded, NaN unvoiced
pitch_jumps(p)                   # frame => signed size, for each sudden change
pitch_dynamics(p)                # range, speed, jump_rate, jump_size
intensity_change(p)
spectral_change(Stft(x, 16000; winsize=400, winstep=160, nfft=512))
```

| measure            | unit        | from                                      | says                                    |
|:-------------------|:------------|:------------------------------------------|:----------------------------------------|
| `pitch_jumps`      | per second  | [`pitch_jumps`](@ref)                     | sudden changes of pitch, 3 semitones or more |
| `pitch_speed`      | semitones/s | [`pitch_dynamics`](@ref)                  | how fast the pitch moves                |
| `pitch_range`      | semitones   | [`pitch_dynamics`](@ref)                  | how far it goes                         |
| `speech_change`    | dB/s        | [`spectral_change`](@ref)                 | how fast the sounds follow each other: the speaking rate |
| `intensity_change` | dB/s        | [`intensity_change`](@ref)                | how fast the loudness moves             |
| `cpp`              | dB          | [`cpp`](@ref)                             | low for a hoarse or breathy voice, or in noise |

## What can go wrong

**Octave errors and gaps.** A tracker that takes the double or the half of f0 for a few frames
makes the largest jump there is. [`semitones`](@ref) folds these errors, comparing each frame
with the voiced ones before it, and [`pitch_jumps`](@ref) counts only changes within one
continuous voiced stretch: a pitch that is different after a consonant or a pause is not a jump.
A real jump of nearly one octave is folded with the errors. A tracker without a voicing
decision (`Ncf` with its default threshold) is not suited.

**Silences that are removed.** Behind a voice activity detector that drops the pauses, the
`speech_rate` and the `pause_ratio` of [`rhythm`](@ref) lose their meaning, because the pauses are
not there. The measures above, and `articulation_rate`, look at the speech only.

**Noise.** It fills the changes between the sounds, so `speech_change` and `intensity_change`
become lower, as if the voice were slower, and `cpp` too, as if it were hoarse, until the usual
values are learned again.
