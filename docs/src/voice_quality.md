```@meta
CurrentModule = AudioTools
```

# Voice quality

Interpretable measures of how regular and how clean a voice is: jitter and shimmer
(cycle-to-cycle perturbation of the glottal period and amplitude), the harmonics-to-noise
ratio ([`hnr`](@ref)) and the cepstral peak prominence ([`cpp`](@ref)). Jitter and
shimmer follow the definitions of Praat; CPP follows Hillenbrand et al. (1994), with the
smoothed variant CPPS of Hillenbrand and Houde (1996).

All of them start from a [`PitchTrack`](@ref) of the signal, which says where the voice
is and roughly how long its periods are.

```julia
using AudioTools

audio = AudioFile("voice.wav")
x, sr = get_data(audio), get_sr(audio)
pitch = PitchTrack(x, sr, Rapt; pitchrange=(60, 400))

jitter(x, pitch)                     # local jitter of every voiced stretch
jitter(x, pitch; kind=:ppq5)         # five-point period perturbation quotient
shimmer(x, pitch; kind=:db)          # local shimmer in dB
cpp(x, pitch)                        # CPP of every voiced frame, NaN elsewhere
voice_quality(x, pitch)              # median and IQR of all four, see VOICE_QUALITY_NAMES
```

## Period marks

[`period_marks`](@ref) finds cycle-level glottal marks in every voiced stretch of the
track by waveform matching, in the manner of Praat's `To PointProcess (periodic, cc)`:
from the largest peak of the stretch, each next mark is the lag (between `lag_range`
local periods, `(0.8, 1.2)` by default) at which one period of waveform best matches the
current one, refined by parabolic interpolation. The chain stops where the best
correlation falls below `min_correlation` (`0.45`). Each stretch gives a
[`PeriodMarks`](@ref): sub-sample mark positions, the peak amplitude at every mark and
the sample rate; [`get_periods`](@ref) returns the period lengths in seconds.

Computing the marks once and passing them to [`jitter`](@ref) and [`shimmer`](@ref)
avoids repeating the search when several measures are needed.

## Jitter

[`jitter`](@ref) measures the variation of consecutive period lengths `T[i]`
(`kind`, see [`JITTER_KINDS`](@ref)):

| `kind`      | Praat name           | definition                                    | unit     |
|:------------|:---------------------|:----------------------------------------------|:---------|
| `:local`    | Jitter (local)       | `⟨abs(T[i+1] - T[i])⟩ / ⟨T⟩`                 | fraction |
| `:absolute` | Jitter (local, abs.) | `⟨abs(T[i+1] - T[i])⟩`                       | seconds  |
| `:rap`      | Jitter (rap)         | `⟨abs(T[i] - mean(T[i-1:i+1]))⟩ / ⟨T⟩`       | fraction |
| `:ppq5`     | Jitter (ppq5)        | `⟨abs(T[i] - mean(T[i-2:i+2]))⟩ / ⟨T⟩`       | fraction |
| `:ddp`      | Jitter (ddp)         | `⟨abs(T[i+1] - 2T[i] + T[i-1])⟩ / ⟨T⟩`       | fraction |

## Shimmer

[`shimmer`](@ref) measures the variation of the peak amplitudes `A[i]` of consecutive
periods (`kind`, see [`SHIMMER_KINDS`](@ref)):

| `kind`   | Praat name          | definition                                    | unit     |
|:---------|:--------------------|:----------------------------------------------|:---------|
| `:local` | Shimmer (local)     | `⟨abs(A[i+1] - A[i])⟩ / ⟨A⟩`                 | fraction |
| `:db`    | Shimmer (local, dB) | `⟨abs(20 log10(A[i+1] / A[i]))⟩`              | dB       |
| `:apq3`  | Shimmer (apq3)      | `⟨abs(A[i] - mean(A[i-1:i+1]))⟩ / ⟨A⟩`       | fraction |
| `:apq5`  | Shimmer (apq5)      | `⟨abs(A[i] - mean(A[i-2:i+2]))⟩ / ⟨A⟩`       | fraction |
| `:apq11` | Shimmer (apq11)     | `⟨abs(A[i] - mean(A[i-5:i+5]))⟩ / ⟨A⟩`       | fraction |
| `:dda`   | Shimmer (dda)       | `⟨abs(A[i+1] - 2A[i] + A[i-1])⟩ / ⟨A⟩`       | fraction |

## Which periods are used

As in Praat, a window of consecutive periods enters a jitter or shimmer average only
when it is plausible voicing, not a tracking error:

| parameter              | default                        | meaning                                                         |
|:-----------------------|:-------------------------------|:----------------------------------------------------------------|
| `period_range`         | `(1/fmax, 1/fmin)` of the track | shortest and longest usable period, seconds (Praat: `(0.0001, 0.02)`, the default of the `PeriodMarks` methods) |
| `max_period_factor`    | `1.3`                          | largest ratio of two consecutive periods                        |
| `max_amplitude_factor` | `1.6`                          | largest ratio of two consecutive amplitudes (shimmer)           |
| `min_pairs`            | `3`                            | fewest usable windows for a stretch to give a value             |
| `pooled`               | `false`                        | `true`: one value from all stretches together, as Praat measures a selection |

The mean in the denominator (`⟨T⟩`, `⟨A⟩`) is over the periods that take part in at
least one usable window. By default every voiced stretch gives its own value, so the
spread of the measure over a recording is available; stretches with fewer than
`min_pairs` usable windows are left out and the result can be empty.

## Cepstral peak prominence

[`cpp`](@ref) computes, for every frame, the power cepstrum of the log power spectrum,
fits a least-squares line to it over `regression_range` (seconds, default
`(0.001, Inf)`, i.e. from 1 ms to the highest quefrency), and returns how far the
largest cepstral value in the quefrency range of `pitchrange` stands above that line, in
dB. It works on a power spectrogram (`frames × bins`), an [`Stft`](@ref), a signal (`data,
sr` or an [`AudioFile`](@ref)), or the frames of a pitch track (one value per frame,
`NaN` on unvoiced frames).

| parameter             | default     | meaning                                                          |
|:----------------------|:------------|:-----------------------------------------------------------------|
| `pitchrange`          | `(60, 330)` (from the track for `cpp(data, pitch)`) | f0 range in Hz whose periods are searched for the peak |
| `regression_range`    | `(0.001, Inf)` | quefrencies (seconds) of the trend line                        |
| `time_smoothing`      | `1`         | frames of the centred moving average over time (odd)             |
| `quefrency_smoothing` | `1`         | quefrency samples of the centred moving average (odd)            |
| `dynamic_range`       | `100`       | floor of the log spectrum, dB below the frame maximum            |

With `time_smoothing` and `quefrency_smoothing` above 1 the measure is the smoothed CPP
(CPPS). Praat's `PowerCepstrogram: Get CPPS` averages over 0.02 s and 0.0005 s: with a
10 ms hop at 16 kHz that is `time_smoothing=3` and `quefrency_smoothing=9`.

## Segment summary

[`voice_quality`](@ref) summarizes a segment as the median and the interquartile range
of per-stretch jitter and shimmer (any number of kinds), per-voiced-frame HNR and
per-frame CPP, in the order given by [`voice_quality_names`](@ref)
([`VOICE_QUALITY_NAMES`](@ref) for the defaults). A measure that cannot be taken gets a
fixed value instead of `NaN`: `-1` for jitter, shimmer and every IQR, `-50` dB for the
median HNR and `0` dB for the median CPP. All of these can be changed with keywords.

## References

- P. Boersma and D. Weenink, *Praat: doing phonetics by computer*, manual pages
  "Voice 2. Jitter", "Voice 3. Shimmer", `Sound: To PointProcess (periodic, cc)` and
  `PowerCepstrogram: Get CPPS...`.
- P. Boersma (1993), "Accurate short-term analysis of the fundamental frequency and the
  harmonics-to-noise ratio of a sampled sound", *Proc. Institute of Phonetic Sciences*
  17, 97-110.
- J. Hillenbrand, R. A. Cleveland and R. L. Erickson (1994), "Acoustic correlates of
  breathy vocal quality", *J. Speech Hear. Res.* 37, 769-778.
- J. Hillenbrand and R. A. Houde (1996), "Acoustic correlates of breathy vocal quality:
  dysphonic voices and continuous speech", *J. Speech Hear. Res.* 39, 311-321.
- Y. Koike (1973), "Application of some acoustic measures for the evaluation of
  laryngeal dysfunction", *Studia Phonologica* 7, 17-23.
