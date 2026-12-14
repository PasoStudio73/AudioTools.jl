# Synthetic voices for the voice-quality tests: a glottal pulse train with controlled
# period and amplitude perturbation, through one formant resonance.
using AudioTools, Random

# Pulses at f0 Hz for `dur` seconds: every period is sr / f0 * (1 + jit * N(0, 1))
# samples and every pulse has amplitude 1 + shim * N(0, 1) (relative std `jit`, `shim`),
# placed at sub-sample positions by linear interpolation, then filtered by a resonance
# at 700 Hz with pole radius `r` and peak-normalized.
function synth_voice(sr::Int, f0::Real, dur::Real; jit::Real=0.0, shim::Real=0.0,
    r::Real=0.9, rng=Xoshiro(2))
    n = round(Int, dur * sr)
    x = zeros(n)
    t = 1.0
    while t < n - 1
        a = 1 + shim * randn(rng)
        i = floor(Int, t)
        fr = t - i
        x[i] += a * (1 - fr)
        x[i+1] += a * fr
        t += sr / f0 * (1 + jit * randn(rng))
    end
    θ = 2π * 700 / sr
    y = AudioTools.DSP.filt([1.0], [1.0, -2r * cos(θ), r^2], x)
    return Float32.(y ./ maximum(abs, y))
end

# mean absolute difference of two independent N(0, σ²) draws, over σ
const PAIR_FACTOR = 2 / sqrt(π)
# mean absolute deviation of a value from the mean of it and its two neighbours, over σ
const RAP_FACTOR = sqrt(6) / 3 * sqrt(2 / π)
