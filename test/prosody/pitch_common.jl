# Shared helpers of the pitch tests (YIN, NCF and the spectral estimators).
using Test
using AudioTools
const AT = AudioTools

# distance in semitones (0 for the exact frequency)
semitones(a, b) = abs(12 * log2(max(a, 1e-9) / max(b, 1e-9)))

# harmonic tone with partials `ks` of `f0` and amplitudes 1/k, `dur` seconds
harmonic_tone(f0, sr, dur; ks=1:6) =
    sum(sin.(2π * k * f0 .* ((0:round(Int, dur * sr) - 1) ./ sr)) ./ k for k in ks)

# deterministic white Gaussian noise (LCG + Box-Muller, no Random dependency)
function lcg_noise(n; seed::UInt64=0x2545f4914f6cdd1d)
    s = seed
    u() = (s = s * 0x5851f42d4c957f2d + 0x14057b7ef767814f; ((s >> 11) + 0.5) / 2.0^53)
    return [sqrt(-2log(u())) * cospi(2u()) for _ in 1:n]
end

# frames whose analysis window lies entirely inside the signal
inner_frames(n, winstep, window) =
    [k for k in 1:((n - 1) ÷ winstep + 1)
        if (k - 1) * winstep - window ÷ 2 ≥ 0 && (k - 1) * winstep + window - window ÷ 2 ≤ n]

# invariants every pitch track must satisfy
function check_track(p::PitchTrack{T}, ::Type{S}) where {T,S}
    @test p.voiced == .!isnan.(p.f0)
    @test all(v -> zero(T) ≤ v ≤ one(T), p.voicing)
    @test length(p.voiced) == length(p.voicing) == length(p.f0)
    @test p.setup isa S
end

const NEW_PITCH_ALGOS = (Yin, Ncf, Hps, Lhs, Pef, Shs, Spinet, SpecPeak)
const PITCH_SETUPS = Dict(Yin => AT.YinSetup, Ncf => AT.NcfSetup, Hps => AT.HpsSetup,
    Lhs => AT.LhsSetup, Pef => AT.PefSetup, Shs => AT.ShsSetup, Spinet => AT.SpinetSetup, SpecPeak => AT.SpecPeakSetup)
