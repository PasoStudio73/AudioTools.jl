# Praat's jitter and shimmer (jitter_praat, shimmer_praat) on Praat's glottal pulses
# (praat_pulses). Bit-exact agreement with JuliaPraat was checked when porting; these
# tests pin the definitions and the behaviour on synthetic voices.
using Test, AudioTools, Statistics, Random
include("synth.jl")

# pulse times (s) at the cumulative sums of `periods` (s)
pulses_from(periods) = cumsum([0.01; periods])

@testset "Praat jitter and shimmer" begin
    @testset "jitter definitions on known periods" begin
        # periods alternating 10.0 and 10.2 ms: mean 10.1 ms, pairs differ by 0.2 ms
        p = pulses_from(repeat([0.0100, 0.0102], 10))
        @test jitter_praat(p) ≈ 0.0002 / 0.0101
        @test jitter_praat(p; kind=:absolute) ≈ 0.0002
        # |T[i] - mean of 3| = 2/3 of the difference
        @test jitter_praat(p; kind=:rap) ≈ (2 / 3 * 0.0002) / 0.0101
        # |T[i] - mean of 5| = 2/5 of the difference
        @test jitter_praat(p; kind=:ppq5) ≈ (2 / 5 * 0.0002) / 0.0101
        @test jitter_praat(p; kind=:ddp) ≈ 3 * jitter_praat(p; kind=:rap)
        # constant periods: no jitter
        @test all(k -> abs(jitter_praat(pulses_from(fill(0.01, 20)); kind=k)) < 1e-12,
            JITTER_KINDS)
    end

    @testset "jitter: unusable periods and too few periods" begin
        # periods outside the range are not used
        p = pulses_from(repeat([0.0100, 0.0102], 10))
        @test isnan(jitter_praat(p; period_range=(0.02, 0.03)))
        # equal bounds accept every interval
        @test jitter_praat(p; period_range=(0.0, 0.0)) ≈ jitter_praat(p)
        # two pulses are one period: nothing to compare
        @test all(k -> isnan(jitter_praat([0.0, 0.01]; kind=k)), JITTER_KINDS)
        @test isnan(jitter_praat(Float64[]))
        # ppq5 needs five periods, rap three
        p4 = pulses_from([0.0100, 0.0102, 0.0100, 0.0102])
        @test !isnan(jitter_praat(p4; kind=:rap)) && isnan(jitter_praat(p4; kind=:ppq5))
    end

    @testset "shimmer: constant and modulated amplitude" begin
        # a sine at 100 Hz with pulses on its period: equal amplitudes, no shimmer
        sr = 16000
        x = sin.(2π * 100 .* ((0:sr-1) ./ sr))
        p = collect(0.0125:0.01:0.9)
        @test all(k -> abs(shimmer_praat(x, sr, p; kind=k)) < 1e-6, SHIMMER_KINDS)
        # alternate the amplitude of the periods by ±5 %
        g = [isodd(floor(Int, (i - 1) / 160)) ? 1.05 : 0.95 for i in 1:sr]
        s = shimmer_praat(x .* g, sr, p)
        @test 0.05 < s < 0.11
        @test shimmer_praat(x .* g, sr, p; kind=:db) > 0
        @test shimmer_praat(x .* g, sr, p; kind=:dda) ≈ 3 * shimmer_praat(x .* g, sr, p;
            kind=:apq3)
        # too few pulses
        @test isnan(shimmer_praat(x, sr, [0.0125, 0.0225]))
    end

    @testset "synthetic voices through Pitch" begin
        sr = 16000
        for A in (Rapt, Shs)
            # clean voice at 120 Hz: one pulse per period, almost no perturbation
            x = synth_voice(sr, 120, 1.0)
            p = Pitch(x, sr, A)
            pp = praat_pulses(x, p)
            @test issorted(pp) && length(pp) ≥ 100
            # (a pulse at the voicing onset can be off; the measures drop that period)
            @test isapprox(median(diff(pp)), 1 / 120; rtol=0.002)
            @test count(t -> isapprox(t, 1 / 120; rtol=0.02), diff(pp)) ≥ 0.95 * (length(pp) - 1)
            @test jitter_praat(x, p) < 0.003
            @test shimmer_praat(x, p) < 0.01
            # 1 % period jitter, 10 % amplitude shimmer: within 25 % of the expected
            # mean absolute differences of independent draws
            x = synth_voice(sr, 120, 1.0; jit=0.01)
            p = Pitch(x, sr, A)
            @test isapprox(jitter_praat(x, p), PAIR_FACTOR * 0.01; rtol=0.25)
            @test isapprox(jitter_praat(x, p; kind=:rap), RAP_FACTOR * 0.01; rtol=0.25)
            x = synth_voice(sr, 120, 1.0; shim=0.1)
            p = Pitch(x, sr, A)
            @test isapprox(shimmer_praat(x, p), PAIR_FACTOR * 0.1; rtol=0.25)
        end
    end

    @testset "voice breaks" begin
        # 10 ms periods with two long intervals (30 ms, then 25 + 40 ms in a row): with a
        # 75 Hz floor anything above 1.25 / 75 = 16.7 ms is a break, a run counts once
        p = pulses_from([fill(0.01, 5); 0.030; fill(0.01, 5); 0.025; 0.040; fill(0.01, 5)])
        b = breaks_praat(p, 0.5)
        @test b.count == 2
        @test b.duration ≈ 0.030 + 0.025 + 0.040
        @test b.degree ≈ b.duration / 0.5
        # a higher floor makes the 10 ms periods breaks too
        @test breaks_praat(p, 0.5; pitch_floor=150).count == 1
        # the interval before the last pulse is not examined (as in Praat)
        @test breaks_praat([0.0, 0.01, 0.02, 0.1], 0.2).count == 0
        # fewer than two pulses: nothing measured
        b0 = breaks_praat(Float64[], 1.0)
        @test b0.count == 0 && b0.duration == 0 && isnan(b0.degree)
        @test breaks_praat([0.1], 1.0).count == 0
        @test_throws ArgumentError breaks_praat(p, 0.5; pitch_floor=0)

        # through Pitch: voice, 0.3 s gap, voice, 0.2 s gap, voice
        sr = 16000
        v = synth_voice(sr, 120, 0.4)
        gap(d) = zeros(Float32, round(Int, d * sr))
        y = vcat(v, gap(0.3), v, gap(0.2), v)
        b = breaks_praat(y, Pitch(y, sr, Shs; pitchrange=(40, 450)))
        @test b.count == 2
        @test 0.5 ≤ b.duration < 0.55
        @test b.degree ≈ b.duration / (length(y) / sr)
        # continuous voicing: no breaks
        @test breaks_praat(v, Pitch(v, sr, Shs)).count == 0
    end

    @testset "edge cases and argument checks" begin
        sr = 16000
        x = synth_voice(sr, 120, 0.3)
        p = Pitch(x, sr, Shs)
        # an unvoiced track has no pulses
        silent = zeros(Float32, sr ÷ 2)
        ps = Pitch(silent, sr, Shs)
        @test isempty(praat_pulses(silent, ps))
        @test isnan(jitter_praat(silent, ps)) && isnan(shimmer_praat(silent, ps))
        @test_throws ArgumentError jitter_praat(x, p; kind=:apq3)
        @test_throws ArgumentError shimmer_praat(x, p; kind=:rap)
        @test_throws ArgumentError jitter_praat(x, p; period_range=(0.02, 0.01))
        @test_throws ArgumentError shimmer_praat(x, p; max_amplitude_factor=Inf)
        # AudioFile methods
        audio = AudioFile(x, sr)
        @test jitter_praat(audio, p) == jitter_praat(x, p)
        @test shimmer_praat(audio, p) == shimmer_praat(x, p)
        @test praat_pulses(audio, p) == praat_pulses(x, p)
    end
end
