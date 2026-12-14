using Test, AudioTools, Statistics, Random
include("synth.jl")

# constant 100-sample periods with the given mark amplitudes
amp_marks(amp; sr=10000) = PeriodMarks(collect(1.0:100.0:1.0+100(length(amp)-1)), amp, sr)

@testset "Shimmer" begin
    @testset "definitions on known amplitudes" begin
        # 20 periods with amplitudes alternating 1.0 and 1.1 (mean 1.05); the amplitude
        # of a period is that of the mark that starts it, the last mark is not used
        m = amp_marks([repeat([1.0, 1.1], 10); 1.0])
        @test shimmer(m) ≈ 0.1 / 1.05
        @test shimmer(m; kind=:local) ≈ 0.1 / 1.05
        @test shimmer(m; kind=:db) ≈ 20 * log10(1.1)
        @test shimmer(m; kind=:apq3) ≈ (0.2 / 3) / 1.05
        @test shimmer(m; kind=:apq5) ≈ 0.04 / 1.05
        @test shimmer(m; kind=:apq11) ≈ (0.6 / 11) / 1.05
        @test shimmer(m; kind=:dda) ≈ 0.2 / 1.05
        @test shimmer(m; kind=:dda) ≈ 3 * shimmer(m; kind=:apq3)
        # constant amplitudes: no shimmer
        @test all(k -> shimmer(amp_marks(ones(21)); kind=k) == 0, SHIMMER_KINDS)
    end

    @testset "unusable amplitudes are left out" begin
        amp = [1.0, 1.1, 1.0, 1.1, 2.5, 1.0, 1.1, 1.0, 1.1]
        m = amp_marks(amp)
        # 2.5 differs from its neighbours by more than 1.6: five pairs of 0.1 are left,
        # over the seven other amplitudes of the eight periods
        used = [1.0, 1.1, 1.0, 1.1, 1.0, 1.1, 1.0]
        @test shimmer(m) ≈ 0.1 / mean(used)
        @test shimmer(m; max_amplitude_factor=3.0) > 0.1 / mean(used)
        # non-positive amplitudes are never used
        m0 = amp_marks([1.0, 1.1, 1.0, 1.1, 0.0, 1.0, 1.1, 1.0, 1.1])
        @test shimmer(m0) ≈ 0.1 / mean(used)
        # period checks apply to shimmer too
        @test isnan(shimmer(m; period_range=(0.02, 0.03)))
        bad = PeriodMarks([1.0, 101.0, 201.0, 401.0, 501.0, 601.0], ones(6), 10000)
        @test shimmer(bad; min_pairs=1) == 0
        @test isnan(shimmer(bad; min_pairs=3))
    end

    @testset "too few periods, per stretch and pooled" begin
        @test isnan(shimmer(amp_marks([1.0, 1.1, 1.0])))
        @test shimmer(amp_marks([1.0, 1.1, 1.0]); min_pairs=1) ≈ 0.1 / 1.05
        @test isnan(shimmer(amp_marks(ones(10)); kind=:apq11, min_pairs=1))
        a = amp_marks([repeat([1.0, 1.1], 5); 1.0])
        b = amp_marks([repeat([1.0, 1.2], 5); 1.0])
        @test shimmer([a, b]) ≈ [0.1 / 1.05, 0.2 / 1.1]
        @test only(shimmer([a, b]; pooled=true)) ≈ 0.15 / 1.075
        @test isempty(shimmer(PeriodMarks[]))
    end

    @testset "argument checks" begin
        m = amp_marks(ones(10))
        @test_throws ArgumentError shimmer(m; kind=:rap)
        @test_throws ArgumentError shimmer(m; max_amplitude_factor=0.5)
        @test_throws ArgumentError shimmer(m; min_pairs=0)
    end

    @testset "synthetic voice with known shimmer" begin
        sr = 16000
        prev = 0.0
        for σ in (0.02, 0.05, 0.1)
            y = synth_voice(sr, 120, 2.0; shim=σ, rng=Xoshiro(round(Int, 1000σ)))
            p = PitchTrack(y, sr, Rapt; pitchrange=(60, 400))
            s = shimmer(y, p)
            @test s isa Vector{Float64} && length(s) == 1
            @test isapprox(only(s), PAIR_FACTOR * σ; rtol=0.15)
            @test isapprox(only(shimmer(y, p; kind=:apq3)), RAP_FACTOR * σ; rtol=0.15)
            @test isapprox(only(shimmer(y, p; kind=:db)),
                20 / log(10) * PAIR_FACTOR * σ; rtol=0.15)
            @test only(shimmer(y, p; kind=:dda)) ≈ 3 * only(shimmer(y, p; kind=:apq3))
            @test only(s) > prev
            prev = only(s)
            # amplitude perturbation does not show up as jitter
            @test only(jitter(y, p)) < 1e-3
        end
    end

    @testset "silence" begin
        x = zeros(Float32, 16000)
        @test isempty(shimmer(x, PitchTrack(x, 16000, Rapt)))
    end
end
