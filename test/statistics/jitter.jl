using Test, AudioTools, Statistics, Random
include("synth.jl")

# marks at the cumulative sums of `periods` (samples), unit amplitudes
marks_from(periods; sr=10000, amp=ones(length(periods) + 1)) =
    PeriodMarks(cumsum([1.0; periods]), amp, sr)

@testset "Jitter" begin
    @testset "definitions on known periods" begin
        # periods alternating 100 and 102 samples: mean 101
        P = repeat([100.0, 102.0], 10)
        m = marks_from(P)
        @test jitter(m) ≈ 2 / 101
        @test jitter(m; kind=:local) ≈ 2 / 101
        @test jitter(m; kind=:absolute) ≈ 2 / 10000
        # |T[i] - mean of 3| = 4/3 for every inner period
        @test jitter(m; kind=:rap) ≈ (4 / 3) / 101
        # |T[i] - mean of 5| = 0.8 for every inner period
        @test jitter(m; kind=:ppq5) ≈ 0.8 / 101
        @test jitter(m; kind=:ddp) ≈ 4 / 101
        @test jitter(m; kind=:ddp) ≈ 3 * jitter(m; kind=:rap)
        # constant periods: no jitter
        @test jitter(marks_from(fill(100.0, 20))) == 0
        @test all(k -> jitter(marks_from(fill(100.0, 20)); kind=k) == 0, JITTER_KINDS)
    end

    @testset "unusable periods are left out" begin
        P = [100.0, 102.0, 100.0, 102.0, 150.0, 100.0, 102.0, 100.0]
        m = marks_from(P)
        # the 150-sample period differs from its neighbours by more than 1.3: five
        # pairs of 2 samples are left, over the seven other periods (mean 706 / 7)
        @test jitter(m) ≈ 2 / (706 / 7)
        # with a looser factor it counts
        @test jitter(m; max_period_factor=2.0) > 2 / (706 / 7)
        # periods outside period_range (seconds) are not used
        @test jitter(m; period_range=(0.0001, 0.0105)) ≈ 2 / (706 / 7)
        @test isnan(jitter(m; period_range=(0.02, 0.03)))
    end

    @testset "too few periods" begin
        m = marks_from([100.0, 102.0, 100.0])    # 2 pairs
        @test isnan(jitter(m))
        @test jitter(m; min_pairs=2) ≈ 2 / (302 / 3)
        @test isnan(jitter(m; kind=:ppq5, min_pairs=1))   # needs 5 periods
        @test isnan(jitter(marks_from(Float64[])))
        @test isempty(jitter([m]))
        @test isempty(jitter(PeriodMarks[]))
    end

    @testset "per stretch and pooled" begin
        a = marks_from(repeat([100.0, 102.0], 5))
        b = marks_from(repeat([100.0, 104.0], 5))
        @test jitter([a, b]) ≈ [2 / 101, 4 / 102]
        pooled = jitter([a, b]; pooled=true)
        @test length(pooled) == 1
        @test only(pooled) ≈ 3 / 101.5
        # a stretch with too few pairs is left out
        @test jitter([a, marks_from([100.0, 110.0])]) ≈ [2 / 101]
    end

    @testset "argument checks" begin
        m = marks_from(fill(100.0, 10))
        @test_throws ArgumentError jitter(m; kind=:apq3)
        @test_throws ArgumentError jitter(m; max_period_factor=0.9)
        @test_throws ArgumentError jitter(m; min_pairs=0)
        @test_throws ArgumentError jitter(m; period_range=(0.01, 0.001))
    end

    @testset "synthetic voice with known jitter" begin
        sr = 16000
        y0 = synth_voice(sr, 120, 2.0)
        p0 = PitchTrack(y0, sr, Rapt; pitchrange=(60, 400))
        @test only(jitter(y0, p0; pooled=true)) < 1e-3
        prev = 0.0
        for σ in (0.005, 0.01, 0.02)
            y = synth_voice(sr, 120, 2.0; jit=σ, rng=Xoshiro(round(Int, 1000σ)))
            p = PitchTrack(y, sr, Rapt; pitchrange=(60, 400))
            j = jitter(y, p)
            @test j isa Vector{Float64} && length(j) == 1
            @test isapprox(only(j), PAIR_FACTOR * σ; rtol=0.15)
            @test isapprox(only(jitter(y, p; kind=:rap)), RAP_FACTOR * σ; rtol=0.15)
            @test only(jitter(y, p; kind=:ddp)) ≈ 3 * only(jitter(y, p; kind=:rap))
            @test isapprox(only(jitter(y, p; kind=:absolute)),
                PAIR_FACTOR * σ / 120; rtol=0.15)
            @test only(j) > prev
            prev = only(j)
        end
    end

    @testset "silence and short voicing" begin
        sr = 16000
        x = zeros(Float32, sr)
        @test isempty(jitter(x, PitchTrack(x, sr, Rapt)))
        # a voiced burst of a few periods cannot give min_pairs pairs
        y = synth_voice(sr, 120, 1.0)
        y[1:7000] .= 0
        y[7300:end] .= 0
        p = PitchTrack(y, sr, Rapt; pitchrange=(60, 400))
        @test isempty(jitter(y, p))
    end
end
