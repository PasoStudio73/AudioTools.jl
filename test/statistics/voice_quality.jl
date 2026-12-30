using Test, AudioTools, Statistics, Random
include("synth.jl")

@testset "Voice quality summary" begin
    sr = 16000

    @testset "names" begin
        @test VOICE_QUALITY_NAMES == ["median_jitter", "iqr_jitter", "median_shimmer",
            "iqr_shimmer"]
        @test voice_quality_names() == VOICE_QUALITY_NAMES
        @test voice_quality_names(; jitter=(:local, :rap), shimmer=[:apq11]) ==
            ["median_jitter", "iqr_jitter", "median_jitter_rap", "iqr_jitter_rap",
             "median_shimmer_apq11", "iqr_shimmer_apq11"]
        @test_throws ArgumentError voice_quality_names(; jitter=:apq3)
        @test_throws ArgumentError voice_quality_names(; shimmer=:ppq5)
    end

    # two voiced stretches with different jitter and shimmer
    a = synth_voice(sr, 120, 1.0; jit=0.01, shim=0.05, rng=Xoshiro(1))
    b = synth_voice(sr, 140, 1.0; jit=0.02, shim=0.10, rng=Xoshiro(2))
    y = [a; zeros(Float32, sr ÷ 2); b]
    p = Pitch(y, sr, Rapt; pitchrange=(60, 400))

    @testset "type stability" begin
        m = period_marks(y, p)
        @test @inferred(period_marks(y, p)) isa Vector{PeriodMarks}
        @test @inferred(jitter(m; kind=:rap)) isa Vector{Float64}
        @test @inferred(jitter(y, p)) isa Vector{Float64}
        @test @inferred(shimmer(y, p; kind=:apq5)) isa Vector{Float64}
        @test @inferred(cpp(y, p)) isa Vector{Float32}
        @test @inferred(cpp(y, sr)) isa Vector{Float32}
    end
end
