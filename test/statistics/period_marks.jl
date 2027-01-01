using Test, AudioTools, Statistics, Random
using AudioTools: get_periods
include("synth.jl")

@testset "Period marks" begin
    sr = 16000

    @testset "marks follow the periods of a pulse train" begin
        for f0 in (90, 150, 240)
            y = synth_voice(sr, f0, 1.0)
            p = Pitch(y, sr, Rapt; pitchrange=(60, 400))
            marks = period_marks(y, p)
            @test marks isa Vector{PeriodMarks}
            @test length(marks) == 1
            m = only(marks)
            @test length(m) == length(m.amp) > 0.8 * f0
            @test issorted(m.pos)
            @test m.sr == sr
            T = get_periods(m)
            @test T ≈ diff(m.pos) ./ sr
            @test isapprox(median(T), 1 / f0; rtol=1e-3)
            @test all(>(0), m.amp)
        end
    end

    @testset "voiced stretches give separate marks" begin
        y = synth_voice(sr, 130, 1.5)
        y[8001:16000] .= 0
        p = Pitch(y, sr, Rapt; pitchrange=(60, 400))
        marks = period_marks(y, p)
        @test length(marks) == 2
        @test last(marks[1].pos) < 8001 < first(marks[2].pos)
    end

    @testset "parameters" begin
        y = synth_voice(sr, 130, 1.0; jit=0.01)
        p = Pitch(y, sr, Rapt; pitchrange=(60, 400))
        n = length(only(period_marks(y, p)))
        # a correlation threshold no cycle can reach stops every chain at its first mark
        @test all(m -> length(m) == 1, period_marks(y, p; min_correlation=1.0))
        @test length(only(period_marks(y, p; lag_range=(0.9, 1.1)))) == n
        @test_throws ArgumentError period_marks(y, p; lag_range=(1.1, 1.2))
        @test_throws ArgumentError period_marks(y, p; lag_range=(0.8, 0.9))
        @test_throws ArgumentError period_marks(y, p; min_correlation=2)
    end

    @testset "silence and empty input" begin
        x = zeros(Float32, sr)
        @test isempty(period_marks(x, Pitch(x, sr, Rapt)))
        @test isempty(period_marks(Float32[], Pitch(Float32[], sr, Rapt)))
    end
end
