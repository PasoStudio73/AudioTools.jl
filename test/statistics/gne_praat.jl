# Praat's glottal-to-noise excitation ratio (gne_praat). Bit-exact agreement with JuliaPraat
# was checked when porting; these tests pin the definitions.
using Test, AudioTools, Random

include("synth.jl")

@testset "Praat GNE" begin
    sr = 16000

    @testset "bands and matrix" begin
        x = Float64.(synth_voice(sr, 120, 0.5))
        r = gne_praat(x, sr)
        # centres 500:80:4500, accumulated as in Praat
        @test length(r.frequency) == 51
        @test r.frequency[1] == 500 && isapprox(r.frequency[end], 4500)
        @test size(r.correlation) == (51, 51)
        # only the lower triangle of bands at least bandwidth / 2 apart is filled
        @test all(iszero, [r.correlation[i, j] for i in 1:51 for j in 1:51
                           if i ≤ j || i - j < 1000 / 2 / 80])
        @test r.gne == maximum(r.correlation)
        @test all(≤(1 + 1e-12), r.correlation)
        r2 = gne_praat(x, sr; bandwidth=500, step=100, maximum_frequency=3000)
        @test r2.frequency == 500:100:3000
    end

    @testset "voice vs noise" begin
        v = Float64.(synth_voice(sr, 120, 1.0))
        n = randn(MersenneTwister(1), sr)
        gv, gn = gne_praat(v, sr).gne, gne_praat(n, sr).gne
        @test gv > 0.95
        @test gn < 0.5
        # voice buried in noise falls in between
        gm = gne_praat(v ./ maximum(abs, v) .+ 0.3 .* n, sr).gne
        @test gn < gm < gv
        # independent of the level
        @test isapprox(gne_praat(0.01 .* v, sr).gne, gv; atol=1e-9)
    end

    @testset "errors" begin
        # the sound must hold two LPC windows (60 ms) once resampled to 10 kHz
        @test_throws ArgumentError gne_praat(randn(959), sr)
        @test gne_praat(randn(MersenneTwister(2), 960), sr).gne isa Float64
        @test_throws ArgumentError gne_praat(randn(sr), sr; bandwidth=0)
        @test_throws ArgumentError gne_praat([1.0, NaN, 0.0], sr)
    end
end
