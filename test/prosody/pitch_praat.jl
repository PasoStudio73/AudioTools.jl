# Praat's pitch analysis (PraatAc, PraatCc) and the voicing values of its voice report
# (voice_report_praat). Bit-exact agreement with JuliaPraat at Praat's frame times was
# checked when porting; these tests pin the behaviour on the AudioTools frame grid.
using Test, AudioTools, Statistics, Random

include("../statistics/synth.jl")

@testset "Praat pitch" begin
    sr = 16000
    v = Float64.(synth_voice(sr, 120, 1.0))

    @testset "f0 of a synthetic voice" begin
        for A in (PraatAc, PraatCc), accurate in (false, true)
            p = Pitch(v, sr, A; accurate)
            @test p.setup isa AudioTools.PraatSetup
            f = filter(!isnan, p.f0)
            @test count(p.voiced) > 0.8 * length(p)
            @test isapprox(median(f), 120; rtol=0.01)
            @test all(p.voiced .== .!isnan.(p.f0))
            @test all(0 .≤ p.voicing .≤ 1)
            # a clean voice correlates strongly
            @test median(p.voicing[p.voiced]) > 0.9
        end
    end

    @testset "frame grid and edges" begin
        p = Pitch(v, sr, PraatAc)
        # Praat's automatic step: 0.75 / floor (ac), 0.25 / floor (cc)
        @test p.setup.winstep == round(Int, 0.75 / 75 * sr)
        @test Pitch(v, sr, PraatCc).setup.winstep == round(Int, 0.25 / 75 * sr)
        @test length(p) == (length(v) - 1) ÷ p.setup.winstep + 1
        @test length(Pitch(v, sr, PraatAc; winstep=80)) == (length(v) - 1) ÷ 80 + 1
        # frames within half a window (1.5 periods of the floor, 20 ms) of an edge are
        # not analysed
        @test !p.voiced[1] && !p.voiced[end]
        @test p.voicing[1] == 0
        @test any(p.voiced[1:5])
    end

    @testset "silence, short and noisy input" begin
        z = Pitch(zeros(sr), sr, PraatAc)
        @test !any(z.voiced) && all(iszero, z.voicing)
        s = Pitch(v[1:300], sr, PraatAc)          # shorter than the window
        @test !any(s.voiced) && length(s) == 2
        n = Pitch(randn(MersenneTwister(1), sr), sr, PraatCc)
        @test count(n.voiced) < 0.2 * length(n)
        # a higher floor shortens the window, a narrower range drops octave errors
        @test isapprox(median(filter(!isnan, Pitch(v, sr, PraatAc;
            pitchrange=(100, 200)).f0)), 120; rtol=0.01)
    end

    @testset "errors" begin
        @test_throws ArgumentError Pitch(v, sr, PraatAc; pitchrange=(600, 75))
        @test_throws ArgumentError Pitch(v, sr, PraatAc; pitchrange=(75, 9000))
        @test_throws ArgumentError Pitch(v, sr, PraatAc; max_candidates=1)
        @test_throws ArgumentError Pitch(v, sr, PraatCc; octave_cost=NaN)
        @test_throws ArgumentError Pitch(v, sr, PraatAc; winstep=0)
    end
end

@testset "Praat voice report" begin
    sr = 16000
    v = Float64.(synth_voice(sr, 120, 1.0))
    p = Pitch(v, sr, PraatAc; pitchrange=(40, 450))
    r = voice_report_praat(v, p)
    @test 0 ≤ r.fraction_unvoiced < 0.1
    @test r.mean_autocorrelation > 0.9
    # the means are over the strengths of the voiced frames
    s = Float64.(p.voicing[p.voiced])
    @test r.mean_autocorrelation ≈ mean(s)
    @test r.mean_nhr ≈ mean((1 .- s) ./ s)
    @test r.mean_hnr ≈ mean(10 .* log10.(s ./ (1 .- s)))
    # the unanalysed edge frames are left out of the fraction
    @test r.fraction_unvoiced < count(.!p.voiced) / length(p)
    @test voice_report_praat(v, p; voicing_threshold=1.01).fraction_unvoiced == 1
    @test voice_report_praat(AudioFile(Float32.(v), sr), p) == r

    # noise is mostly unvoiced; silence has nothing to average
    n = randn(MersenneTwister(1), sr)
    @test voice_report_praat(n, Pitch(n, sr, PraatAc)).fraction_unvoiced > 0.8
    z = voice_report_praat(zeros(sr), Pitch(zeros(sr), sr, PraatAc))
    @test z.fraction_unvoiced == 1 && isnan(z.mean_autocorrelation) && isnan(z.mean_hnr)

    # other algorithms: their own voicing score, threshold 0.45
    h = Pitch(Float32.(v), sr, Hps; pitchrange=(40, 450))
    rh = voice_report_praat(v, h)
    @test rh.fraction_unvoiced ≈ count(<(0.45), h.voicing) / length(h)
    @test_throws ArgumentError voice_report_praat(v, p; voicing_threshold=NaN)
end
