using Test, AudioTools, Statistics, Random

@testset "Rhythm" begin
    rng = Xoshiro(3)
    sr = 16000
    function burst(f0, dur)
        t = (0:round(Int, dur * sr)-1) ./ sr
        env = 0.5 .- 0.5 .* cos.(2π .* t ./ dur)
        env .* sum(sin.(2π .* (k * f0) .* t) ./ k for k in 1:5)
    end
    seg(d) = zeros(round(Int, d * sr))
    # 6 syllables, 180 ms each every 400 ms, a 1 s pause after the third: 4 s in all
    x = vcat(seg(0.3), [vcat(burst(140, 0.18), seg(0.22)) for _ in 1:3]..., seg(1.0),
             [vcat(burst(160, 0.18), seg(0.22)) for _ in 1:3]..., seg(0.3))
    x = Float32.(x .+ 1e-4 .* randn(rng, length(x)))
    p = PitchTrack(x, sr, Rapt; pitchrange=(60, 300))

    @testset "speech mask" begin
        s = speech_mask(p)
        @test s isa BitVector && length(s) == length(p)
        @test !any(s[1:20]) && !any(s[160:240])        # leading silence, long pause
        @test isempty(speech_mask(PitchTrack(Float32[], sr, Rapt)))
        @test !any(speech_mask(PitchTrack(zeros(Float32, sr), sr, Rapt)))
    end

    @testset "syllable nuclei" begin
        s = syllables(p)
        @test length(s) == 6
        centres = [0.39, 0.79, 1.19, 2.59, 2.99, 3.39]  # burst centres in seconds
        @test all(abs.((s .- 1) .* 160 ./ sr .- centres) .≤ 0.03)
    end

    @testset "rates" begin
        r = rhythm(p)
        @test r isa NamedTuple{(:intensity_std, :pause_ratio, :voicing_ratio,
                                :speech_rate, :articulation_rate),NTuple{5,Float32}}
        @test r.speech_rate ≈ 1.5
        @test 0.6 < r.pause_ratio < 0.85
        @test 0 ≤ r.voicing_ratio ≤ 1
        @test r.articulation_rate > r.speech_rate
        z = rhythm(PitchTrack(zeros(Float32, sr), sr, Rapt))
        @test z.pause_ratio == 1 && z.speech_rate == 0 && z.voicing_ratio == 0
    end
end
