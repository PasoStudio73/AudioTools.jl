# Praat's harmonicity (harmonicity_praat). Bit-exact agreement with JuliaPraat was checked
# when porting; these tests pin the behaviour on synthetic voices.
using Test, AudioTools, Statistics, Random
include("synth.jl")

sounding(h) = filter(!=(-200.0), h.hnr)

@testset "Praat harmonicity" begin
    sr = 16000
    clean = synth_voice(sr, 120, 1.0)
    rng = Xoshiro(3)
    noisy = clean .+ 0.1f0 .* randn(rng, Float32, length(clean))
    noisier = clean .+ 0.5f0 .* randn(rng, Float32, length(clean))

    @testset "HNR falls with noise ($m)" for m in (:cc, :ac)
        hc = mean(sounding(harmonicity_praat(clean, sr; method=m)))
        hn = mean(sounding(harmonicity_praat(noisy, sr; method=m)))
        hm = mean(sounding(harmonicity_praat(noisier, sr; method=m)))
        @test hc > 25
        @test hc > hn > hm
        @test hm < 0
    end

    @testset "frame grid and silent frames" begin
        h = harmonicity_praat(clean, sr)
        @test length(h.time) == length(h.hnr)
        @test all(isapprox.(diff(h.time), 0.01))
        @test all(v -> v == -200 || -150 ≤ v ≤ 150, h.hnr)
        # silence between two voiced stretches is marked -200 dB
        x = vcat(clean, zeros(Float32, sr ÷ 2), clean)
        hx = harmonicity_praat(x, sr)
        mid = findall(t -> 1.1 < t < 1.4, hx.time)
        @test !isempty(mid) && all(==(-200.0), hx.hnr[mid])
        # an all-zero sound is silent everywhere
        @test all(==(-200.0), harmonicity_praat(zeros(sr), sr).hnr)
        # the time step sets the frame spacing
        @test all(isapprox.(diff(harmonicity_praat(clean, sr; time_step=0.005).time), 0.005))
    end

    @testset "Pitch and AudioFile methods" begin
        p = Pitch(clean, sr, Shs; pitchrange=(60, 400))
        @test harmonicity_praat(clean, p) == harmonicity_praat(clean, sr; pitch_floor=60)
        @test harmonicity_praat(clean, p; method=:ac) ==
              harmonicity_praat(clean, sr; pitch_floor=60, method=:ac)
        a = AudioFile(clean, sr)
        @test harmonicity_praat(a) == harmonicity_praat(clean, sr)
        @test harmonicity_praat(a, p) == harmonicity_praat(clean, p)
    end

    @testset "argument checks" begin
        @test_throws ArgumentError harmonicity_praat(clean, sr; method=:xx)
        @test_throws ArgumentError harmonicity_praat(clean, sr; method=:ac,
            periods_per_window=2)
        @test_throws ArgumentError harmonicity_praat(clean, sr; time_step=0)
        @test_throws ArgumentError harmonicity_praat(clean, sr; pitch_floor=0)
        @test_throws ArgumentError harmonicity_praat(Float32[], sr)
        # shorter than one analysis window
        @test_throws ArgumentError harmonicity_praat(clean[1:100], sr)
    end
end
