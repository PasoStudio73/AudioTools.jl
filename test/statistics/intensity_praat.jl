# Praat's intensity (intensity_praat, mean_intensity_praat). Bit-exact agreement with
# JuliaPraat was checked when porting; these tests pin the definitions.
using Test, AudioTools, Statistics

@testset "Praat intensity" begin
    sr = 16000
    t = (0:sr-1) ./ sr

    @testset "level of a sine" begin
        # a sine of amplitude A has mean square A²/2: 10 log10(A²/2 / 4e-10) dB
        for A in (1.0, 0.1, 0.01)
            r = intensity_praat(A .* sin.(2π * 440 .* t), sr)
            expected = 10 * log10(A^2 / 2 / 4e-10)
            @test all(v -> isapprox(v, expected; atol=0.01), r.intensity)
            @test isapprox(mean_intensity_praat(r.intensity), expected; atol=0.01)
        end
        # -20 dB in amplitude is -20 dB in intensity
        a = intensity_praat(sin.(2π * 440 .* t), sr).intensity
        b = intensity_praat(0.1 .* sin.(2π * 440 .* t), sr).intensity
        @test all(isapprox.(a .- b, 20; atol=1e-6))
    end

    @testset "frame grid, DC and silence" begin
        x = sin.(2π * 440 .* t)
        r = intensity_praat(x, sr)
        # default step 0.8 / pitch_floor, window 6.4 / pitch_floor
        @test all(isapprox.(diff(r.time), 0.008))
        @test all(isapprox.(diff(intensity_praat(x, sr; time_step=0.01).time), 0.01))
        @test length(intensity_praat(x, sr; pitch_floor=50).time) < length(r.time)
        # a DC offset is removed unless subtract_mean = false
        @test intensity_praat(x .+ 0.5, sr).intensity ≈ r.intensity
        @test all(intensity_praat(x .+ 0.5, sr; subtract_mean=false).intensity .>
                  r.intensity .+ 1)
        # digital silence is -300 dB
        @test all(==(-300.0), intensity_praat(zeros(sr), sr).intensity)
        y = vcat(x, zeros(sr))
        @test any(==(-300.0), intensity_praat(y, sr).intensity)
    end

    @testset "averaging" begin
        v = [60.0, 80.0]
        @test mean_intensity_praat(v; averaging=:db) ≈ 70
        @test mean_intensity_praat(v) ≈ 10 * log10((1e6 + 1e8) / 2)
        @test mean_intensity_praat(v; averaging=:sones) ≈ 10 * log2((2^6 + 2^8) / 2)
        # silent frames barely move the energy mean but sink the dB mean
        @test isapprox(mean_intensity_praat([80.0, -300.0]), 80 - 10 * log10(2); atol=1e-9)
        @test mean_intensity_praat([80.0, -300.0]; averaging=:db) ≈ -110
        @test isnan(mean_intensity_praat(Float64[]))
        @test_throws ArgumentError mean_intensity_praat(v; averaging=:rms)
    end

    @testset "Pitch and AudioFile methods, argument checks" begin
        x = Float32.(sin.(2π * 150 .* t))
        p = Pitch(x, sr, Shs; pitchrange=(60, 400))
        @test intensity_praat(x, p) == intensity_praat(x, sr; pitch_floor=60)
        @test intensity_praat(AudioFile(x, sr)) == intensity_praat(x, sr)
        @test intensity_praat(AudioFile(x, sr), p) == intensity_praat(x, p)
        @test_throws ArgumentError intensity_praat(x, sr; pitch_floor=0)
        @test_throws ArgumentError intensity_praat(x, sr; time_step=-1)
        @test_throws ArgumentError intensity_praat(Float32[], sr)
        # shorter than the window, 6.4 / 100 = 0.064 s
        @test_throws ArgumentError intensity_praat(x[1:800], sr)
    end
end
