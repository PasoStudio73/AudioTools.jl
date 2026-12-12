using Test
using AudioTools
const AT = AudioTools

const ALL_SCALES = (Htk, Slaney, Bark, Erb, LinSpace, LogSpace, Octave, Octave{24})
# scales whose freqrange gives the outer band edges
const EDGE_SCALES = (Htk, Slaney, Bark, Erb)

# a frequency grid every scale accepts (LogSpace and Octave need f > 0)
const FREQS = range(20.0, 20000.0; length=1000)

@testset "scale" begin
    @testset "scale types" begin
        for S in ALL_SCALES
            @test S <: AT.AbstractScale
        end
        @test Octave{24} <: Octave
    end

    # ------------------------------------------------------------------------------------ #
    #                                  warp and unwarp                                     #
    # ------------------------------------------------------------------------------------ #
    @testset "known values" begin
        # HTK mel: 1000 Hz ≈ 1000 mel by construction of the 2595 / 700 constants
        @test AT.warp(Htk, 0.0) == 0
        @test AT.warp(Htk, 1000.0) ≈ 1000 atol = 0.05
        @test AT.warp(Htk, 700.0) ≈ 2595 * log10(2)

        # Slaney: linear 3f/200 up to 1 kHz (= 15 mel), 27 mel per factor 6.4 above
        @test AT.warp(Slaney, 0.0) == 0
        @test AT.warp(Slaney, 500.0) ≈ 7.5
        @test AT.warp(Slaney, 1000.0) ≈ 15
        @test AT.warp(Slaney, 6400.0) ≈ 42
        @test AT.unwarp(Slaney, 42.0) ≈ 6400

        # Bark (Traunmüller): uncorrected between 2 and 20.1 bark ...
        @test AT.warp(Bark, 1000.0) ≈ 26.81 * 1000 / 2960 - 0.53
        # ... and with the low and high corrections outside (MATLAB hz2bark)
        z0(f) = 26.81f / (1960 + f) - 0.53
        @test AT.warp(Bark, 100.0) ≈ z0(100) + 0.15 * (2 - z0(100))
        @test AT.warp(Bark, 15000.0) ≈ z0(15000) + 0.22 * (z0(15000) - 20.1)

        # ERB-rate (Glasberg–Moore)
        @test AT.warp(Erb, 0.0) == 0
        @test AT.warp(Erb, 1000.0) ≈ 21.3654 * log10(1 + 4.368)

        # LinSpace is the identity, LogSpace counts octaves from 440 Hz
        @test AT.warp(LinSpace, 1234.5) == 1234.5
        @test AT.warp(LogSpace, 440.0) == 0
        @test AT.warp(LogSpace, 880.0) ≈ 1
        @test AT.warp(LogSpace, 220.0) ≈ -1

        # Octave counts bins from A4: semitones by default
        @test AT.warp(Octave, 440.0) == 0
        @test AT.warp(Octave, 880.0) ≈ 12
        @test AT.warp(Octave{24}, 880.0) ≈ 24
        @test AT.unwarp(Octave, 3.0) ≈ 440 * 2^(3 / 12) # C5, 523.25 Hz
        @test AT.unwarp(Octave, -9.0) ≈ 261.6255653 atol = 1e-6 # C4
    end

    @testset "Bark corrections are continuous" begin
        # the corrected scale meets the uncorrected one at 2 and 20.1 bark
        for z in (2.0, 20.1)
            @test AT.unwarp(Bark, prevfloat(z)) ≈ AT.unwarp(Bark, nextfloat(z))
        end
        # the frequencies where the uncorrected value is 2 and 20.1 bark
        f2, f201 = AT.unwarp(Bark, 2.0), AT.unwarp(Bark, 20.1)
        @test AT.warp(Bark, f2) ≈ 2
        @test AT.warp(Bark, f201) ≈ 20.1
        @test AT.warp(Bark, prevfloat(f2)) ≈ AT.warp(Bark, nextfloat(f2))
    end

    @testset "round trip, $S, $T" for S in ALL_SCALES, T in (Float32, Float64)
        f = T.(FREQS)
        @test AT.unwarp.(S, AT.warp.(S, f)) ≈ f rtol = 50eps(T)
    end

    @testset "monotonic" begin
        for S in ALL_SCALES
            @test issorted(AT.warp.(S, FREQS); lt=(≤))
            @test allunique(AT.warp.(S, FREQS))
        end
    end

    @testset "element type" begin
        for S in ALL_SCALES, T in (Float32, Float64)
            @test @inferred(AT.warp(S, T(1000))) isa T
            @test @inferred(AT.unwarp(S, AT.warp(S, T(1000)))) isa T
            @test AT.warp.(S, T.(FREQS)) isa Vector{T}
        end
        # an integer frequency is converted to Float64
        for S in ALL_SCALES
            @test AT.warp(S, 1000) === AT.warp(S, 1000.0)
            @test AT.unwarp(S, 3) === AT.unwarp(S, 3.0)
        end
    end

    @testset "bare Octave is Octave{12}" begin
        @test AT.warp.(Octave, FREQS) == AT.warp.(Octave{12}, FREQS)
        @test AT.unwarp(Octave, 7.0) == AT.unwarp(Octave{12}, 7.0)
    end

    # ------------------------------------------------------------------------------------ #
    #                                     band edges                                       #
    # ------------------------------------------------------------------------------------ #
    @testset "shape and type, $S, $T" for S in ALL_SCALES, T in (Float32, Float64)
        for nb in (2, 26, 64)
            e = AT.band_edges(S, T, (50, 8000), nb)
            @test e isa Vector{T}
            @test length(e) == nb + 2
            @test issorted(e; lt=(≤)) && allunique(e)
            @test all(isfinite, e)
        end
        # computed in Float64 and converted: Float32 is exactly the rounded Float64
        @test AT.band_edges(S, Float32, (50, 8000), 26) ==
              Float32.(AT.band_edges(S, Float64, (50, 8000), 26))
    end

    @testset "outer edges given, $S" for S in EDGE_SCALES
        for (fr, nb) in (((0, 8000), 26), ((20, 8000), 40), ((300, 22050), 64))
            e = AT.band_edges(S, Float64, fr, nb)
            # the range gives the two outer edges
            @test e[1] ≈ fr[1] atol = 1e-9
            @test e[end] ≈ fr[2]
            # evenly spaced in scale units
            m = AT.warp.(S, e)
            @test all(≈(m[2] - m[1]), diff(m))
        end
        @test length(AT.band_edges(S, Float64, (0, 8000), 1)) == 3
    end

    @testset "first and last centre given, LinSpace" begin
        e = AT.band_edges(LinSpace, Float64, (100, 4000), 14)
        @test e[2] ≈ 100
        @test e[end-1] ≈ 4000
        @test all(≈(300), diff(e)) # (4000 - 100) / 13, one step beyond each end
        @test e[1] ≈ -200
        @test e[end] ≈ 4300
    end

    @testset "first and last centre given, LogSpace" begin
        e = AT.band_edges(LogSpace, Float64, (110, 3520), 6)
        @test e[2] ≈ 110
        @test e[end-1] ≈ 3520
        @test all(≈(2), e[2:end] ./ e[1:end-1]) # 110 → 3520 is 5 octaves in 5 steps
        @test e[1] ≈ 55
        @test e[end] ≈ 7040
    end

    @testset "Octave" begin
        # A2 = 110 Hz is a bin: the first centre is exactly on it
        e = AT.band_edges(Octave, Float64, (110, 8000), 24)
        @test e[2] ≈ 110
        @test all(≈(2^(1 / 12)), e[2:end] ./ e[1:end-1])
        @test e[end-1] ≈ 110 * 2^(23 / 12)
        # the high end of the range is ignored
        @test AT.band_edges(Octave, Float64, (110, 500), 24) == e
        # the low end is rounded to the nearest bin
        @test AT.band_edges(Octave, Float64, (112, 8000), 24) ≈ e
        @test AT.band_edges(Octave, Float64, (114, 8000), 24)[2] ≈ 110 * 2^(1 / 12)
        # B bins per octave
        e24 = AT.band_edges(Octave{24}, Float64, (110, 8000), 48)
        @test all(≈(2^(1 / 24)), e24[2:end] ./ e24[1:end-1])
        @test e24[end-1] ≈ 110 * 2^(47 / 24)
        # bare Octave is Octave{12}
        @test AT.band_edges(Octave, Float64, (55, 8000), 10) ==
              AT.band_edges(Octave{12}, Float64, (55, 8000), 10)
    end

    @testset "errors" begin
        for S in ALL_SCALES
            @test_throws ArgumentError AT.band_edges(S, Float64, (50, 8000), 0)
        end
        # LinSpace and LogSpace need a step between two centres
        @test_throws ArgumentError AT.band_edges(LinSpace, Float64, (50, 8000), 1)
        @test_throws ArgumentError AT.band_edges(LogSpace, Float64, (50, 8000), 1)
        # log scales need a positive low frequency
        @test_throws ArgumentError AT.band_edges(LogSpace, Float64, (0, 8000), 10)
        @test_throws ArgumentError AT.band_edges(Octave, Float64, (0, 8000), 10)
        # B must be an integer in 4:48
        @test_throws ArgumentError AT.band_edges(Octave{3}, Float64, (55, 8000), 10)
        @test_throws ArgumentError AT.band_edges(Octave{49}, Float64, (55, 8000), 10)
        @test_throws ArgumentError AT.band_edges(Octave{12.0}, Float64, (55, 8000), 10)
        # not a scale
        @test_throws MethodError AT.band_edges(Hanning, Float64, (55, 8000), 10)
        @test_throws MethodError AT.warp(Hanning, 1000.0)
    end
end
