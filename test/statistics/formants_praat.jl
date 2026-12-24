# Praat's formant analysis (formants_praat). Agreement with JuliaPraat (to ~1e-12) was
# checked when porting; these tests pin the behaviour on synthetic vowels.
using Test, AudioTools, Statistics, Random

# glottal pulse train at f0 Hz (1 % jitter) through one resonator per formant
function vowel(sr, f0, dur, F, B; rng=Xoshiro(1))
    n = round(Int, dur * sr)
    x = zeros(n)
    t = 1.0
    while t < n - 1
        x[floor(Int, t)] += 1
        t += sr / f0 * (1 + 0.01randn(rng))
    end
    for (f, b) in zip(F, B)
        r = exp(-π * b / sr)
        θ = 2π * f / sr
        x = AudioTools.DSP.filt([1.0], [1.0, -2r * cos(θ), r^2], x)
    end
    return Float32.(x ./ maximum(abs, x))
end

track_median(M, j) = median(filter(!isnan, M[j, :]))

@testset "Praat formants" begin
    B = (80, 90, 120, 200, 250)
    vowels = ((700, 1220, 2600, 3500, 4500), (270, 2290, 3010, 3600, 4500),
        (300, 870, 2240, 3400, 4400))

    @testset "synthetic vowels at $sr Hz" for sr in (16000, 44100)
        for F in vowels
            x = vowel(sr, 120, 1.0, F, B)
            p = Pitch(x, sr, Shs)
            M = formants_praat(x, p; nformants=3)
            @test size(M) == (3, length(p)) && eltype(M) == Float32
            # a low F1 is pulled towards the harmonics of f0 (LPC on a harmonic spectrum, as
            # in Praat): within about one harmonic spacing; F2 and F3 within 5 %
            @test isapprox(track_median(M, 1), F[1]; atol=150)
            @test isapprox(track_median(M, 2), F[2]; rtol=0.05)
            @test isapprox(track_median(M, 3), F[3]; rtol=0.05)
        end
    end

    @testset "Praat's frame grid" begin
        sr = 16000
        x = vowel(sr, 120, 1.0, vowels[1], B)
        r = formants_praat(x, sr)
        # 5 formants: order 10, up to 5 per frame, frames every window_length / 4
        @test size(r.frequency) == size(r.bandwidth) == (5, length(r.time))
        @test all(isapprox.(diff(r.time), 0.025 / 4))
        @test all(f -> isnan(f) || 50 ≤ f ≤ 5450, r.frequency)
        # ascending in every frame
        @test all(k -> issorted(filter(!isnan, r.frequency[:, k])), axes(r.frequency, 2))
        # half-integer number of formants: order 9, up to 5 per frame
        @test size(formants_praat(x, sr; max_number_of_formants=4.5).frequency, 1) == 5
        @test size(formants_praat(x, sr; max_number_of_formants=4).frequency, 1) == 4
        # the AudioFile methods
        @test formants_praat(AudioFile(x, sr)).frequency == r.frequency
    end

    @testset "voiced frames, edge cases and argument checks" begin
        sr = 16000
        v = vowel(sr, 120, 0.4, vowels[1], B)
        x = vcat(zeros(Float32, sr ÷ 2), v)
        p = Pitch(x, sr, Shs)
        M = formants_praat(x, p)
        @test all(isnan, M[:, .!p.voiced])
        @test any(!isnan, M[:, p.voiced])
        @test count(!isnan, formants_praat(x, p; voiced_only=false)) ≥ count(!isnan, M)
        # silence: no formants
        s = zeros(Float32, sr ÷ 2)
        @test all(isnan, formants_praat(s, Pitch(s, sr, Shs); voiced_only=false))
        @test_throws ArgumentError formants_praat(v, sr; max_number_of_formants=0.2)
        @test_throws ArgumentError formants_praat(v, sr; window_length=0)
        @test_throws ArgumentError formants_praat(Float32[], sr)
        @test_throws ArgumentError formants_praat(v, Pitch(v, sr, Shs); nformants=0)
    end
end
