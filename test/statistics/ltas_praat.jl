# Praat's long-term average spectrum (ltas_praat and its queries). Bit-exact agreement
# with JuliaPraat was checked when porting; these tests pin the definitions.
using Test, AudioTools, Statistics, Random
using AudioTools: get_voice_quality_names

@testset "Praat LTAS" begin
    sr = 16000
    t = (0:sr-1) ./ sr
    # Parseval: the band densities (dB/Hz re 2e-5 Pa) integrate to the mean square
    power(l) = sum(v -> 4e-10 * 10^(v / 10) * l.bandwidth, l.ltas)

    @testset "band grid" begin
        l = ltas_praat(sin.(2π * 440 .* t), sr)
        @test l.fmax == 8000 && l.bandwidth == 100
        @test length(l.ltas) == 80 == length(l.frequency)
        @test l.frequency[1] == 50 && l.frequency[end] == 7950
        @test length(ltas_praat(t, sr; bandwidth=333).ltas) == ceil(Int, 8000 / 333)
        # the bands must be wider than the bins, sr / nextpow(2, n)
        @test_throws ArgumentError ltas_praat(t[1:100], sr)
        @test_throws ArgumentError ltas_praat(t, sr; bandwidth=0)
        @test_throws ArgumentError ltas_praat(Float64[], sr)
        # silence: -300 dB, plus (as in Praat) the duration correction
        @test all(v -> -301 < v < -299, ltas_praat(zeros(sr), sr).ltas)
    end

    @testset "energy and level" begin
        for A in (1.0, 0.1)
            x = A .* sin.(2π * 440 .* t)
            l = ltas_praat(x, sr)
            @test isapprox(power(l), A^2 / 2; rtol=1e-6)
            @test argmax(l.ltas) == 5                     # 400-500 Hz
            @test ltas_max_praat(l) == maximum(l.ltas)
            # mean over the whole spectrum (energy) is the mean density
            @test isapprox(ltas_mean_praat(l), 10log10(A^2 / 2 / 4e-10 / 8000); atol=1e-6)
        end
        # the densities do not depend on the duration
        x = sin.(2π * 440 .* t)
        a = ltas_praat(x, sr).ltas[5]
        b = ltas_praat(repeat(x, 3), sr).ltas[5]
        @test isapprox(a, b; atol=0.1)
    end

    @testset "slope and Hammarberg" begin
        # white noise is flat
        n = randn(MersenneTwister(1), 4sr)
        ln = ltas_praat(n, sr)
        @test abs(ltas_slope_praat(ln)) < 0.5
        @test abs(ltas_slope_praat(ln; averaging=:db)) < 0.5
        @test abs(ltas_slope_praat(ln; averaging=:sones)) < 0.5
        # a component 20 dB weaker above 1 kHz: slope about -20 dB, Hammarberg 20 dB
        x = sin.(2π * 450 .* t) .+ 0.1 .* sin.(2π * 2450 .* t)
        l = ltas_praat(x, sr)
        @test isapprox(ltas_max_praat(l, 0, 2000) - ltas_max_praat(l, 2000, 5000), 20;
            atol=0.5)
        # mean densities: 0.005 over the 3 kHz of the high band, 0.5 over the 1 kHz of the low
        @test isapprox(ltas_slope_praat(l, 0, 1000, 1000, 4000), 10log10((0.005 / 3000) / (0.5 / 1000));
            atol=0.5)
        @test isnan(ltas_mean_praat(l, 9000, 10000))
        @test isnan(ltas_max_praat(l, 7990, 7995))
        @test_throws ArgumentError ltas_mean_praat(l; averaging=:foo)
    end
end

@testset "LTAS regression slope and voice-quality profile" begin
    # a straight line of 3 dB/kHz
    frequency = collect(50.0:100.0:7950.0)
    l = (; fmax=8000.0, bandwidth=100.0, frequency, ltas=3 .* frequency ./ 1000 .- 20)
    @test ltas_regression_slope_praat(l, 0, 500) ≈ 3
    @test ltas_regression_slope_praat(l, 500, 1500) ≈ 3
    @test isnan(ltas_regression_slope_praat(l, 7960, 8000))

    # white noise: flat profile, alpha ratio = the ratio of the band widths
    sr = 16000
    n = Float32.(0.1 .* randn(MersenneTwister(2), 2sr))
    fs = FeatureSetup(sr; use_spectrogram=false, use_spectrals=false, use_pitch=false,
        use_statistics=true, winsize=1024, winstep=512, pitchrange=(75, 500))
    names = get_voice_quality_names(fs)
    @test names[end-7:end] == ["alpha_ratio", "ltas_slope_0_500", "ltas_slope_500_1500",
        "ltas_0_500", "ltas_500_1000", "ltas_1000_2000", "ltas_2000_4000", "ltas_4000_8000"]
    f = spectral_features(AudioFile(n, sr), fs, [median])
    @test length(f) == length(names)
    v = Dict(zip(names, f))
    @test isapprox(v["alpha_ratio"], 10log10(950 / 4000); atol=0.5)
    @test all(abs(v["ltas_$(lo)_$(hi)"]) < 1 for (lo, hi) in AudioTools.LTAS_BANDS[2:end])
    @test abs(v["ltas_slope_500_1500"]) < 3
    # at 8 kHz the 4-8 kHz band lies above the Nyquist frequency: not measured
    n8 = n[1:2:end]
    g = Dict(zip(names, spectral_features(AudioFile(n8, 8000),
        FeatureSetup(8000; use_spectrogram=false, use_spectrals=false, use_pitch=false,
            use_statistics=true, winsize=512, winstep=256, pitchrange=(75, 500)),
        [median])))
    @test g["ltas_4000_8000"] == -1 && g["ltas_2000_4000"] != -1
end

@testset "LTAS regression slopes from 100 Hz bands" begin
    sr = 16000
    fs = FeatureSetup(sr; use_spectrogram=false, use_spectrals=false, use_pitch=false,
        use_statistics=true, winsize=1024, winstep=512, pitchrange=(75, 500))
    names = get_voice_quality_names(fs)
    # noise falling 6 dB per octave above 0.25 kHz (one-pole lowpass at 250 Hz)
    e = randn(MersenneTwister(4), 4sr)
    x = similar(e)
    b = exp(-2π * 250 / sr)
    x[1] = e[1]
    for i in 2:length(x)
        x[i] = b * x[i-1] + (1 - b) * e[i]
    end
    x = Float32.(x ./ maximum(abs, x) .* 0.5)
    v = Dict(zip(names, spectral_features(AudioFile(x, sr), fs, [median])))
    # the fit of the same line: 20 log10 of |H| = 1 / sqrt(1 + (f / 250)²)
    f = collect(550.0:100.0:1450.0)
    y = -10 .* log10.(1 .+ (f ./ 250) .^ 2)
    slope = sum((f ./ 1000 .- mean(f) / 1000) .* (y .- mean(y))) /
        sum(abs2, f ./ 1000 .- mean(f) / 1000)
    @test isapprox(v["ltas_slope_500_1500"], slope; atol=1.5)
    @test v["ltas_slope_0_500"] < 0
    # 100 Hz bands need more than 10 ms (160 samples at 16 kHz)
    fs128 = FeatureSetup(sr; use_spectrogram=false, use_spectrals=false, use_pitch=false,
        use_statistics=true, winsize=128, winstep=64, pitchrange=(75, 500))
    w = Dict(zip(names, spectral_features(AudioFile(x[1:160], sr), fs128, [median])))
    @test w["ltas_slope_0_500"] == -1 && w["ltas_slope_500_1500"] == -1
end
