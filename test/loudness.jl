# Praat's excitation pattern and loudness (excitation_praat, loudness_praat, Loudness) and
# Praat's bark scale. Bit-exact agreement with JuliaPraat was checked when porting; these
# tests pin the definitions.
using Test, AudioTools, Statistics
using AudioTools: excitation_praat, loudness_praat

@testset "Praat loudness" begin
    sr = 16000
    t = (0:sr-1) ./ sr
    tone(A, f=1000) = A .* sin.(2π .* f .* t)

    @testset "PraatBark" begin
        @test AudioTools.warp(PraatBark, 650.0) ≈ 7asinh(1)
        @test all(f -> AudioTools.unwarp(PraatBark, AudioTools.warp(PraatBark, f)) ≈ f,
            (50.0, 1000.0, 8000.0))
        # the excitation pattern ends at 25.6 bark, about 12.6 kHz
        @test AudioTools.unwarp(PraatBark, 25.6) ≈ 650sinh(25.6 / 7)
    end

    @testset "excitation of the whole sound" begin
        e = excitation_praat(tone(0.1), sr)
        @test length(e.excitation) == 256 == length(e.bark)
        @test e.bark[1] ≈ 0.05 && e.dbark == 0.1
        # the peak sits at the place of 1 kHz
        @test isapprox(e.bark[argmax(e.excitation)], AudioTools.warp(PraatBark, 1000.0);
            atol=0.3)
        @test length(excitation_praat(tone(0.1), sr; frequency_resolution=0.5).bark) == 51
        # silence: 0 phon everywhere, 25.6 / 16 sones
        z = excitation_praat(zeros(sr), sr)
        @test all(iszero, z.excitation)
        @test loudness_praat(z) ≈ 1.6
        @test_throws ArgumentError excitation_praat(Float64[], sr)
        @test_throws ArgumentError excitation_praat(tone(0.1), sr; frequency_resolution=0)
        @test_throws ArgumentError excitation_praat([0.0, NaN], sr)
    end

    @testset "loudness grows with level" begin
        l = [loudness_praat(tone(A), sr) for A in (0.02, 0.2)]
        # +20 dB: about four times as loud (Stevens: doubling per 10 dB)
        @test 3 < l[2] / l[1] < 5.5
        @test loudness_praat(AudioFile(Float32.(tone(0.2)), sr)) ≈ l[2] rtol=1e-5
    end

    @testset "Loudness per frame" begin
        x = tone(0.2)
        st = Stft(x, sr; winsize=512, winstep=256)
        l = Loudness(st)
        @test length(get_data(l)) == size(get_spec(st), 1)
        # a steady tone is steady
        v = get_data(l)[3:end-2]
        @test maximum(v) - minimum(v) < 0.01 * median(v)
        # LinSpec doubles the bins, Loudness undoes it
        @test get_data(Loudness(LinSpec(st; freqrange=(0, 8000)))) ≈ get_data(l) rtol=1e-3
        # -20 dB: about a quarter
        q = median(get_data(Loudness(Stft(0.1 .* x, sr; winsize=512, winstep=256))))
        @test 3 < median(v) / q < 5.5
        @test all(≈(1.6), get_data(Loudness(Stft(zeros(sr), sr; winsize=512, winstep=256))))
        @test_throws ArgumentError Loudness(Stft(x, sr; winsize=512, winstep=256,
            spectrum=Magnitude))
        @test_throws ArgumentError Loudness(st; frequency_resolution=-1)
    end
end

@testset "Praat cochleagram" begin
    sr = 16000
    t = (0:sr-1) ./ sr
    x = vcat(0.2 .* sin.(2π .* 1000 .* t[1:sr÷2]), zeros(sr ÷ 2))   # tone, then silence
    st = Stft(x, sr; winsize=480, winstep=160)
    c = Cochleagram(st)
    nframes = size(get_spec(st), 1)
    @test size(get_spec(c)) == (256, nframes)
    @test size(get_data(c)) == (nframes, 256)
    @test AudioTools.get_bark(c)[1] ≈ 0.05 && length(get_freq(c)) == 256
    # without forward masking every frame is its excitation pattern: its loudness is the
    # Loudness descriptor
    c0 = Cochleagram(st; forward_masking_time=0)
    l = vec(0.1 .* sum(p -> exp2((p - 40) / 10), get_spec(c0); dims=1))
    @test l ≈ get_data(Loudness(st)) rtol=1e-6
    # forward masking: the excitation decays after the tone stops (0.5 s, frame 50)
    peak = argmax(get_spec(c)[:, 25])
    k = findfirst(>(0.5sr), 1 .+ (0:nframes-1) .* 160) + 3
    @test get_spec(c0)[peak, k] == 0 && get_spec(c)[peak, k] > 0
    @test get_spec(c)[peak, k+1] < get_spec(c)[peak, k]
    # steady part: masking scales by 1 - d and adds d times the previous, so it agrees
    @test get_spec(c)[peak, 25] ≈ get_spec(c0)[peak, 25] rtol=1e-3
    # sones and fewer bands
    cs = Cochleagram(st; unit=:sone, frequency_resolution=25.6 / 26)
    @test size(get_spec(cs), 1) == 26
    @test get_spec(cs) ≈ exp2.((get_spec(Cochleagram(st;
        frequency_resolution=25.6 / 26)) .- 40) ./ 10)
    @test size(get_data(Mfcc(cs; ncoeffs=13))) == (nframes, 13)
    @test_throws ArgumentError Cochleagram(st; unit=:db)
    @test_throws ArgumentError Cochleagram(st; forward_masking_time=-1)
    @test_throws ArgumentError Cochleagram(Stft(x, sr; winsize=480, winstep=160,
        spectrum=Magnitude))

    # as the band spectrogram of the features: nbands bands, cepstrum of the sones
    s = FeatureSetup(sr; use_spectrogram=true, spectrogram=Cochleagram, nbands=26,
        ncoeffs=13, winsize=1024, winstep=512, use_spectrals=false, use_pitch=false,
        use_statistics=false)
    f = spectral_features(AudioFile(Float32.(x), sr), s, [median])
    @test length(f) == 13 && all(isfinite, f)
end

@testset "spectral deltas" begin
    sr = 16000
    t = (0:sr-1) ./ sr
    # a tone whose level rises: loudness grows, so its delta is positive
    x = Float32.(range(0.01, 0.5; length=sr) .* sin.(2π * 1000 .* t))
    kw = (; use_spectrogram=false, use_pitch=false, use_statistics=false,
        spectrals=[Centroid, Loudness], winsize=1024, winstep=512)
    fs = FeatureSetup(sr; kw..., delta_spectrals=[Loudness], spectral_deltas=2)
    @test get_spectral_names(fs) == ["centroid", "loudness", "dloudness", "ddloudness"]
    f = spectral_features(AudioFile(x, sr), fs, [median])
    @test length(f) == 4 && all(isfinite, f)
    @test f[3] > 0
    # the descriptors themselves are unchanged
    @test f[1:2] == spectral_features(AudioFile(x, sr), FeatureSetup(sr; kw...), [median])
    # no deltas by default, or with order 0
    @test get_spectral_names(FeatureSetup(sr; kw...)) == ["centroid", "loudness"]
    @test get_spectral_names(FeatureSetup(sr; kw..., delta_spectrals=[Loudness],
        spectral_deltas=0)) == ["centroid", "loudness"]
    @test_throws ArgumentError FeatureSetup(sr; kw..., delta_spectrals=[Flux])
    @test_throws ArgumentError FeatureSetup(sr; kw..., delta_spectrals=[Loudness, Loudness])
    @test_throws ArgumentError FeatureSetup(sr; kw..., delta_spectrals=[Loudness],
        spectral_deltas=-1)
    @test_throws ArgumentError FeatureSetup(sr; kw..., delta_spectrals=[Loudness],
        delta_length=4)
end
