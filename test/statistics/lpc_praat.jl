# Praat's linear prediction (lpc_praat, lpc_residual_praat) and the Lpc front end. Bit-exact
# agreement with JuliaPraat (all four methods, gains, residual) was checked when porting;
# these tests pin the behaviour on known all-pole processes.
using Test, AudioTools, Statistics, Random
using AudioTools: get_data, get_spec, get_lpc_names

# x[n] = 1.5 x[n-1] - 0.8 x[n-2] + e[n]: A(z) = 1 - 1.5 z⁻¹ + 0.8 z⁻²
function ar2(n; rng=MersenneTwister(3))
    e = randn(rng, n)
    x = zeros(n)
    for i in 3:n
        x[i] = 1.5x[i-1] - 0.8x[i-2] + e[i]
    end
    return x, e
end

@testset "Praat LPC" begin
    sr = 16000
    x, e = ar2(sr)

    @testset "all-pole process, every method" begin
        for method in (:autocorrelation, :covariance, :burg, :marple)
            l = lpc_praat(x, sr; method, order=2, pre_emphasis_from=Inf)
            a = median(reduce(hcat, l.coefficients); dims=2)
            @test isapprox(vec(a), [-1.5, 0.8]; atol=0.05)
            @test all(>(0), l.gain)
        end
        # a higher order adds (near) zero coefficients
        l = lpc_praat(x, sr; order=6, pre_emphasis_from=Inf)
        @test all(c -> length(c) == 6, l.coefficients)
        @test all(abs.(median(reduce(hcat, l.coefficients); dims=2)[3:6]) .< 0.05)
    end

    @testset "frames, residual, silence" begin
        l = lpc_praat(x, sr)
        # frames of 2 window lengths every time step, centred in the sound
        @test length(l.time) == floor(Int, (1.0 - 0.05) / 0.005) + 1
        @test all(isapprox.(diff(l.time), 0.005))
        @test isapprox(l.time[1] + l.time[end], 1.0; atol=1e-12)
        @test all(c -> length(c) == 16, l.coefficients)
        # the residual of the process is its innovation (inside the analysed frames)
        l2 = lpc_praat(x, sr; order=2, pre_emphasis_from=Inf)
        r = lpc_residual_praat(l2, x)
        inside = 1000:sr-1000
        @test isapprox(std(r[inside]), std(e[inside]); rtol=0.05)
        @test r[1] == 0                     # before the first frame
        # silence: no coefficients, zero gain
        z = lpc_praat(zeros(sr), sr)
        @test all(isempty, z.coefficients) && all(iszero, z.gain)
    end

    @testset "errors" begin
        @test_throws ArgumentError lpc_praat(x, sr; method=:foo)
        @test_throws ArgumentError lpc_praat(x[1:700], sr)          # < 50 ms
        @test_throws ArgumentError lpc_praat(x, 1000; order=60)     # 50 samples window
        @test_throws ArgumentError lpc_praat(x, sr; time_step=0)
        @test_throws ArgumentError lpc_praat([0.0, NaN], sr)
    end
end

@testset "Lpc front end" begin
    sr = 16000
    x, _ = ar2(sr)
    frames = AudioTools.Frames(x, sr; winsize=1024, winstep=512, type=AudioTools.Rect)
    for method in (:autocorrelation, :covariance, :burg, :marple)
        l = Lpc(frames; order=2, method)
        @test size(get_data(l)) == (length(frames), 2)
        @test isapprox(vec(median(get_data(l); dims=1)), [-1.5, 0.8]; atol=0.05)
    end
    # the frames of an Stft, and their window
    st = Stft(x, sr; winsize=1024, winstep=512, nfft=1024)
    @test get_data(Lpc(st)) == get_data(Lpc(st.frames))
    @test size(get_data(Lpc(st; order=16))) == (size(get_spec(st), 1), 16)
    # silent frames: all coefficients 0
    s = Lpc(AudioTools.Frames(zeros(sr), sr; winsize=1024, winstep=512))
    @test all(iszero, get_data(s)) && all(iszero, s.gain)
    @test_throws ArgumentError Lpc(frames; order=1024)
    @test_throws ArgumentError Lpc(frames; method=:foo)

    # in the features: lpc_order columns per aggregation
    fs = FeatureSetup(sr; use_spectrogram=false, use_spectrals=false, use_pitch=false,
        use_lpc=true, lpc_order=10, winsize=1024, winstep=512)
    @test get_lpc_names(fs) == ["lpc$i" for i in 1:10]
    f = spectral_features(AudioFile(Float32.(x ./ maximum(abs, x)), sr), fs, [median, std])
    @test length(f) == 20 && all(isfinite, f)
    @test_throws ArgumentError FeatureSetup(sr; use_lpc=true, lpc_order=512, winsize=512)
    @test_throws ArgumentError FeatureSetup(sr; lpc_method=:foo)
end

@testset "lpcc" begin
    sr = 16000
    setup = AudioTools.LpcSetup{Float64}(Float64(sr), 1, :autocorrelation)
    # AR(1), A(z) = 1 - α z⁻¹: cₙ = αⁿ / n, also past the order
    α = 0.7
    l1 = AudioTools.Lpc{Float64,Nothing}(fill(-α, 1, 1), [1.0], nothing, setup)
    @test lpcc(l1; ncoeffs=6) ≈ [α^n / n for n in 1:6]'
    @test size(lpcc(l1)) == (1, 1)
    # the LPC of an AR(2) process: the cepstrum of 1 / A(z), by an inverse DFT of -log A
    x, _ = ar2(sr)
    l = Lpc(AudioTools.Frames(x, sr; winsize=1024, winstep=512); order=2)
    c = lpcc(l; ncoeffs=8)
    @test size(c) == (size(get_data(l), 1), 8)
    a = get_data(l)[1, :]
    ω = 2π .* (0:4095) ./ 4096
    logA = [log(1 + a[1] * cis(-w) + a[2] * cis(-2w)) for w in ω]
    @test c[1, :] ≈ [-real(sum(logA .* cis.(n .* ω))) / 4096 for n in 1:8]
    # silent frames stay at 0
    s = Lpc(AudioTools.Frames(zeros(sr), sr; winsize=1024, winstep=512))
    @test all(iszero, lpcc(s; ncoeffs=18))
    @test_throws ArgumentError lpcc(l; ncoeffs=0)

    # in the features: lpcc_ncoeffs columns per aggregation
    fs = FeatureSetup(sr; use_spectrogram=false, use_spectrals=false, use_pitch=false,
        use_lpc=true, lpc_order=10, lpc_cepstrum=true, lpcc_ncoeffs=15, winsize=1024,
        winstep=512)
    @test get_lpc_names(fs) == ["lpcc$i" for i in 1:15]
    f = spectral_features(AudioFile(Float32.(x ./ maximum(abs, x)), sr), fs, [median, std])
    @test length(f) == 30 && all(isfinite, f)
    fs0 = FeatureSetup(sr; use_lpc=true, lpc_order=10, lpc_cepstrum=true)
    @test get_lpc_names(fs0) == ["lpcc$i" for i in 1:10]
    @test_throws ArgumentError FeatureSetup(sr; lpcc_ncoeffs=-1)

    # their deltas: the delta blocks follow the coefficients
    fd = FeatureSetup(sr; use_spectrogram=false, use_spectrals=false, use_pitch=false,
        use_lpc=true, lpc_order=10, lpc_cepstrum=true, lpc_deltas=2, winsize=1024,
        winstep=512)
    @test get_lpc_names(fd) == vcat(["lpcc$i" for i in 1:10], ["dlpcc$i" for i in 1:10],
        ["ddlpcc$i" for i in 1:10])
    audio = AudioFile(Float32.(x ./ maximum(abs, x)), sr)
    g = spectral_features(audio, fd, [median])
    @test length(g) == 30 && all(isfinite, g)
    @test g[1:10] == spectral_features(audio, FeatureSetup(sr; use_spectrogram=false,
        use_spectrals=false, use_pitch=false, use_lpc=true, lpc_order=10, lpc_cepstrum=true,
        winsize=1024, winstep=512), [median])
    @test get_lpc_names(FeatureSetup(sr; lpc_deltas=1)) ==
        vcat(["lpc$i" for i in 1:12], ["dlpc$i" for i in 1:12])
    @test_throws ArgumentError FeatureSetup(sr; lpc_deltas=-1)
    @test_throws ArgumentError FeatureSetup(sr; lpc_deltas=1, delta_length=4)
end
