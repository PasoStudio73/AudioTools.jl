using Test, AudioTools, Statistics, Random
include("synth.jl")

@testset "Cepstral peak prominence" begin
    sr = 16000
    rng = Xoshiro(7)
    t = (0:2sr-1) ./ sr
    tone = Float32.(sum(sin.(2π .* (150k) .* t .+ k) ./ k for k in 1:20))
    noise = randn(rng, Float32, 2sr)

    @testset "voiced vs noise" begin
        cv, cn = cpp(tone, sr), cpp(noise, sr)
        @test cv isa Vector{Float32} && cn isa Vector{Float32}
        @test median(cv) > median(cn) + 10
        # CPP falls as noise is added
        P = mean(abs2, tone)
        prev = Inf
        for snr in (30, 10, 0, -10)
            x = tone .+ Float32(sqrt(P / 10^(snr / 10))) .* noise
            c = median(cpp(x, sr))
            @test c < prev
            prev = c
        end
    end

    @testset "spectrogram, Stft and signal agree" begin
        s = Stft(tone, sr; type=Hanning, winsize=960, winstep=160, nfft=1024)
        c = cpp(s)
        @test c == cpp(get_spec(s), sr)
        @test c ≈ cpp(tone, sr; winsize=960, winstep=160)
        @test c ≈ cpp(AudioFile(tone, sr); winsize=960, winstep=160)
        # magnitude spectrogram: squared before use
        sm = Stft(tone, sr; type=Hanning, winsize=960, winstep=160, nfft=1024,
            spectrum=magnitude)
        @test cpp(sm) ≈ c
        # Float64 spectrogram keeps its type
        @test cpp(Float64.(get_spec(s)), sr) isa Vector{Float64}
    end

    @testset "silence" begin
        spec = zeros(Float32, 5, 513)
        @test all(iszero, cpp(spec, sr))
        @test isempty(cpp(zeros(Float32, 0, 513), sr))
        @test isempty(cpp(Float32[], sr))
    end

    @testset "parameters" begin
        s = Stft(tone .+ 0.3f0 .* noise, sr; type=Hanning, winsize=960, winstep=160,
            nfft=1024)
        c = cpp(s)
        # smoothing in quefrency (CPPS) spreads, so lowers, the cepstral peak
        cs = cpp(s; time_smoothing=3, quefrency_smoothing=9)
        @test length(cs) == length(c)
        @test median(cs) < median(c)
        # time smoothing averages neighbouring frames: identical frames are unchanged,
        # a single frame between silent ones is diluted
        same = repeat(get_spec(s)[10:10, :], 5)
        @test cpp(same, sr; time_smoothing=5) ≈ cpp(same, sr)
        lone = [zeros(Float32, 2, 513); get_spec(s)[10:10, :]; zeros(Float32, 2, 513)]
        @test cpp(lone, sr; time_smoothing=3)[3] < cpp(lone, sr)[3]
        # a pitch range that excludes the true period loses the peak
        @test median(cpp(s; pitchrange=(400, 700))) < median(c) - 5
        # regression over a different quefrency range moves the trend line
        @test cpp(s; regression_range=(0.002, 0.02)) != c
        @test cpp(s; dynamic_range=60) != c
        @test_throws ArgumentError cpp(s; pitchrange=(300, 100))
        @test_throws ArgumentError cpp(s; time_smoothing=2)
        @test_throws ArgumentError cpp(s; quefrency_smoothing=0)
        @test_throws ArgumentError cpp(s; regression_range=(0.01, 0.001))
        @test_throws ArgumentError cpp(s; dynamic_range=0)
        @test_throws ArgumentError cpp(get_spec(s), sr; nfft=2048)
        # the pitch range needs quefrencies inside the spectrum
        @test_throws ArgumentError cpp(get_spec(Stft(tone, sr; winsize=64, nfft=64)), sr;
            pitchrange=(60, 200))
    end

    @testset "on the frames of a pitch track" begin
        y = synth_voice(sr, 130, 1.5)
        y[8001:16000] .= 0
        p = PitchTrack(y, sr, Rapt; pitchrange=(60, 400))
        c = cpp(y, p)
        @test c isa Vector{Float32} && length(c) == length(p)
        @test all(isnan, c[.!get_voiced(p)])
        @test all(isfinite, c[get_voiced(p)])
        @test median(c[get_voiced(p)]) > 20
        call = cpp(y, p; voiced_only=false)
        @test all(isfinite, call)
        @test call[get_voiced(p)] ≈ c[get_voiced(p)]
        @test all(isnan, cpp(zeros(Float32, sr), PitchTrack(zeros(Float32, sr), sr, Rapt)))
        @test_throws ArgumentError cpp(y, p; winsize=512, nfft=256)
    end
end
