using Test, AudioTools, Statistics, Random
include("synth.jl")

@testset "Voice quality summary" begin
    sr = 16000

    @testset "names" begin
        @test VOICE_QUALITY_NAMES == ["median_jitter", "iqr_jitter", "median_shimmer",
            "iqr_shimmer", "median_hnr", "iqr_hnr", "median_cpp", "iqr_cpp"]
        @test voice_quality_names() == VOICE_QUALITY_NAMES
        @test voice_quality_names(; jitter=(:local, :rap), shimmer=[:apq11]) ==
            ["median_jitter", "iqr_jitter", "median_jitter_rap", "iqr_jitter_rap",
             "median_shimmer_apq11", "iqr_shimmer_apq11", "median_hnr", "iqr_hnr",
             "median_cpp", "iqr_cpp"]
        @test_throws ArgumentError voice_quality_names(; jitter=:apq3)
        @test_throws ArgumentError voice_quality_names(; shimmer=:ppq5)
    end

    # two voiced stretches with different jitter and shimmer
    a = synth_voice(sr, 120, 1.0; jit=0.01, shim=0.05, rng=Xoshiro(1))
    b = synth_voice(sr, 140, 1.0; jit=0.02, shim=0.10, rng=Xoshiro(2))
    y = [a; zeros(Float32, sr ÷ 2); b]
    p = PitchTrack(y, sr, Rapt; pitchrange=(60, 400))

    @testset "summary of the per-stretch measures" begin
        v = voice_quality(y, p)
        @test v isa Vector{Float64} && length(v) == 8
        j, s = jitter(y, p), shimmer(y, p)
        @test length(j) == length(s) == 2
        @test v[1] ≈ median(j) && v[2] ≈ quantile(j, 0.75) - quantile(j, 0.25)
        @test v[3] ≈ median(s) && v[4] ≈ quantile(s, 0.75) - quantile(s, 0.25)
        h = filter(isfinite, hnr(y, p))
        @test v[5] ≈ median(h)
        c = filter(isfinite, cpp(y, p))
        @test v[7] ≈ median(c)
        @test v[8] ≈ quantile(c, 0.75) - quantile(c, 0.25)
        @test voice_quality(AudioFile(y, sr), p) == v
    end

    @testset "kinds and parameters" begin
        v = voice_quality(y, p; jitter=(:local, :ppq5), shimmer=(:db, :apq3))
        @test length(v) == length(voice_quality_names(; jitter=(:local, :ppq5),
            shimmer=(:db, :apq3))) == 12
        @test v[3] ≈ median(jitter(y, p; kind=:ppq5))
        @test v[5] ≈ median(shimmer(y, p; kind=:db))
        # with a precomputed spectrogram, cpp is taken on its rows
        spec = get_spec(Stft(y, sr; type=Hanning, winsize=960, winstep=160, nfft=1024))
        vs = voice_quality(y, p, spec)
        c = cpp(spec, sr; pitchrange=(60, 400))
        @test vs[1:6] == voice_quality(y, p)[1:6]
        @test vs[7] ≈ median(c)
        # cpp parameters are passed on
        vq = voice_quality(y, p, spec; cpp_kwargs=(; quefrency_smoothing=9))
        @test vq[7] ≈ median(cpp(spec, sr; pitchrange=(60, 400), quefrency_smoothing=9))
        # a large min_pairs leaves every stretch out
        @test voice_quality(y, p; min_pairs=10^6)[1:4] == fill(-1.0, 4)
        @test voice_quality(y, p; min_pairs=10^6, not_measured=-9)[1:4] == fill(-9.0, 4)
    end

    @testset "type stability" begin
        m = period_marks(y, p)
        @test @inferred(period_marks(y, p)) isa Vector{PeriodMarks}
        @test @inferred(jitter(m; kind=:rap)) isa Vector{Float64}
        @test @inferred(jitter(y, p)) isa Vector{Float64}
        @test @inferred(shimmer(y, p; kind=:apq5)) isa Vector{Float64}
        @test @inferred(cpp(y, p)) isa Vector{Float32}
        @test @inferred(cpp(y, sr)) isa Vector{Float32}
        @test @inferred(voice_quality(y, p)) isa Vector{Float64}
    end

    @testset "not-measured sentinels" begin
        x = zeros(Float32, sr)
        px = PitchTrack(x, sr, Rapt)
        @test voice_quality(x, px) == [-1, -1, -1, -1, -50, -1, 0, -1]
        @test voice_quality(x, px; hnr_not_measured=-100, cpp_not_measured=-2,
            not_measured=NaN)[[5, 7]] == [-100, -2]
        # too few periods: jitter and shimmer are not measured, the rest is
        short = synth_voice(sr, 120, 1.0)
        short[[1:7000; 7400:sr]] .= 0
        ps = PitchTrack(short, sr, Rapt; pitchrange=(60, 400))
        vs = voice_quality(short, ps)
        @test vs[1:4] == fill(-1.0, 4)
        @test all(isfinite, vs)
        # an empty spectrogram has no cpp frame
        @test voice_quality(y, p, zeros(Float32, 0, 513))[7:8] == [0.0, -1.0]
    end
end
