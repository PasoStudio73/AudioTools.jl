using Test, AudioTools, Statistics, Random

@testset "Voice quality" begin
    rng = Xoshiro(1)
    sr = 16000
    t = (0:2sr-1) ./ sr

    @testset "hnr tracks the SNR of a noisy harmonic tone" begin
        h = sum(sin.(2π .* (150k) .* t .+ k) ./ k for k in 1:6)
        P = mean(abs2, h)
        for snr in (20, 10, 0)
            x = Float32.(h .+ sqrt(P / 10^(snr / 10)) .* randn(rng, length(t)))
            p = PitchTrack(x, sr, Rapt; pitchrange=(60, 400))
            v = hnr(x, p)
            @test v isa Vector{Float32} && length(v) == length(p)
            @test all(isnan, v[.!get_voiced(p)])
            @test isapprox(median(filter(!isnan, v)), snr; atol=1.5)
        end
    end

    @testset "formants of a synthetic vowel" begin
        F, B = (700.0, 1220.0, 2600.0), (80.0, 90.0, 120.0)
        y = zeros(2sr)
        y[1:round(Int, sr / 120):end] .= 1
        for (f, bw) in zip(F, B)
            r, θ = exp(-π * bw / sr), 2π * f / sr
            y = AudioTools.DSP.filt([1.0], [1.0, -2r * cos(θ), r^2], y)
        end
        y = Float32.(y ./ maximum(abs, y) .+ 1e-3 .* randn(rng, length(y)))
        p = PitchTrack(y, sr, Rapt; pitchrange=(60, 300))
        fm = formants(y, p)
        @test fm isa Matrix{Float32} && size(fm) == (3, length(p))
        for j in 1:3
            @test isapprox(median(filter(!isnan, fm[j, :])), F[j]; rtol=0.05)
        end
        @test all(isnan, formants(y, p; voiced_only=true)[:, .!get_voiced(p)])
    end

    @testset "empty input" begin
        p = PitchTrack(Float32[], sr, Rapt)
        @test isempty(hnr(Float32[], p))
        @test size(formants(Float32[], p)) == (3, 0)
    end
end
