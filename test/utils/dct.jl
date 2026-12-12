using Test
using AudioTools

eye(n) = [Float64(i == j) for i in 1:n, j in 1:n]

# naive DCT-II, 0-based in the formula: X[k] = Σₙ x[n] cos(π k (n + 0.5) / N)
naive_dct(x) = [sum(x[n+1] * cos(π * k * (n + 0.5) / length(x)) for n in 0:length(x)-1)
                for k in 0:length(x)-1]

@testset "dct" begin
    @testset "$D, $F, nbands=$nb" for 
        D in (OrthoDct, HtkDct, PlainDct),
        F in (Float32, Float64),
        nb in (1, 13, 26, 40)

        m = AudioTools.dct(D, F, nb)
        @test m isa Matrix{F}
        @test size(m) == (nb, nb)
        @test all(isfinite, m)
    end

    @testset "PlainDct is the unscaled DCT-II" begin
        x = randn(26)
        @test AudioTools.dct(PlainDct, Float64, 26) * x ≈ naive_dct(x)
    end

    @testset "OrthoDct" begin
        for nb in (13, 26, 40)
            m = AudioTools.dct(OrthoDct, Float64, nb)
            p = AudioTools.dct(PlainDct, Float64, nb)
            # orthonormal: D * D' == I, so it preserves the norm and D' inverts it
            @test m * m' ≈ eye(nb)
            @test m' * m ≈ eye(nb)
            # row 0 scaled by sqrt(1/nb), the others by sqrt(2/nb)
            @test m[1, :] ≈ sqrt(1 / nb) .* p[1, :]
            @test m[2:end, :] ≈ sqrt(2 / nb) .* p[2:end, :]
        end
    end

    @testset "HtkDct" begin
        for nb in (13, 26, 40)
            h = AudioTools.dct(HtkDct, Float64, nb)
            o = AudioTools.dct(OrthoDct, Float64, nb)
            # only row 0 differs from OrthoDct: sqrt(2/nb) instead of sqrt(1/nb)
            @test h[2:end, :] == o[2:end, :]
            @test all(≈(sqrt(2 / nb)), h[1, :])
            @test h[1, :] ≈ sqrt(2) .* o[1, :]
        end
    end

    @testset "Float32 matches Float64" begin
        for D in (OrthoDct, HtkDct, PlainDct)
            @test AudioTools.dct(D, Float32, 26) ≈ AudioTools.dct(D, Float64, 26)
        end
    end

    # ------------------------------------------------------------------------------------ #
    #                                 through Mfcc                                         #
    # ------------------------------------------------------------------------------------ #
    sr = 16000
    audio = AudioTools.AudioFile(
        joinpath(@__DIR__, "test_files", "spectral_test.wav");
        sr,
        resolution=Float32,
        norm=true
    )
    mel = MelSpec(Stft(audio; winsize=512, winstep=256, nfft=512); nbands=26)
    ncoeffs = 13

    mfcc(; kw...) = get_spec(Mfcc(mel; ncoeffs, energy_mode=NoEnergy, kw...))

    @testset "Mfcc default is OrthoDct" begin
        @test mfcc() == mfcc(; dct=OrthoDct)
        @test AudioTools.get_dct(get_setup(Mfcc(mel; ncoeffs))) === OrthoDct
    end

    @testset "Mfcc matches D * rectified bands" begin
        rectified = log10.(max.(get_spec(mel), floatmin(Float32)))
        for D in (OrthoDct, HtkDct, PlainDct)
            ref = AudioTools.dct(D, Float32, 26)[1:ncoeffs, :] * rectified
            @test mfcc(; dct=D) ≈ ref
        end
    end

    @testset "Mfcc with HtkDct: only C0 changes" begin
        o, h = mfcc(; dct=OrthoDct), mfcc(; dct=HtkDct)
        @test h[2:end, :] ≈ o[2:end, :]
        @test h[1, :] ≈ sqrt(2f0) .* o[1, :]
    end

    @testset "first skips rows of the DCT" begin
        full = get_spec(Mfcc(mel; ncoeffs=14, energy_mode=NoEnergy, dct=HtkDct))
        @test mfcc(; dct=HtkDct, first=1) ≈ full[2:end, :]
    end

    @testset "setup records dct" begin
        for D in (OrthoDct, HtkDct, PlainDct)
            @test AudioTools.get_dct(get_setup(Mfcc(mel; ncoeffs, dct=D))) === D
        end
    end

    @testset "exports" begin
        for name in (:OrthoDct, :HtkDct, :PlainDct)
            @test name in names(AudioTools)
        end
        for name in (:dct, :dct_ortho, :dct_htk, :dct_plain)
            @test !(name in names(AudioTools))
        end
    end
end
