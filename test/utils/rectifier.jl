using Test
using AudioTools

const RECTIFIERS = (
    (Mlog, log10),
    (Nlog, log),
    (CubicRoot, cbrt),
    (Db, x -> 10 * log10(x)),
)

@testset "rectifier" begin
    @testset "scalar $R, $F" for (R, f) in RECTIFIERS, F in (Float32, Float64)
        for x in F[1e-6, 0.5, 1, 2, 1000]
            y = AudioTools.rectifier(R, x)
            @test y isa F
            @test y ≈ f(x)
        end
    end

    @testset "scaled form x * rect.(y)" begin
        y = rand(Float64, 4, 5) .+ 0.1
        @test AudioTools.mlog(2.0, y) ≈ 2 .* log10.(y)
        @test AudioTools.nlog(2.0, y) ≈ 2 .* log.(y)
        @test AudioTools.cubic_root(2.0, y) ≈ 2 .* cbrt.(y)
        @test AudioTools.db(2.0, y) ≈ 2 .* 10 .* log10.(y)
    end

    @testset "floor before rectify" begin
        # zeros must be floored, not sent to the log
        for (R, f) in RECTIFIERS, F in (Float32, Float64)
            fl = floatmin(F)
            y = AudioTools.rectifier(R, max(zero(F), fl))
            @test isfinite(y)
            @test y ≈ f(fl)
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

    @testset "Mfcc default is Mlog" begin
        @test mfcc() == mfcc(; rect=Mlog)
        @test AudioTools.get_rect(get_setup(Mfcc(mel; ncoeffs))) === Mlog
    end

    @testset "Mfcc matches D * rect(bands)" begin
        d = AudioTools.dct(OrthoDct, Float32, 26)[1:ncoeffs, :]
        bands = max.(get_spec(mel), floatmin(Float32))
        for (R, f) in RECTIFIERS
            @test mfcc(; rect=R) ≈ d * f.(bands)
        end
    end

    # the DCT is linear, so log-base changes scale the cepstrum
    @testset "log rectifiers are scaled copies" begin
        m = mfcc(; rect=Mlog)
        @test mfcc(; rect=Nlog) ≈ log(10f0) .* m
        @test mfcc(; rect=Db) ≈ 10 .* m
    end

    @testset "floor" begin
        # a floor above every band makes each frame constant: only C0 is non-zero
        hi = maximum(get_spec(mel)) * 2
        m = mfcc(; floor=hi)
        @test all(≈(log10(hi) * sqrt(26f0)), m[1, :])
        @test maximum(abs, m[2:end, :]) < 1f-3
        # dither only picks the default floor
        @test AudioTools.get_floor(get_setup(Mfcc(mel; ncoeffs))) == floatmin(Float32)
        @test AudioTools.get_floor(get_setup(Mfcc(mel; ncoeffs, dither=1))) == 1f-8
    end

    @testset "top_db" begin
        d = AudioTools.dct(OrthoDct, Float32, 26)[1:ncoeffs, :]
        r = 10 .* log10.(max.(get_spec(mel), floatmin(Float32)))
        clipped = max.(r, maximum(r) - 80)
        @test mfcc(; rect=Db, top_db=80) ≈ d * clipped
        @test mfcc(; rect=Db, top_db=-Inf) == mfcc(; rect=Db)
    end

    @testset "setup records rect" begin
        for (R, _) in RECTIFIERS
            @test AudioTools.get_rect(get_setup(Mfcc(mel; ncoeffs, rect=R))) === R
        end
    end

    @testset "exports" begin
        for name in (:Mlog, :Nlog, :CubicRoot, :Db)
            @test name in names(AudioTools)
        end
        for name in (:rectifier, :mlog, :nlog, :cubic_root, :db)
            @test !(name in names(AudioTools))
        end
    end
end
