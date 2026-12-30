using Test
using AudioTools

sr = 16000
base_dir = joinpath(@__DIR__, "test_files")
file = "spectral_test.wav"

fs = FeatureSetup(sr)

audio = AudioTools.AudioFile(
    joinpath(base_dir, file);
    sr,
    resolution=Float32,
    norm=true
)

# same front end as spectral_features
stft = Stft(
    audio;
    winsize=get_winsize(fs),
    winstep=get_winstep(fs),
    nfft=get_nfft(fs)
)
mel = MelSpec(stft; nbands=get_nbands(fs), freqrange=get_freqrange(fs))

T = Float32
nbands = get_nbands(fs)
nframes = size(get_spec(mel), 2)
ncoeffs = 13

# reference pipeline, written out by hand: floor → log10 → orthonormal DCT-II → keep rows
rectified = log10.(max.(get_spec(mel), floatmin(T)))
ortho = AudioTools.dct(OrthoDct, T, nbands)
ref(first=0, n=ncoeffs) = ortho[first+1:first+n, :] * rectified

@testset "mfcc" begin
    @testset "struct and getters" begin
        m = Mfcc(mel; ncoeffs)
        @test m isa Mfcc{T,typeof(mel)}
        @test m isa AudioTools.AbstractCepstrum{T}
        @test eltype(m) == T
        @test size(get_spec(m)) == (ncoeffs, nframes)
        @test get_data(m) == permutedims(get_spec(m))        # frames x ncoeffs (MATLAB)
        @test get_sr(m) == sr
        @test AudioTools.get_parent(m) === mel
        @test get_setup(m) isa AudioTools.MfccSetup{T,Mlog,OrthoDct}
        @test get_ncoeffs(m) == ncoeffs
    end

    @testset "defaults" begin
        m = Mfcc(mel)
        s = get_setup(m)
        # ncoeffs = nbands ÷ 2, no energy row (see Energy)
        @test get_ncoeffs(s) == nbands ÷ 2
        @test get_ncoeffs(m) == nbands ÷ 2
        @test AudioTools.get_rect(s) === Mlog
        @test AudioTools.get_dct(s) === OrthoDct
        @test AudioTools.get_lifter(s) == 0
        @test AudioTools.get_lifter_offset(s) == 0
        @test AudioTools.get_first(s) == 0
        @test AudioTools.get_dither(s) == 0
        @test AudioTools.get_floor(s) == floatmin(T)
        @test AudioTools.get_top_db(s) == -Inf
    end

    @testset "matches the reference pipeline" begin
        c = get_spec(Mfcc(mel; ncoeffs))
        @test c ≈ ref()
        @test all(isfinite, c)
    end

    @testset "ncoeffs and first" begin
        for n in (1, 13, nbands)
            @test get_spec(Mfcc(mel; ncoeffs=n)) ≈ ref(0, n)
        end
        @test get_spec(Mfcc(mel; ncoeffs=12, first=1)) ≈ ref(1, 12)
        @test get_spec(Mfcc(mel; ncoeffs=1, first=nbands - 1)) ≈
            ref(nbands - 1, 1)
    end

    @testset "lifter" begin
        for (lift, offset, first) in ((22, 0, 0), (22, 1, 0), (22, 0, 1), (10, 2, 3))
            c = get_spec(Mfcc(mel; ncoeffs, first, lifter=lift, lifter_offset=offset))
            k = (first:first+ncoeffs-1) .+ offset
            w = @. 1 + lift / 2 * sin(T(π) * k / lift)
            @test c ≈ w .* ref(first)
        end
        # lifter=0 leaves the coefficients alone, and the offset is then ignored
        @test get_spec(Mfcc(mel; ncoeffs, lifter_offset=5)) ≈ ref()
    end

    @testset "no energy row" begin
        # energy is computed by `Energy`, the cepstrum holds DCT coefficients only
        m = Mfcc(mel; ncoeffs)
        @test get_ncoeffs(get_setup(m)) == get_ncoeffs(m) == ncoeffs
        @test_throws MethodError Mfcc(mel; energy_source=RawEnergy)
        @test_throws MethodError Mfcc(mel; energy_floor=T(1e6))
    end

    @testset "resolution" begin
        a64 = AudioTools.AudioFile(joinpath(base_dir, file); sr, resolution=Float64, norm=true)
        stft64 = Stft(a64; winsize=get_winsize(fs), winstep=get_winstep(fs), nfft=get_nfft(fs))
        mel64 = MelSpec(stft64; nbands, freqrange=get_freqrange(fs))
        m64 = Mfcc(mel64; ncoeffs)
        @test eltype(m64) == Float64
        @test get_spec(m64) isa Matrix{Float64}
        @test AudioTools.get_floor(get_setup(m64)) == floatmin(Float64)
        # some bands are exactly 0, and the default floor floatmin(T) differs per type,
        # so compare with the same explicit floor
        c64 = get_spec(Mfcc(mel64; ncoeffs, floor=1e-10))
        c32 = get_spec(Mfcc(mel; ncoeffs, floor=1f-10))
        @test c64 ≈ c32 rtol = 1e-4
    end

    @testset "other filterbanks" begin
        bark = BarkSpec(stft; nbands, freqrange=get_freqrange(fs))
        mb = Mfcc(bark; ncoeffs)
        @test mb isa Mfcc{T,typeof(bark)}
        @test size(get_spec(mb)) == (ncoeffs, nframes)
        @test all(isfinite, get_spec(mb))
        @test_throws ArgumentError Gtcc(mel)     # Gtcc only takes an ErbSpec
        @test_throws ArgumentError Gtcc(bark)
    end

    erb = ErbSpec(stft)
    @testset "gammatone filterbank" begin
        g = Gtcc(erb; ncoeffs)
        @test g isa Gtcc{T,typeof(erb)}
        @test AudioTools.get_parent(g) === erb
        nb_erb = size(get_spec(erb), 1)
        @test get_spec(g) ≈ AudioTools.dct(OrthoDct, T, nb_erb)[1:ncoeffs, :] *
                            log10.(max.(get_spec(erb), floatmin(T)))
        # Mfcc takes any band spectrogram
        @test Mfcc(erb; ncoeffs) isa Mfcc
    end

    @testset "invalid arguments" begin
        @test_throws ArgumentError Mfcc(mel; ncoeffs=0)
        @test_throws ArgumentError Mfcc(mel; ncoeffs=nbands + 1)
        @test_throws ArgumentError Mfcc(mel; first=-1)
        @test_throws ArgumentError Mfcc(mel; ncoeffs, first=nbands - ncoeffs + 1)
        @test_throws ArgumentError Mfcc(mel; lifter=-1)
        @test_throws TypeError Mfcc(mel; rect=log10)         # rect takes a rectifier type
        @test_throws TypeError Mfcc(mel; dct=:ortho)         # dct takes a DCT type
        @test_throws MethodError Mfcc(mel; energy=RawEnergy) # energy is not a keyword
    end

    @testset "show" begin
        for m in (Mfcc(mel; ncoeffs), Mfcc(mel; ncoeffs, lifter=22), Gtcc(erb; ncoeffs))
            s = sprint(show, m)
            @test occursin("$nframes frames", s)
            @test occursin("rect=Mlog", s)
            t = sprint(show, MIME("text/plain"), m)
            @test occursin("Rectification: Mlog", t)
            @test occursin("DCT:           OrthoDct", t)
            @test occursin("Lifter", t) == (AudioTools.get_lifter(get_setup(m)) > 0)
            @test !occursin("Energy", t)
        end
    end

    @testset "spectral_features runs with Mfcc options" begin
        setup = FeatureSetup(sr; ncoeffs, rect=Nlog, dct=HtkDct, lifter=22, first=1)
        @test_nowarn spectral_features(audio, setup)
    end
end
