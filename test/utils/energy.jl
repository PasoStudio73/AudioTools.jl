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

ncoeffs = 13
T = Float32
logfloor(e) = T[log(max(v, eps(T))) for v in e]

# reference: cepstrum with no energy term (ncoeffs × nframes)
base = get_spec(Mfcc(mel; ncoeffs, energy_mode=NoEnergy))
nframes = size(base, 2)

raw_log_e  = logfloor(AudioTools.get_energy(stft))
spec_le = logfloor(vec(sum(get_spec(stft), dims=2)))

@testset "energy" begin
    @testset "NoEnergy" begin
        @test size(base) == (ncoeffs, nframes)
        @test all(isfinite, base)
    end

    @testset "energy_vec" begin
        @test AudioTools.energy_vec(RawEnergy, mel) ≈ AudioTools.get_energy(stft)
        @test length(AudioTools.energy_vec(RawEnergy, mel)) == nframes
        @test AudioTools.energy_vec(SpecEnergy, mel) ≈ vec(sum(get_spec(stft), dims=2))
    end

    for (src, log_e) in ((RawEnergy, raw_log_e), (SpecEnergy, spec_le))
        @testset "$src" begin
            @testset "Append" begin
                c = get_spec(Mfcc(mel; ncoeffs, energy_source=src, energy_mode=Append))
                @test size(c) == (ncoeffs + 1, nframes)
                @test c[1:ncoeffs, :] ≈ base
                @test c[end, :] ≈ log_e
            end

            @testset "Prepend" begin
                c = get_spec(Mfcc(mel; ncoeffs, energy_source=src, energy_mode=Prepend))
                @test size(c) == (ncoeffs + 1, nframes)
                @test c[1, :] ≈ log_e
                @test c[2:end, :] ≈ base
            end

            @testset "Replace" begin
                c = get_spec(Mfcc(mel; ncoeffs, energy_source=src, energy_mode=Replace))
                @test c isa AbstractMatrix
                @test size(c) == (ncoeffs, nframes)
                @test c[1, :] ≈ log_e
                @test c[2:end, :] ≈ base[2:end, :]
            end
        end
    end

    @testset "setup records energy" begin
        m = Mfcc(mel; ncoeffs, energy_source=SpecEnergy, energy_mode=Prepend)
        @test AudioTools.get_energy_source(get_setup(m)) == SpecEnergy
        @test get_energy_mode(get_setup(m)) == Prepend
    end

    @testset "exports" begin
        for name in (:RawEnergy, :SpecEnergy, :NoEnergy, :Replace, :Append, :Prepend)
            @test name in names(AudioTools)
        end
    end

    @testset "spectral_features" begin
        @test_nowarn spectral_features(audio, fs)
    end
end
