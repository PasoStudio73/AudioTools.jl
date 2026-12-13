using Test
using AudioTools

sr = 16000
base_dir = joinpath(@__DIR__, "..", "test_files")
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
logfloor(e) = T[log(max(v, eps(T))) for v in e]

raw_log_e = logfloor(AudioTools.get_energy(stft))
spec_le   = logfloor(vec(sum(get_spec(stft), dims=2)))
nframes   = length(raw_log_e)

@testset "energy" begin
    @testset "energy_vec" begin
        @test AudioTools.energy_vec(RawEnergy, mel) ≈ AudioTools.get_energy(stft)
        @test length(AudioTools.energy_vec(RawEnergy, mel)) == nframes
        @test AudioTools.energy_vec(SpecEnergy, mel) ≈ vec(sum(get_spec(stft), dims=2))
    end

    for (src, log_e) in ((RawEnergy, raw_log_e), (SpecEnergy, spec_le))
        @testset "$src" begin
            for s in (stft, mel)       # same energy from the Stft or a spectrogram on it
                e = @inferred Energy(s; source=src)
                @test e isa Energy{T,typeof(s)}
                @test get_data(e) isa Vector{T}
                @test length(e) == nframes
                @test get_data(e) ≈ log_e
                @test AudioTools.get_parent(e) === s
            end
        end
    end

    @testset "setup" begin
        e = Energy(mel; source=SpecEnergy)
        s = get_setup(e)
        @test s isa AudioTools.EnergySetup{T,SpecEnergy}
        @test AudioTools.get_energy_source(s) === SpecEnergy
        @test AudioTools.get_floor(s) == eps(T)
        @test get_sr(e) == sr
        @test AudioTools.get_energy_source(get_setup(Energy(stft))) === RawEnergy
    end

    @testset "floor" begin
        hi = T(1e6)    # above every frame energy: the log energy becomes constant
        e = Energy(stft; floor=hi)
        @test all(==(log(hi)), get_data(e))
        @test AudioTools.get_floor(get_setup(e)) == hi
    end

    @testset "mfcc has no energy row" begin
        @test size(get_spec(Mfcc(mel; ncoeffs=13)), 1) == 13
        @test_throws MethodError Mfcc(mel; energy_source=RawEnergy)
    end

    @testset "show" begin
        e = Energy(mel)
        @test occursin("Energy", sprint(show, e))
        @test occursin("RawEnergy", sprint(show, MIME"text/plain"(), e))
    end

    @testset "exports" begin
        for name in (:Energy, :RawEnergy, :SpecEnergy)
            @test name in names(AudioTools)
        end
    end

    @testset "spectral_features" begin
        @test_nowarn spectral_features(audio, fs)
    end
end
