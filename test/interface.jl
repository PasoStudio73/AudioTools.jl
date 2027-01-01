using Test
using AudioTools
const AT = AudioTools

# The internal interface of the spectra (src/stft/interface.jl): generic code gets the same
# answers from every type, whatever fields it stores them in.
@testset "interface" begin
    sr = 16000
    x = Float32.(sin.(2f0π .* 440 .* (0:sr-1) ./ sr))
    stft = Stft(x, sr; winsize=512, winstep=256)
    nframes, nbins = size(stft.spec)

    lin, mel, bark = LinSpec(stft), MelSpec(stft; nbands=26), BarkSpec(stft; nbands=26)
    erb, coch = ErbSpec(stft; nbands=26), Cochleagram(stft)
    mfcc, gtcc = Mfcc(mel; ncoeffs=13), Gtcc(erb; ncoeffs=13)
    energy, delta = Energy(mel), Delta(mfcc)
    centroid, loudness, lpc = Centroid(lin), Loudness(stft), Lpc(stft)
    spectra = (stft, lin, mel, bark, erb, coch, mfcc, gtcc, energy, delta, centroid,
        loudness, lpc)

    @testset "$(nameof(typeof(s)))" for s in spectra
        @test @inferred(AT.get_sr(s)) == sr
        @test AT.get_setup(s) isa AT.AbstractSetup{Float32}
        @test @inferred(AT.get_spec(s)) isa VecOrMat{Float32}
    end

    # one row per frame
    for s in (mel, bark, erb, coch, mfcc, gtcc, energy, delta, centroid, loudness, lpc)
        @test size(@inferred(AT.get_data(s)), 1) == nframes
    end

    # one frequency per bin or band
    for (s, n) in ((stft, nbins), (lin, nbins), (mel, 26), (bark, 26), (erb, 26))
        @test length(@inferred(AT.get_freq(s))) == n
    end

    # asked up the parent chain
    for s in (mel, bark, erb, coch, mfcc, gtcc, delta)
        @test AT.get_frontend(s) === stft
        @test AT.get_energy(s) == AT.get_energy(stft.frames)
        @test AT.get_spectrum(s) === Power
    end
    @test AT.get_spectrum(LinSpec(Stft(x, sr; spectrum=Magnitude))) === Magnitude

    # getters are internal
    @test !any(startswith("get_"), string.(names(AudioTools)))
end
