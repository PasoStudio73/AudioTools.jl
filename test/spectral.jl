using Test
using AudioTools
using Statistics
const AT = AudioTools

# ---------------------------------------------------------------------------- #
#                        one value per frame, not per bin                      #
# ---------------------------------------------------------------------------- #
# Stft and LinSpec store frames × bins, the filterbank spectrograms bands × frames:
# a descriptor that reads one of them the wrong way round still returns numbers,
# one per bin instead of one per frame.

const SPECTRAL_DESCRIPTORS = (AT.Centroid, AT.Crest, AT.Decrease, AT.Entropy, AT.Flatness,
    AT.Flux, AT.Kurtosis, AT.Rolloff, AT.Skewness, AT.Slope, AT.Spread, AT.BandwidthSpec)

spectral_sr = 16000
# a tone that changes every 0.25 s, so that every frame has its own spectrum
spectral_x = [sin(2π * 300 * (1 + 4i ÷ spectral_sr) * i / spectral_sr) + 0.1sin(0.7i^1.1)
    for i in 1:spectral_sr]
spectral_stft = AT.Stft(spectral_x, spectral_sr; winsize=512, winstep=256, nfft=512)
spectral_lin = AT.LinSpec(spectral_stft; freqrange=(0, 4000))
nframes, nbins = size(AT.get_spec(spectral_lin))

@testset "Descriptors: one value per frame" begin
    @test nframes != nbins    # otherwise the lengths below tell nothing
    bands = (nbands=26, freqrange=(0, 8000))
    spectrograms = (spectral_stft, spectral_lin, AT.MelSpec(spectral_stft; bands...),
        AT.BarkSpec(spectral_stft; bands...), AT.ErbSpec(spectral_stft; bands...))
    for s in spectrograms, D in SPECTRAL_DESCRIPTORS
        v = AT.get_data(D(s))
        @testset "$(nameof(D)) of $(nameof(typeof(s)))" begin
            @test length(v) == nframes
            @test all(isfinite, v)
        end
    end
end

# ---------------------------------------------------------------------------- #
#                              gammatone filterbank                            #
# ---------------------------------------------------------------------------- #
@testset "Gammatone filterbank" begin
    fb = AT.gammatone_fbank(spectral_sr; nfft=4096, nbands=20, freqrange=(200, 6000),
        norm=AT.NoNorm)
    cf = AT.get_freq(fb)
    grid = (0:2048) .* (spectral_sr / 4096)
    # centres from low to high, equally spaced in ERB number (Glasberg and Moore)
    @test cf[1] ≈ 200 && cf[end] ≈ 6000
    steps = diff(21.4 .* log10.(1 .+ 0.00437 .* cf))
    @test all(isapprox.(steps, mean(steps); rtol=1e-3))
    # 4th order gammatone, twice its magnitude (one-sided spectrum):
    # 2 (1 + ((f - cf) / b)²)^-2 with b = 1.019 ERB, within two ERB of the centre
    for (k, c) in enumerate(cf)
        erb = 24.7 + c / 9.26449
        near = findall(f -> abs(f - c) ≤ 2erb, grid)
        expected = @. 2 * (1 + ((grid[near] - c) / (1.019 * erb))^2)^-2
        @test maximum(abs.(AT.get_data(fb)[k, near] .- expected)) < 0.1
    end

    # without window normalisation, the filterbank applied to every frame
    e = AT.ErbSpec(spectral_stft; nbands=26, win_norm=false)
    w = AT.get_data(AT.GammatoneFilterBank(spectral_stft; nbands=26))
    @test AT.get_spec(e) ≈ w * permutedims(AT.get_spec(spectral_stft))
end

# ---------------------------------------------------------------------------- #
#                            values from the definitions                       #
# ---------------------------------------------------------------------------- #
@testset "Descriptors: values of every frame" begin
    S, f = AT.get_spec(spectral_lin), AT.get_freq(spectral_lin)
    centroid = [sum(f .* s) / sum(s) for s in eachrow(S)]
    spread = [sqrt(sum((f .- c) .^ 2 .* s) / sum(s)) for (s, c) in zip(eachrow(S), centroid)]
    flux = [k == 1 ? 0.0 : sqrt(sum(abs2, S[k, :] .- S[k-1, :])) for k in 1:nframes]

    @test AT.get_data(AT.Centroid(spectral_lin)) ≈ centroid
    @test AT.get_data(AT.Spread(spectral_lin)) ≈ spread
    @test AT.get_data(AT.BandwidthSpec(spectral_lin)) ≈ spread
    @test AT.get_data(AT.Crest(spectral_lin)) ≈ [maximum(s) / mean(s) for s in eachrow(S)]
    @test AT.get_data(AT.Flux(spectral_lin)) ≈ flux
end
