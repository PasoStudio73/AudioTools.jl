using Test, AudioTools, Statistics, Random

@testset "Voice dynamics" begin
    sr = 16000
    # Something like speech: syllables of a harmonic sound that goes through the timbres of
    # different vowels, `rate` per second. Same seed, same sounds, whatever the rate.
    function babble(rate, dur; f0=t -> 120.0, seed=1)
        rng = Xoshiro(seed)
        n = round(Int, dur * sr)
        vowels = [(300, 2300), (700, 1200), (350, 800), (500, 1800), (650, 1700)]
        order = rand(rng, 1:5, ceil(Int, dur * rate) + 2)
        phase, x = 0.0, zeros(n)
        for i in 1:n
            t = i / sr
            phase += f0(t) / sr
            pos = t * rate
            k, w = floor(Int, pos) + 1, pos - floor(pos)
            f1, f2 = (1 - w) .* vowels[order[k]] .+ w .* vowels[order[k+1]]
            env = 0.15 + 0.85 * sin(π * w)^2
            for h in 1:25
                f = h * f0(t)
                a = 1 / (1 + ((f - f1) / 100)^2) + 0.5 / (1 + ((f - f2) / 150)^2) + 0.01
                x[i] += env * a * sin(2π * h * phase)
            end
        end
        return x ./ maximum(abs, x) .+ 1e-4 .* randn(rng, n)
    end
    fine(x) = Stft(x, sr; winsize=400, winstep=160, nfft=512)
    track(x) = Pitch(x, sr, Rapt; pitchrange=(60, 450))

    @testset "a faster voice changes faster" begin
        change = [spectral_change(fine(babble(r, 3.0))) for r in (3, 4, 5, 6)]
        @test issorted(change) && change[4] > 1.4change[1]
        change = [intensity_change(track(babble(r, 3.0))) for r in (3, 4, 5, 6)]
        @test issorted(change) && change[4] > 1.4change[1]
    end

    @testset "a sound that does not change" begin
        t = (0:2sr-1) ./ sr
        tone = sum(sin.(2π * 125k .* t) ./ k for k in 1:20)
        @test spectral_change(fine(tone)) < 1
        # only the ripple of frames that do not hold whole periods
        @test intensity_change(track(tone)) < 10
        @test intensity_change(track(babble(4, 3.0))) > 50
    end

    @testset "the level does not matter" begin
        x = babble(4, 2.0)
        @test spectral_change(fine(0.01x)) ≈ spectral_change(fine(x)) rtol = 1e-6
        @test intensity_change(track(0.01x)) ≈ intensity_change(track(x)) rtol = 1e-3
        a, b = voice_dynamics(x, sr), voice_dynamics(0.01x, sr)
        @test collect(a) ≈ collect(b) rtol = 1e-2
    end

    @testset "silence, and signals too short" begin
        @test spectral_change(fine(zeros(sr))) == 0
        @test intensity_change(track(zeros(sr))) == 0
        for x in (zeros(2sr), Float64[], babble(4, 0.05))
            d = voice_dynamics(x, sr)
            @test keys(d) == VOICE_DYNAMICS && all(iszero, d)
        end
        @test_throws ArgumentError intensity_change(track(babble(4, 1.0)); span=0)
        # frames 32 ms apart cannot be compared 40 ms apart
        @test_throws ArgumentError spectral_change(Stft(babble(4, 1.0), sr; winsize=1024, winstep=512))
    end

    @testset "the window of a service" begin
        steady = voice_dynamics(babble(4, 2.0), sr)
        @test steady isa NamedTuple{VOICE_DYNAMICS,NTuple{6,Float64}}
        @test steady.pitch_jumps == 0
        # 5 semitones up and down every 0.4 s
        jumpy = voice_dynamics(babble(4, 2.0; f0=t -> 120 * 2^(5 * isodd(floor(Int, t / 0.4)) / 12)), sr)
        @test jumpy.pitch_jumps ≥ 1
        @test jumpy.pitch_range > 3 > steady.pitch_range
        @test jumpy.pitch_speed > 2steady.pitch_speed
        # breath in the voice: a lower cepstral peak
        noisy = voice_dynamics(babble(4, 2.0) .+ 0.1 .* randn(Xoshiro(2), 2sr), sr)
        @test noisy.cpp < steady.cpp - 2
        # the same in single precision, and from a file
        single = voice_dynamics(Float32.(babble(4, 2.0)), sr)
        @test eltype(values(single)) == Float32
        @test collect(single) ≈ collect(steady) rtol = 0.05
        x = babble(4, 2.0)
        @test voice_dynamics(AudioFile(x, sr)) == voice_dynamics(x, sr)
    end
end
