# Spectral pitch estimators ported from Audio911 (audioFlux PitchHPS, PitchLHS,
# PitchPEF, PitchSTFT): Hps, Lhs, Pef, SpecPeak.
isdefined(@__MODULE__, :check_track) || include("pitch_common.jl")

const SPECTRAL_ALGOS = (Pef, Hps, Lhs, Shs, Spinet, SpecPeak)

@testset "spectral pitch estimators" begin
    sr = 16000

    @testset "harmonic tones" begin
        for f0 in (98.0, 196.0, 330.0)
            x = harmonic_tone(f0, sr, 1.0)
            inner = inner_frames(length(x), 512, 1024)
            for A in SPECTRAL_ALGOS
                p = PitchTrack(x, sr, A; pitchrange=(50, 500), winsize=1024, winstep=512)
                check_track(p, PITCH_SETUPS[A])
                @test all(p.voiced[inner])
                # PEF's log grid biases it by up to ~0.4 semitones (the edge frames,
                # half zero padding, see an abrupt onset and are not checked)
                @test all(semitones.(p.f0[inner], f0) .< 0.5)
            end
        end
    end

    @testset "missing fundamental" begin
        x = sum(sin.(2π * k * 150 .* ((0:sr-1) ./ sr)) for k in 2:6)
        inner = inner_frames(length(x), 1024, 2048)
        for A in SPECTRAL_ALGOS
            p = PitchTrack(x, sr, A; pitchrange=(80, 400), winsize=2048, winstep=1024)
            @test all(p.voiced[inner])
            @test all(semitones.(p.f0[inner], 150) .< 0.5)
        end
    end

    @testset "options and element types" begin
        t = (0:sr-1) ./ sr
        x32 = Float32.(sin.(2π * 220 .* t))
        h32 = Float32.(sum(sin.(2π * k * 220 .* t) ./ k for k in 1:4))
        for A in SPECTRAL_ALGOS
            p = PitchTrack(h32, sr, A; winsize=1024, winstep=512)
            @test p isa PitchTrack{Float32}
            @test eltype(p.f0) == eltype(p.voicing) == Float32
            check_track(p, PITCH_SETUPS[A])
            p64 = PitchTrack(Float64.(h32), sr, A; winsize=1024, winstep=512)
            @test p64 isa PitchTrack{Float64}
        end
        inner = inner_frames(length(h32), 512, 1024)
        p = PitchTrack(h32, sr, Hps; harmonics=3, wintype=Hanning, winsize=1024, winstep=512)
        @test all(isapprox.(p.f0[inner], 220; atol=2))
        @test p.setup.harmonics == 3 && p.setup.wintype === Hanning
        # PEF with custom filter parameters on a pure tone (estimator only)
        p = PitchTrack(x32, sr, Pef; alpha=5, beta=0.6, gamma=1.6, winsize=1024,
            winstep=512, voicing_thresh=0)
        @test all(isapprox.(p.f0[inner], 220; rtol=0.03))
        # a silent signal has no peaks
        p = PitchTrack(zeros(1024), sr, SpecPeak)
        @test !any(p.voiced) && all(isnan, p.f0) && all(iszero, p.voicing)
        # the voicing threshold only gates the decision, not the estimate
        for A in SPECTRAL_ALGOS
            lo = PitchTrack(h32, sr, A; voicing_thresh=0)
            hi = PitchTrack(h32, sr, A; voicing_thresh=1)
            @test all(lo.voiced) && !any(hi.voiced .& (hi.voicing .< 1))
            @test lo.voicing == hi.voicing
        end
    end

    @testset "silence and noise are unvoiced" begin
        tone = harmonic_tone(200.0, sr, 0.5)
        x = vcat(tone, zeros(sr ÷ 2), tone)
        winstep, window = 160, 1024
        centres = 1 .+ (0:((length(x) - 1) ÷ winstep)) .* winstep
        silent = findall(c -> c - window ÷ 2 > length(tone) &&
                              c + window ÷ 2 < length(tone) + sr ÷ 2, centres)
        tonal = findall(c -> (window ÷ 2 < c < length(tone) - window ÷ 2) ||
                             (c > length(tone) + sr ÷ 2 + window ÷ 2 &&
                              c < length(x) - window ÷ 2), centres)
        @test !isempty(silent) && !isempty(tonal)
        for A in SPECTRAL_ALGOS
            p = PitchTrack(x, sr, A; winstep, winsize=window)
            check_track(p, PITCH_SETUPS[A])
            @test !any(p.voiced[silent])
            @test all(isnan, p.f0[silent]) && all(iszero, p.voicing[silent])
            @test all(p.voiced[tonal])
            @test all(semitones.(p.f0[tonal], 200) .< 0.5)
        end
        # all-zero input: every frame silent
        for A in SPECTRAL_ALGOS
            p = PitchTrack(zeros(Float32, 4000), sr, A)
            @test !any(p.voiced) && all(iszero, p.voicing)
        end
        # white noise: PEF rejects (almost) every frame
        p = PitchTrack(lcg_noise(sr), sr, Pef)
        @test count(p.voiced) ≤ 0.1 * length(p)
        # white noise: the SHS period correlation rejects (almost) every frame
        for A in (Shs, Spinet)
            p = PitchTrack(lcg_noise(sr), sr, A)
            @test count(p.voiced) ≤ 0.1 * length(p)
        end
    end

    @testset "empty input" begin
        for A in SPECTRAL_ALGOS
            p = PitchTrack(Float32[], sr, A)
            @test length(p) == 0 && p isa PitchTrack{Float32}
        end
    end

    @testset "argument checks" begin
        x = harmonic_tone(200.0, sr, 0.1)
        for A in SPECTRAL_ALGOS
            @test_throws ArgumentError PitchTrack(x, sr, A; pitchrange=(400, 200))
            @test_throws ArgumentError PitchTrack(x, sr, A; pitchrange=(50, sr ÷ 2))
            @test_throws ArgumentError PitchTrack(x, sr, A; winstep=0)
            @test_throws ArgumentError PitchTrack(x, sr, A; voicing_thresh=1.5)
            @test_throws TypeError PitchTrack(x, sr, A; wintype=sin)
        end
        @test_throws ArgumentError PitchTrack(x, sr, Hps; harmonics=0)
        @test_throws ArgumentError PitchTrack(x, sr, Lhs; harmonics=0)
        @test_throws ArgumentError PitchTrack(x, sr, Pef; gamma=1)
        @test_throws ArgumentError PitchTrack(x, sr, Pef; pitchrange=(5, 400))
        @test_throws ArgumentError PitchTrack(x, sr, Shs; harmonics=0)
        @test_throws ArgumentError PitchTrack(x, sr, Shs; compression=0)
        @test_throws ArgumentError PitchTrack(x, sr, Shs; points_per_octave=0)
        @test_throws ArgumentError PitchTrack(x, sr, Shs; cutoff=300)
        @test_throws ArgumentError PitchTrack(x, sr, Spinet; nfilters=1)
        @test_throws ArgumentError PitchTrack(x, sr, Spinet; filter_range=(500, 400))
        @test_throws ArgumentError PitchTrack(x, sr, Spinet; filter_range=(450, 5000))
        @test_throws ArgumentError PitchTrack(x, sr, Spinet; points_per_octave=0)
        @test_throws ArgumentError PitchTrack(x, sr, SpecPeak; tolerance=0)
        @test_throws ArgumentError PitchTrack(x, sr, SpecPeak; peak_db=0)
    end

    @testset "helpers" begin
        @test AT._round_pow2(16000) == 16384
        @test AT._round_pow2(44100) == 32768
        @test AT._round_pow2(1024) == 1024
        @test AT._bin_range((50, 400), 16000, 16384) == 52:409
        @test AT._fold_bin(0, 16) == 1
        @test AT._fold_bin(8, 16) == 9
        @test AT._fold_bin(9, 16) == 8
        @test AT._harmonic_count(5, 16000, 400) == 5
        @test AT._harmonic_count(50, 16000, 400) == 39
    end

    @testset "show" begin
        x = harmonic_tone(200.0, sr, 0.2)
        for A in SPECTRAL_ALGOS
            p = PitchTrack(x, sr, A)
            name = string(nameof(PITCH_SETUPS[A]))
            @test startswith(sprint(show, p.setup), name * "{Float64}(sr=16000 Hz")
            @test startswith(sprint(show, MIME("text/plain"), p.setup), name * "{Float64}\n")
            @test occursin("Threshold:", sprint(show, MIME("text/plain"), p.setup))
        end
    end

    @testset "type stability" begin
        x32 = Float32.(harmonic_tone(220.0, sr, 0.25))
        for A in SPECTRAL_ALGOS, x in (x32, Float64.(x32))
            @test (@inferred PitchTrack(x, sr, A)) isa PitchTrack{eltype(x)}
            @test (@inferred AT._calc_pitch(A, x, sr; pitchrange=(60, 300))) isa
                PitchTrack{eltype(x)}
        end
        @test (@inferred AT._calc_pitch(Hps, x32, sr; harmonics=3, wintype=Hanning)) isa
            PitchTrack{Float32}
    end
end
