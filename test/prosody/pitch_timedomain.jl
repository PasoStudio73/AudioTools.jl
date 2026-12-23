# Time-domain pitch estimators ported from Audio911: Yin, Ncf.
isdefined(@__MODULE__, :check_track) || include("pitch_common.jl")

const TIME_ALGOS = (Yin, Ncf)

@testset "time-domain pitch estimators" begin
    sr = 16000

    @testset "harmonic tones" begin
        for f0 in (98.0, 196.0, 330.0)
            x = harmonic_tone(f0, sr, 1.0)
            inner = inner_frames(length(x), 512, 1024)
            for A in TIME_ALGOS
                p = PitchTrack(x, sr, A; pitchrange=(50, 500), winsize=1024, winstep=512)
                check_track(p, PITCH_SETUPS[A])
                @test all(p.voiced[inner])
                @test all(semitones.(p.f0[p.voiced], f0) .< 0.1)
                @test all(p.voicing[inner] .> 0.85)
            end
        end
    end

    @testset "harmonic sweep" begin
        # 110 → 220 Hz in two seconds, four harmonics (as Audio911's audioFlux tone)
        t = (0:2sr-1) ./ sr
        phase = 2π * 110 * 2 / log(2) .* (2 .^ (t ./ 2) .- 1)
        x = sum(sin.(k .* phase) ./ k for k in 1:4)
        winstep, window = 256, 1024
        truth = 110 .* 2 .^ (((0:((length(x) - 1) ÷ winstep)) .* winstep ./ sr) ./ 2)
        inner = inner_frames(length(x), winstep, window)
        for A in (TIME_ALGOS..., SpecPeak)
            p = PitchTrack(x, sr, A; pitchrange=(50, 500), winstep, winsize=window)
            ok = count(semitones.(p.f0[inner], truth[inner]) .< 0.5)
            @test ok / length(inner) ≥ 0.95
        end
    end

    @testset "silence and noise" begin
        tone = harmonic_tone(150.0, sr, 0.5)
        x = Float32.(vcat(tone, zeros(sr ÷ 2), tone))
        winstep, window = 160, 1024
        centres = 1 .+ (0:((length(x) - 1) ÷ winstep)) .* winstep
        silent = findall(c -> c - window ÷ 2 > length(tone) &&
                              c + window ÷ 2 < length(tone) + sr ÷ 2, centres)
        tonal = findall(c -> (window ÷ 2 < c < length(tone) - window ÷ 2) ||
                             (c > length(tone) + sr ÷ 2 + window ÷ 2 &&
                              c < length(x) - window ÷ 2), centres)
        for A in TIME_ALGOS
            p = PitchTrack(x, sr, A; winstep, winsize=window)
            @test p isa PitchTrack{Float32}
            check_track(p, PITCH_SETUPS[A])
            @test !any(p.voiced[silent])
            @test all(isnan, p.f0[silent]) && all(iszero, p.voicing[silent])
            @test all(p.voiced[tonal])
            @test all(semitones.(p.f0[tonal], 150) .< 0.1)
        end
        noise = lcg_noise(sr)
        # YIN: no dip of the normalised difference below 0.1 in white noise
        p = PitchTrack(noise, sr, Yin)
        @test !any(p.voiced)
        @test all(p.voicing .< 0.5)
        # NCF: Audio911's default threshold (0) accepts noise, a higher one rejects it
        p = PitchTrack(noise, sr, Ncf)
        @test all(p.voicing .< 0.5)
        @test !any(PitchTrack(noise, sr, Ncf; threshold=0.5).voiced)
        # a stricter YIN threshold only removes voiced frames
        a = PitchTrack(x, sr, Yin; threshold=0.1)
        b = PitchTrack(x, sr, Yin; threshold=0.01)
        @test all(a.voiced .| .!b.voiced)
    end

    @testset "empty input" begin
        for A in TIME_ALGOS
            p = PitchTrack(Float64[], sr, A)
            @test length(p) == 0 && p isa PitchTrack{Float64}
        end
    end

    @testset "argument checks" begin
        x = harmonic_tone(200.0, sr, 0.1)
        for A in TIME_ALGOS
            @test_throws ArgumentError PitchTrack(x, sr, A; pitchrange=(400, 200))
            @test_throws ArgumentError PitchTrack(x, sr, A; pitchrange=(50, sr ÷ 2))
            @test_throws ArgumentError PitchTrack(x, sr, A; winstep=0)
            @test_throws ArgumentError PitchTrack(x, sr, A; winsize=100)
            @test_throws ArgumentError PitchTrack(x, sr, A; threshold=1)
        end
        # YIN compares lags up to sr/fmin over the frame: needs two periods
        @test_throws ArgumentError PitchTrack(x, sr, Yin; pitchrange=(50, 400), winsize=600)
        @test PitchTrack(x, sr, Ncf; pitchrange=(50, 400), winsize=600) isa PitchTrack
        @test_throws ArgumentError PitchTrack(x, sr, Yin; threshold=0)
        # the default window grows with the period of fmin
        @test PitchTrack(x, sr, Yin; pitchrange=(20, 400)).setup.winsize ≥ 2 * sr ÷ 20
    end

    @testset "show" begin
        x = harmonic_tone(200.0, sr, 0.2)
        for A in TIME_ALGOS
            p = PitchTrack(Float32.(x), sr, A)
            name = string(nameof(PITCH_SETUPS[A]))
            @test startswith(sprint(show, p.setup), name * "{Float32}(sr=16000 Hz")
            @test occursin("Threshold:", sprint(show, MIME("text/plain"), p.setup))
        end
        @test occursin("voiced", sprint(show, PitchTrack(x, sr, Yin)))
    end

    @testset "type stability" begin
        x32 = Float32.(harmonic_tone(220.0, sr, 0.25))
        for A in TIME_ALGOS, x in (x32, Float64.(x32))
            @test (@inferred PitchTrack(x, sr, A)) isa PitchTrack{eltype(x)}
            @test (@inferred AT._calc_pitch(A, x, sr; pitchrange=(60, 400), threshold=0.2)) isa
                PitchTrack{eltype(x)}
        end
        # per-frame kernels
        T = Float32
        frame = x32[1:1024]
        kmin, kmax = AT._lag_range(sr, (50, 400), 513)
        d, cmnd = zeros(T, kmax + 1), zeros(T, kmax + 1)
        @test (@inferred AT._yin_frame(d, cmnd, frame, kmin, kmax, sr, T(0.1))) isa
            Tuple{T,T}
        @test (@inferred AT._parabolic_peak(cmnd, 10)) isa T
        @test (@inferred AT._energy_floor(x32, 1024)) isa T
    end
end
