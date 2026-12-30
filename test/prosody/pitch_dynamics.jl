using Test, AudioTools, Statistics, Random

@testset "Pitch dynamics" begin
    sr = 16000
    setup = Pitch(zeros(Float32, sr), sr, Rapt).setup    # a hop of 10 ms
    # a track with these f0 (Hz), one per frame, NaN where there is no voice
    track(f0) = Pitch(Float32.(f0), .!isnan.(f0), ones(Float32, length(f0)),
        ones(Float32, length(f0)), setup)
    st(hz) = 12 * log2(hz / 100)
    up(f0, semitones) = f0 * 2^(semitones / 12)
    gap(n) = fill(NaN, n)

    @testset "a steady or slowly moving voice does not jump" begin
        flat = track(fill(120.0, 200))
        @test all(semitones(flat) .≈ Float32(st(120)))
        @test isempty(pitch_jumps(flat))
        @test pitch_dynamics(flat) == (range=0.0f0, speed=0.0f0, jump_rate=0.0f0, jump_size=0.0f0)
        # a glide of 12 semitones in 1 s is wide and not sudden
        glide = track([up(120, 12i / 100) for i in 0:99])
        d = pitch_dynamics(glide)
        @test d.jump_rate == 0
        @test d.range ≈ 0.9 * 0.99 * 12 atol = 0.05
        @test d.speed ≈ 12 atol = 0.01
    end

    @testset "sudden changes: when, how large, which way" begin
        x = [fill(120.0, 50); fill(up(120, 5), 50); fill(120.0, 50)]
        j = pitch_jumps(track(x))
        @test first.(j) == [51, 101]
        @test last.(j) ≈ [5, -5] atol = 1e-3
        @test pitch_jumps(track(x); min_jump=6) == []
        d = pitch_dynamics(track(x))
        @test d.jump_rate ≈ 2 / 1.5
        @test d.jump_size ≈ 5 atol = 1e-3
        # the same movement of a voice twice as high measures the same
        @test collect(pitch_dynamics(track(2 .* x))) ≈ collect(d) atol = 1e-3
        # spread over 40 ms it is still sudden, over 400 ms it is not
        ramp(n) = [fill(120.0, 50); [up(120, 5i / n) for i in 1:n]; fill(up(120, 5), 50)]
        @test length(pitch_jumps(track(ramp(4)))) == 1
        @test isempty(pitch_jumps(track(ramp(40))))
    end

    @testset "octave errors of the tracker are not jumps" begin
        for wrong in (2, 1 / 2, 3, 1 / 3), n in (1, 5, 20, 60)
            f0 = fill(130.0, 200)
            f0[80:79+n] .*= wrong
            @test isempty(pitch_jumps(track(f0)))
            @test pitch_dynamics(track(f0)).range < 1e-3
        end
        # nor when the voice moves meanwhile, or after a gap
        f0 = [up(130, 3sin(i / 20)) for i in 1:200]
        clean = pitch_dynamics(track(f0))
        f0[60:90] ./= 2
        f0[120:125] .= NaN
        f0[126:150] .*= 2
        d = pitch_dynamics(track(f0))
        @test d.jump_rate == 0
        @test d.range ≈ clean.range atol = 0.1
        # a track that starts on the wrong octave keeps the right one
        f0 = fill(130.0, 200)
        f0[1:40] ./= 2
        @test all(semitones(track(f0)) .≈ Float32(st(130)))
        # a real jump next to an octave error is still found
        f0 = [fill(130.0, 60); fill(65.0, 20); fill(130.0, 20); fill(up(130, 5), 60)]
        j = pitch_jumps(track(f0))
        @test first.(j) == [101]
        @test last.(j) ≈ [5] atol = 1e-3
    end

    @testset "gaps of the voice are not jumps" begin
        for n in (1, 3, 10, 40)
            same = track([fill(130.0, 60); gap(n); fill(130.0, 60)])
            @test isempty(pitch_jumps(same))
            # whatever the pitch after the gap: nobody saw how it got there
            other = track([fill(130.0, 60); gap(n); fill(up(130, 5), 60)])
            @test isempty(pitch_jumps(other))
        end
        # a voice that breaks up all the time, as a hoarse one
        rng = Xoshiro(5)
        f0 = fill(110.0, 400)
        for t in rand(rng, 1:390, 40)
            f0[t:t+rand(rng, 0:6)] .= NaN
        end
        @test pitch_dynamics(track(f0)).jump_rate == 0
        # islands of a few frames are noise, not voice
        f0 = [fill(110.0, 60); gap(5); 300.0; 310.0; gap(5); fill(110.0, 60)]
        @test all(isnan, semitones(track(f0))[61:72])
    end

    @testset "from the sound, clean and hoarse" begin
        rng = Xoshiro(7)
        # a voice of 20 harmonics whose f0 follows `f0(t)`, with period jitter and noise
        function voice(f0; seconds=2.0, jitter=0.0, snr=Inf)
            n = round(Int, seconds * sr)
            phase, y, step, k = 0.0, zeros(n), 1.0, 0
            for i in 1:n
                f = f0(i / sr) * step
                phase += f / sr
                floor(Int, phase) > k && (k += 1; step = 1 + jitter * randn(rng))
                y[i] = sum(cos(2π * h * phase) / h for h in 1:20 if h * f < 7000)
            end
            snr < Inf && (y .+= sqrt(mean(abs2, y) / 10^(snr / 10)) .* randn(rng, n))
            return Float32.(y ./ maximum(abs, y))
        end
        hear(x) = pitch_dynamics(Pitch(x, sr, Rapt; pitchrange=(60, 450)))
        flat(t) = 115.0
        jumping(t) = up(115, isodd(floor(Int, t / 0.4)) ? 5 : 0)
        for (jitter, snr) in ((0.0, Inf), (0.02, 15), (0.03, 8))
            @test hear(voice(flat; jitter, snr)).jump_rate == 0
            d = hear(voice(jumping; jitter, snr))
            @test d.jump_rate ≥ 1.5         # 4 changes in 2 s
            @test d.jump_size ≈ 5 atol = 0.7
        end
    end

    @testset "nothing to measure, wrong arguments" begin
        none = (range=0.0f0, speed=0.0f0, jump_rate=0.0f0, jump_size=0.0f0)
        for x in (Float32[], zeros(Float32, sr))
            p = Pitch(x, sr, Rapt)
            @test pitch_dynamics(p) == none
            @test isempty(pitch_jumps(p)) && all(isnan, semitones(p))
        end
        p = track(fill(120.0, 20))
        @test_throws ArgumentError semitones(p; reference=0)
        @test_throws ArgumentError semitones(p; tolerance=7)
        @test_throws ArgumentError pitch_jumps(p; min_jump=0)
        @test_throws ArgumentError pitch_dynamics(p; span=0)
    end
end
