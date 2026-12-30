using Test
using AudioTools
const AT = AudioTools

using BenchmarkTools
using InteractiveUtils

test_files_dir() = joinpath(dirname(@__FILE__), "test_files")
test_file(filename) = joinpath(test_files_dir(), filename)

wav_file = test_file("test.wav")

audiofile = AT.AudioFile(wav_file; sr=8000, norm=false)
x32 = get_data(audiofile)
sr = get_sr(audiofile)

# reference STFT: materialise the windowed frames, zero-pad to nfft, plain rfft
function ref_stft(frames::AT.Frames{T}, nfft::Int, f) where {T}
    wf = AT.get_winframes(frames)                       # winsize × nframes
    pad = vcat(wf, zeros(T, nfft - size(wf, 1), size(wf, 2)))
    X = AT.plan_rfft(pad, 1) * pad                      # bins × nframes
    return permutedims(f.(X))                           # frames × bins
end

# ---------------------------------------------------------------------------------------- #
#                                      constructors                                        #
# ---------------------------------------------------------------------------------------- #
@testset "constructors" begin
    frames = AT.Frames(audiofile; winsize=512, winstep=256, type=Hamming)

    @test Stft(frames) isa Stft{Float32}
    @test Stft(audiofile) isa Stft{Float32}
    @test Stft(x32, sr) isa Stft{Float32}
    @test Stft(Float64.(x32), sr) isa Stft{Float64}

    # every framing keyword is accepted by the vector / audio wrappers
    @test_nowarn Stft(audiofile; winsize=1024, winstep=512, type=Povey, norm=true,
        periodic=false, center=true, pad_mode=:reflect, pad_end=true, preemph=0.97,
        dc_removal=true, nfft=2048, spectrum=Magnitude)
end

# ---------------------------------------------------------------------------------------- #
#                                     shape & values                                       #
# ---------------------------------------------------------------------------------------- #
@testset "shape" begin
    frames = AT.Frames(audiofile; winsize=512, winstep=256)
    for nfft in (512, 1024, 2048)
        s = Stft(frames; nfft)
        @test size(get_spec(s)) == (length(frames), nfft ÷ 2 + 1)   # frames × bins
        @test length(AT.get_freq(s)) == size(get_spec(s), 2)
    end
end

@testset "matches reference rfft" begin
    for (winsize, winstep, type) in (
        (256, 128, Hanning), (512, 256, Hamming), (400, 160, Povey)
    )
        frames = AT.Frames(audiofile; winsize, winstep, type)
        for nfft in (winsize, 2 * nextpow(2, winsize))
            sp = Stft(frames; nfft, spectrum=Power)
            sm = Stft(frames; nfft, spectrum=Magnitude)
            @test get_spec(sp) ≈ ref_stft(frames, nfft, abs2)
            @test get_spec(sm) ≈ ref_stft(frames, nfft, abs)
            @test get_spec(sm) .^ 2 ≈ get_spec(sp)
            @test all(≥(0), get_spec(sp))
        end
    end

    # Float64 path
    frames64 = AT.Frames(Float64.(x32), sr; winsize=512, winstep=256)
    @test get_spec(Stft(frames64)) ≈ ref_stft(frames64, 512, abs2)
end

@testset "pure tone peaks at its bin" begin
    fs, nfft, k = 8000, 512, 40                         # bin 40 → 625 Hz exactly
    t = (0:fs-1) ./ fs
    tone = Float32.(sin.(2π * (k * fs / nfft) .* t))
    s = Stft(tone, fs; winsize=nfft, winstep=nfft ÷ 2)
    @test all(argmax(r) == k + 1 for r in eachrow(get_spec(s)))
end

# ---------------------------------------------------------------------------------------- #
#                                    keyword forwarding                                    #
# ---------------------------------------------------------------------------------------- #
@testset "keyword forwarding" begin
    fkw = (winsize=1024, winstep=256, type=Hamming, center=true, preemph=0.97)
    skw = (nfft=2048, spectrum=Magnitude)

    s_wrap   = Stft(x32, sr; fkw..., skw...)
    s_manual = Stft(AT.Frames(x32, sr; fkw...); skw...)
    @test get_spec(s_wrap) == get_spec(s_manual)
    @test get_setup(AT.get_frames(s_wrap)) == get_setup(AT.get_frames(s_manual))

    @test get_spec(Stft(audiofile; fkw..., skw...)) == get_spec(s_wrap)

    # defaults are the Frames ones
    @test AT.get_winsize(Stft(x32, 8000)) == 256
    @test AT.get_winsize(Stft(Float32.(rand(32000)), 16000)) == 512

    # the splitter
    nt = (winsize=512, nfft=1024, type=Hanning, spectrum=Power)
    fr, st = @inferred AT._split_kwargs(AT.FRAMES_KWARGS, nt)
    @test fr == (winsize=512, type=Hanning)
    @test st == (nfft=1024, spectrum=Power)
    @test @inferred(AT._split_kwargs(AT.FRAMES_KWARGS, NamedTuple())) ==
        (NamedTuple(), NamedTuple())
    @test @allocated(AT._split_kwargs(AT.FRAMES_KWARGS, nt)) == 0
end

# ---------------------------------------------------------------------------------------- #
#                                         errors                                           #
# ---------------------------------------------------------------------------------------- #
@testset "errors" begin
    frames = AT.Frames(audiofile; winsize=512, winstep=256)
    @test_throws ArgumentError Stft(frames; nfft=128)
    @test_throws MethodError Stft(frames; spectrum=identity)
    @test_throws ArgumentError Stft(x32, sr; winsize=256, winstep=512)  # from Frames
    @test_throws MethodError Stft(x32, sr; winsze=512) # typo is rejected
    @test_throws MethodError Stft(frames; winsize=512) # framing kw on frames
end

@testset "nfft defaults to the window size" begin
    @test AT.get_nfft(Stft(x32, sr; winsize=256, winstep=128)) == 256
    @test AT.get_nfft(Stft(x32, sr; winsize=1024, winstep=512)) == 1024
end

# ---------------------------------------------------------------------------------------- #
#                                        accessors                                         #
# ---------------------------------------------------------------------------------------- #
@testset "accessors" begin
    frames = AT.Frames(audiofile; winsize=512, winstep=128, type=Hamming)
    s = Stft(frames; nfft=1024, spectrum=Magnitude)

    @test AT.get_sr(s) == sr
    @test AT.get_nfft(s) == 1024
    @test AT.get_spectrum(s) === Magnitude
    @test AT.get_winsize(s) == 512
    @test AT.get_winstep(s) == 128
    @test AT.get_overlap(s) == 384
    @test AT.get_offset(s) == 0
    @test AT.get_window(s) == AT.get_window(frames)
    @test AT.get_frames(s) === frames
    @test AT.get_energy(s) == AT.get_energy(frames)
    @test get_setup(s) isa AT.StftSetup{Float32}
    @test eltype(s) === Float32

    freq = AT.get_freq(s)
    @test first(freq) == 0
    @test step(freq) == Float32(sr / 1024)
    @test last(freq) ≈ sr / 2
    @test length(freq) == 513

    @test AT.get_offset(Stft(x32, sr; winsize=512, center=true)) == -256
end

@testset "spectrum functions" begin
    z = 3.0f0 + 4.0f0im
    @test AT.normalize(Power, z) === 25.0f0
    @test AT.normalize(Magnitude, z) === 5.0f0
end

@testset "show" begin
    s = Stft(AT.Frames(audiofile; winsize=512, winstep=256))
    nfr, nb = size(get_spec(s))
    @test sprint(show, s) ==
        "Stft{Float32}($nfr frames × $nb bins, sr=$sr Hz, spectrum=$Power)"
    txt = sprint(show, MIME"text/plain"(), s)
    @test occursin("Frames:        $nfr", txt)
    @test occursin("Bins:          $nb", txt)
end

# ---------------------------------------------------------------------------------------- #
#                                       allocations                                        #
# ---------------------------------------------------------------------------------------- #
@testset "allocations" begin
    frames = AT.Frames(audiofile; winsize=512, winstep=256)
    for nfft in (512, 2048)
        Stft(frames; nfft)                                  # compile
        bytes = @allocated Stft(frames; nfft)
        spec  = length(frames) * (nfft ÷ 2 + 1) * sizeof(Float32)
        # output + plan + per-thread (real buf, complex buf, task) + fixed slack
        perthread = 4nfft + 8(nfft ÷ 2 + 1) + 4096
        @test bytes ≤ spec + 4nfft + Threads.nthreads() * perthread + 32 * 1024
    end
end

# ---------------------------------------------------------------------------------------- #
#                                      code warntype                                       #
# ---------------------------------------------------------------------------------------- #
section(s) = printstyled("\n########## ", s, " ##########\n"; color=:cyan, bold=true)

frames = AT.Frames(audiofile; winsize=512, winstep=256, type=Hamming)
stft = Stft(frames)
spec = Matrix{Float32}(undef, length(frames), 257)
z = rand(Complex{Float32})

section("Power / Magnitude")
@code_warntype AT.normalize(Power, z)
@code_warntype AT.normalize(Magnitude, z)

section("utilities")
@code_warntype AT._onesided_length(512)
@code_warntype AT._chunks(100)
@code_warntype AT._split_kwargs(AT.FRAMES_KWARGS, (winsize=512, nfft=1024))

section("_stft!")
@code_warntype AT._stft!(spec, frames, 512, Power, AT.get_window(frames))

section("Stft constructors")
@code_warntype Stft(frames)
@code_warntype Stft(frames; nfft=1024, spectrum=Magnitude)
@code_warntype Stft(x32, sr)
@code_warntype Stft(x32, sr; winsize=1024, winstep=512, type=Povey, periodic=false,
    center=true, preemph=0.97, nfft=2048)
@code_warntype Stft(audiofile)

section("accessors")
@code_warntype get_spec(stft)
@code_warntype AT.get_freq(stft)
@code_warntype get_setup(stft)
@code_warntype AT.get_frames(stft)
@code_warntype AT.get_energy(stft)

# ---------------------------------------------------------------------------------------- #
#                                    @inferred summary                                     #
# ---------------------------------------------------------------------------------------- #
section("@inferred summary")
@testset "stft type stability" begin
    @test @inferred(AT.normalize(Power, z)) isa Float32
    @test @inferred(AT.normalize(Magnitude, z)) isa Float32
    @test @inferred(AT._onesided_length(512)) == 257
    @test @inferred(AT._stft!(
        spec, frames, 512, Power, AT.get_window(frames))) isa Matrix{Float32}
    @test @inferred(Stft(frames)) isa Stft{Float32}
    # `kwargs...` stores `Magnitude` as a DataType: the spectrum type is not inferred
    @test_broken @inferred(Stft(frames; nfft=1024, spectrum=Magnitude)) isa Stft{Float32}
    @test @inferred(Stft(x32, sr)) isa Stft{Float32}
    @test @inferred(Stft(x32, sr; winsize=1024, center=true, nfft=2048)) isa Stft{Float32}
    @test @inferred(Stft(audiofile)) isa Stft{Float32}
    @test @inferred(AT.get_freq(stft)) isa AbstractRange{Float32}
    @test @inferred(get_setup(stft)) isa AT.StftSetup{Float32}
    @test @inferred(AT.get_energy(stft)) isa Vector{Float32}
end

@btime Stft($audiofile);
