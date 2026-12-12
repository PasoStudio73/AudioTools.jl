using Test
using AudioTools
const AT = AudioTools

using InteractiveUtils

test_files_dir() = joinpath(dirname(@__FILE__), "test_files")
test_file(filename) = joinpath(test_files_dir(), filename)

wav_file = test_file("test.wav")
mp3_file = test_file("test.mp3")

audiofile = AT.AudioFile(wav_file; sr=8000, norm=false)

# ---------------------------------------------------------------------------------------- #
#                                        frames                                            #
# ---------------------------------------------------------------------------------------- #
@test_nowarn Frames(audiofile)
@test_nowarn Frames(audiofile; winsize=256, winstep=128, type=Hamming, periodic=true)

frames_data = Frames(audiofile; winsize=256, winstep=128, type=Hamming)
@test length(frames_data) == 132

audiofile = AudioFile(wav_file; sr=6000)
frames = Frames(audiofile)
@test_nowarn get_data(frames)
@test get_size(frames) == 256
@test get_step(frames) == 128
@test get_overlap(frames) == 128

audiofile = AudioFile(wav_file; sr=10000)
frames = Frames(audiofile)
@test_nowarn get_data(frames)
@test get_size(frames) == 512
@test get_step(frames) == 256
@test get_overlap(frames) == 256

audiofile = AT.AudioFile(mp3_file)
frames = Frames(audiofile)
@test_nowarn get_data(frames)

# ---------------------------------------------------------------------------------------- #
#                                      code warntype                                       #
# ---------------------------------------------------------------------------------------- #
wav_file  = test_file("test.wav")
mp3_file  = test_file("test.mp3")
flac_file = test_file("test.flac")
ogg_file  = test_file("test.ogg")

v32 = rand(Float32, 8000)
af = AudioFile(v32, 8000)

section(s) = println("\n", "="^90, "\n  ", s, "\n", "="^90)

# frames.jl
section("frames.jl — windows")
@code_warntype AT.make_window(Float32, Povey, 256, false)
@code_warntype AT.make_window(Float32, Bohman, 256, false)
@code_warntype AT.make_window(Float32, Kaiser, 256, false)
@code_warntype AT.make_window(Float32, Gauss{2.5}, 256, false)
@code_warntype AT.make_window(Float32, Point, 256, false)
@code_warntype AT.make_window(Float32, AT.Etsi, 256, false)
@code_warntype AT.make_window(Float32, Hanning, 256, true)

section("frames.jl — pre-emphasis / padding")
@code_warntype AT.preemphasis(v32; coef=0.97)
@code_warntype AT.deemphasis(v32; coef=0.97)
@code_warntype AT._pad_center(v32, 128, :constant)
@code_warntype AT._pad_center(v32, 128, :reflect)

section("frames.jl — Frames")
frames = Frames(v32, 8000)
@code_warntype Frames(v32, 8000; center=true)
@code_warntype Frames(v32, 8000; winsize=400, winstep=160, type=Povey,
    periodic=false, preemph=0.97, dc_removal=true, center=true)
@code_warntype Frames(af)
@code_warntype AT.get_size(frames)
@code_warntype AT.get_step(frames)
@code_warntype AT.get_overlap(frames)
@code_warntype AT.get_window(frames)
@code_warntype AT.get_signal(frames)
@code_warntype AT.get_energy(frames)
buf = view(Matrix{Float32}(undef, 256, 1), :, 1)
@code_warntype AT.frame!(buf, frames, 1)
@code_warntype AT.get_data(frames)
@code_warntype AT.get_winframes(frames)

# automated pass
section("@inferred summary")
@testset "type stability" begin
    @test @inferred(AT.get_data(af)) isa Vector{Float32}
    @test @inferred(AT.get_duration(af)) isa Float64
    @test @inferred(AT.preemphasis(v32)) isa Vector{Float32}
    @test @inferred(AT.deemphasis(v32)) isa Vector{Float32}
    @test @inferred(AT._pad_center(v32, 128, :constant)) isa Vector{Float32}
    @test @inferred(AT.make_window(Float32, Hanning, 256, true)) isa Vector{Float32}
    @test @inferred(AT.get_data(frames)) isa Matrix{Float32}
    @test @inferred(AT.get_energy(frames)) isa Vector{Float32}
    @test @inferred(AT.frame!(buf, frames, 1)) isa AbstractVector{Float32}
end
