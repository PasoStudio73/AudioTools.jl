using Test
using AudioTools
const AT = AudioTools

using BenchmarkTools
using InteractiveUtils
using MAT

test_files_dir() = joinpath(dirname(@__FILE__), "test_files")
test_file(filename) = joinpath(test_files_dir(), filename)
invalid_file(filename) = joinpath(test_files_dir(), "invalid", filename)

wav_file = test_file("test.wav")
mp3_file = test_file("test.mp3")
flac_file = test_file("test.flac")
ogg_file = test_file("test.ogg")

# ---------------------------------------------------------------------------------------- #
#                                      load audio                                          #
# ---------------------------------------------------------------------------------------- #
@testset "audioreader" begin
    @test_nowarn AT.File(:wav, wav_file)
    @test_nowarn AT.File(:mp3, mp3_file)
    @test AT.formatname(AT.File(:wav, wav_file)) === :wav
    @test AT.file_extension(AT.File(:mp3, mp3_file)) === ".mp3"
    @test AT.detect_format(wav_file) === :wav
    @test AT.detect_format(mp3_file) === :mp3
    @test AT.detect_format(flac_file) === :flac
    @test AT.detect_format(ogg_file) === :ogg

    @test_nowarn AT.load(wav_file)
    @test_nowarn AT.load(mp3_file)
    @test_nowarn AT.load(flac_file)
    @test_nowarn AT.load(ogg_file)

    audiofile = AT.load(wav_file; format=Float64)
    @test AT.get_data(audiofile) isa Array{Float64}
    @test AT.get_sr(audiofile) == 16000
    @test AT.get_origin_sr(audiofile) == 16000
    @test AT.is_norm(audiofile) == false
    @test AT.get_path(audiofile) == wav_file
    @test AT.get_duration(audiofile) ≈ length(audiofile) / 16000

    audiofile = AT.load(mp3_file; norm=true)
    @test AT.get_data(audiofile) isa Array{Float32}
    @test AT.get_sr(audiofile) == 44100
    @test AT.get_origin_sr(audiofile) == 44100
    @test AT.is_norm(audiofile) == true
    @test maximum(abs, AT.get_data(audiofile)) ≈ 1

    audiofile = AT.load(mp3_file)
    @test AT.get_data(audiofile) isa Array{Float32}
    @test AT.get_sr(audiofile) == 44100
    @test AT.get_origin_sr(audiofile) == 44100
    @test AT.is_norm(audiofile) == false

    audiofile = AT.load(wav_file; sr=48000)
    @test AT.get_data(audiofile) isa Array{Float32}
    @test AT.get_sr(audiofile) == 48000
    @test AT.get_origin_sr(audiofile) == 16000
    @test AT.is_norm(audiofile) == false

    audiofile = AT.load(mp3_file, sr=8000)
    @test eltype(audiofile) == Float32
    @test length(audiofile) == 44513

    # lossless and lossy containers of the same 44.1 kHz recording
    flac = AT.load(flac_file; format=Float64)
    ogg  = AT.load(ogg_file)
    @test AT.get_sr(flac) == 44100 && AT.get_sr(ogg) == 44100
    @test eltype(flac) == Float64 && eltype(ogg) == Float32
    @test length(ogg) > 44100 && length(flac) > 44100
    @test all(isfinite, AT.get_data(ogg))
    @test maximum(abs, AT.get_data(flac)) <= 1
    @test_throws MethodError AT.load(wav_file; format=Int16)
end

# ---------------------------------------------------------------------------------------- #
#                                     invalid files                                        #
# ---------------------------------------------------------------------------------------- #
@testset "invalid files" begin
    # unsupported extension
    @test_throws ArgumentError AT.load(invalid_file("text.txt"))
    # unsupported extension
    @test_throws ArgumentError AT.load(invalid_file("test.oga"))
    # not a RIFF/WAVE file
    @test_throws ArgumentError AT.load(invalid_file("text.wav"))
    # content does not match extension
    @test_throws ArgumentError AT.load(invalid_file("test_is_a_wav.mp3"))
    # does not exist
    @test_throws ArgumentError AT.load(test_file("missing.wav"))
end

# ---------------------------------------------------------------------------------------- #
#                                    in-memory audio                                       #
# ---------------------------------------------------------------------------------------- #
@testset "in-memory AudioFile" begin
    x = rand(Float32, 8000, 2) .- 0.5f0
    data = vec(AT.to_mono(x))
    a = AT.AudioFile(data, 8000)
    @test length(a) == 8000 && AT.get_sr(a) == 8000
    @test AT.get_data(a) ≈ vec(sum(x, dims=2) ./ 2)
    @test AT.get_path(a) == ""
    b = AT.AudioFile(Float64.(data), 8000; norm=true, new_sr=4000)
    @test AT.get_sr(b) == 4000 && AT.get_origin_sr(b) == 8000
    @test eltype(b) == Float64 && AT.is_norm(b)
    @test maximum(abs, AT.get_data(b)) ≈ 1
    c = AT.AudioFile(vec(x[:, 1]), 8000)
    @test AT.get_data(c) isa Vector{Float32}
    # signal utilities
    @test AT.to_mono(x) ≈ sum(x, dims=2) ./ 2
    @test AT.normalize_peak([0.5, -0.25]) == [1.0, -0.5]
    @test AT.normalize_peak(zeros(3)) == zeros(3)
    @test length(AT.resample(data, 8000, 16000)) == 16000
    @test AT.resample(data, 8000, 8000) === data
    # the whole pipeline accepts in-memory audio
    # @test AT.Stft(a) isa Stft
    # @test AT.Frames(AT.get_data(a), 8000) isa Frames
end

# ---------------------------------------------------------------------------------------- #
#                                  test against matlab                                     #
# ---------------------------------------------------------------------------------------- #
matlab_files_dir() = joinpath(dirname(@__FILE__), "matlab_files/audioread")
matlab_file(filename) = joinpath(matlab_files_dir(), filename)

@testset "against matlab" begin
    matfile_wav = matlab_file("matlab_audioread_wav.mat")
    matfile_mp3 = matlab_file("matlab_audioread_mp3.mat")

    mat_wav = MAT.matread(matfile_wav)
    wav_data_mat = mat_wav["audio_wav"]

    a911_wav = AT.load(wav_file, format=Float64)
    wav_data_a911 = AT.get_data(a911_wav)

    @test isapprox(wav_data_a911, wav_data_mat)

    mat_mp3 = MAT.matread(matfile_mp3)
    mp3_data_mat = mat_mp3["audio_mp3"]

    a911_mp3 = AT.load(mp3_file)
    mp3_data_a911 = AT.get_data(a911_mp3)
    mp3_data_mat_mono = sum(mp3_data_mat, dims=2) ./ 2

    @test isapprox(mp3_data_mat_mono, mp3_data_a911)
end

# ---------------------------------------------------------------------------------------- #
#                                        resampling                                        #
# ---------------------------------------------------------------------------------------- #
@testset "resampling" begin
    orig_file = AT.load(wav_file)
    res_file  = AT.load(wav_file, sr=8000)
    @test length(res_file) == length(orig_file) ÷ 2
    @test AT.get_sr(res_file) == 8000
    # a resampled tone keeps its frequency
    sr, f0 = 16000, 440.0
    t = (0:sr-1) ./ sr
    tone = AT.AudioFile(Float64.(sin.(2π * f0 .* t)), sr; new_sr=48000)
    # spec = Stft(tone; winsize=4096, winstep=2048)
    # peak = get_freq(spec)[argmax(vec(sum(get_spec(spec), dims=2)))]
    # @test isapprox(peak, f0; atol=get_freq(spec)[2])
end

# ---------------------------------------------------------------------------------------- #
#                                        save audio                                        #
# ---------------------------------------------------------------------------------------- #
@testset "save audio" begin
    mktempdir() do dir
        # 16-bit PCM: allow one full quantization step of error
        q = 2 / 32768
        # round-trip a matrix
        out = joinpath(dir, "out.wav")
        x = 0.5f0 .* sin.(2π * 440 .* (0:7999) ./ 8000)
        @test AT.save(out, x, 8000) == out
        @test isfile(out)
        @test AT.detect_format(out) === :wav
        a = AT.load(out)
        @test AT.get_sr(a) == 8000
        @test length(a) == 8000
        @test maximum(abs.(AT.get_data(a) .- x)) ≤ q

        # round-trip a vector
        out_vec = joinpath(dir, "out_vec.wav")
        v = 0.9 .* sin.(2π * 100 .* (0:999) ./ 4000)
        AT.save(out_vec, v, 4000)
        b = AT.load(out_vec; format=Float64)
        @test length(b) == 1000 && AT.get_sr(b) == 4000
        @test maximum(abs.(vec(AT.get_data(b)) .- v)) ≤ q

        # save an AudioFile directly
        out_af = joinpath(dir, "out_af.wav")
        orig = AT.load(wav_file)
        AT.save(out_af, orig)
        c = AT.load(out_af)
        @test AT.get_sr(c) == AT.get_sr(orig)
        @test length(c) == length(orig)
        @test maximum(abs.(AT.get_data(c) .- AT.get_data(orig))) ≤ q

        # invalid arguments
        @test_throws ArgumentError AT.save(joinpath(dir, "bad.wav"), v, 0)
        @test_throws ArgumentError AT.save(joinpath(dir, "bad.wav"), v, -8000)
        # unwritable path
        @test_throws Exception AT.save(joinpath(dir, "no_dir", "x.wav"), v, 8000)
    end
end

# ---------------------------------------------------------------------------------------- #
#                                      code warntype                                       #
# ---------------------------------------------------------------------------------------- #
wav_file  = joinpath(@__DIR__, "test_files", "test.wav")
mp3_file  = joinpath(@__DIR__, "test_files", "test.mp3")
flac_file = joinpath(@__DIR__, "test_files", "test.flac")
ogg_file  = joinpath(@__DIR__, "test_files", "test.ogg")

v32 = rand(Float32, 8000) .- 0.5f0
v64 = rand(Float64, 8000) .- 0.5
m32 = rand(Float32, 8000, 2)
af  = AT.load(wav_file)

section(s) = printstyled("\n########## ", s, " ##########\n"; color=:cyan, bold=true)

# audio utils
section("to_mono")
@code_warntype AT.to_mono(m32)

section("normalize_peak")
@code_warntype AT.normalize_peak(v32)
@code_warntype AT.normalize_peak(v64)

section("resample (polyphase / sinc / no-op)")
@code_warntype AT.resample(v32, 8000, 16000)
@code_warntype AT.resample(v32, 8000, 16000; method=:sinc)
@code_warntype AT.resample(v32, 8000, 8000)

# AudioFile
section("AudioFile constructor")
@code_warntype AT.AudioFile(v32, 8000)
@code_warntype AT.AudioFile(v64, 8000; norm=true, new_sr=4000, format=Float64)

section("AudioFile accessors")
@code_warntype AT.get_data(af)
@code_warntype AT.get_sr(af)
@code_warntype AT.get_origin_sr(af)
@code_warntype AT.is_norm(af)
@code_warntype AT.get_path(af)
@code_warntype AT.get_duration(af)
@code_warntype length(af)
@code_warntype eltype(af)

# formats
section("format detection")
@code_warntype AT.detect_format(wav_file)
@code_warntype AT.evalext(".wav")
@code_warntype AT.magic(read(wav_file, 12), :wav)
f = AT.File(:wav, wav_file)
@code_warntype AT.filename(f)
@code_warntype AT.file_extension(f)
@code_warntype AT.formatname(f)

# load / save
section("load")
@code_warntype AT.load(wav_file)
@code_warntype AT.load(f; sr=8000, norm=true, format=Float64)
@code_warntype AT._read_audio(Float32, f)
@code_warntype AT._read_audio(Float32, AT.File(:mp3, mp3_file))

section("save")
out = tempname() * ".wav"
@code_warntype AT.save(out, v32, 8000)
@code_warntype AT.save(out, af)

# C bindings
section("libsndfile")
@code_warntype AT._read_sndfile(Float32, wav_file)
@code_warntype AT._write_sndfile(out, v32, 8000)

section("mpg123")
@code_warntype AT._read_mp3(Float32, mp3_file)

# automated pass
section("@inferred summary")
@testset "type stability" begin
    @test @inferred(AT.to_mono(m32)) isa Matrix{Float32}
    @test @inferred(AT.normalize_peak(v32)) isa Vector{Float32}
    @test @inferred(AT.resample(v32, 8000, 16000)) isa Vector{Float32}
    @test @inferred(AT.get_data(af)) isa Vector{Float32}
    @test @inferred(AT.get_duration(af)) isa Float64
    @test @inferred(AT.detect_format(wav_file)) isa Symbol
    @test @inferred(AT._read_sndfile(Float32, wav_file)) isa Tuple{Vector{Float32}, Int}
    @test @inferred(AT._read_mp3(Float32, mp3_file)) isa Tuple{Vector{Float32}, Int}
end

@btime AT.load(wav_file);
# 45.211 μs (42 allocations: 403.84 KiB)
# 28.487 μs (37 allocations: 269.70 KiB)
# 34.320 μs (38 allocations: 269.75 KiB)
# 31.618 μs (36 allocations: 269.69 KiB)

# ---------------------------------------------------------------------------------------- #
#                                        resample                                          #
# ---------------------------------------------------------------------------------------- #
@testset "resample" begin
    v32 = rand(Float32, 8000) .- 0.5f0
    v64 = rand(Float64, 8000) .- 0.5

    @testset "no-op and basic lengths" begin
        @test AT.resample(v32, 8000, 8000) === v32       # same rate: no copy
        @test length(AT.resample(v32, 8000, 16000)) == 16000
        @test length(AT.resample(v32, 8000, 4000)) == 4000
        @test length(AT.resample(v64, 44100, 16000)) == ceil(Int, 8000 * 16000 / 44100)
    end

    @testset "type preservation" begin
        @test AT.resample(v32, 8000, 16000) isa Vector{Float32}
        @test AT.resample(v64, 8000, 16000) isa Vector{Float64}
        @test AT.resample(v32, 8000, 16000; method=:sinc) isa Vector{Float32}
        @test AT.resample(v64, 8000, 16000; method=:sinc) isa Vector{Float64}
    end

    @testset "sinc method lengths and keywords" begin
        @test length(AT.resample(v32, 8000, 16000; method=:sinc)) == 16000
        @test length(AT.resample(v32, 8000, 4000; method=:sinc)) == 4000
        @test_nowarn AT.resample(v32, 8000, 48000; method=:sinc,
            nzeros=32, samples_per_crossing=256, beta=14.77)
        @test AT.resample(Float32[], 8000, 16000; method=:sinc) == Float32[]
    end

    @testset "tone preserves frequency and amplitude" begin
        sr, f0 = 16000, 440.0
        tone = sin.(2π * f0 .* (0:sr-1) ./ sr)
        for method in (:polyphase, :sinc), new_sr in (8000, 48000)
            y = AT.resample(tone, sr, new_sr; (method === :sinc ? (; method) : (;))...)
            # amplitude roughly preserved (ignore filter edges)
            core = y[length(y)÷4 : 3length(y)÷4]
            @test 0.95 < maximum(abs, core) < 1.05
            # zero-crossing count scales with duration, so frequency is kept
            zc = count(i -> sign(core[i]) != sign(core[i+1]), 1:length(core)-1)
            est_f = zc / 2 / (length(core) / new_sr)
            @test isapprox(est_f, f0; rtol=0.02)
        end
    end

    @testset "round-trip accuracy" begin
        sr = 8000
        x = sin.(2π * 200 .* (0:sr-1) ./ sr)        # well below both Nyquists
        up   = AT.resample(x, sr, 4sr; method=:sinc)
        back = AT.resample(up, 4sr, sr; method=:sinc)
        core = sr÷4 : 3sr÷4
        @test maximum(abs, back[core] .- x[core]) < 1e-3
    end

    @testset "invalid arguments" begin
        @test_throws ArgumentError AT.resample(v32, 0, 16000)
        @test_throws ArgumentError AT.resample(v32, 8000, -1)
        @test_throws ArgumentError AT.resample(v32, 8000, 16000; method=:cubic)
        # sinc-only keywords with polyphase
        @test_throws ArgumentError AT.resample(v32, 8000, 16000; nzeros=32)
        # out-of-range sinc keywords
        @test_throws ArgumentError AT.resample(v32, 8000, 16000; method=:sinc, nzeros=0)
        @test_throws ArgumentError AT.resample(v32, 8000, 16000; method=:sinc, samples_per_crossing=0)
        @test_throws ArgumentError AT.resample(v32, 8000, 16000; method=:sinc, beta=-1.0)
    end
end
