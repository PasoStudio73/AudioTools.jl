# ---------------------------------------------------------------------------------------- #
#                                    AudioFile struct                                      #
# ---------------------------------------------------------------------------------------- #
"""
    AudioFile{T} <: AbstractAudioFile

A mono audio signal with its sample rate, as loaded by [`load`](@ref) or
wrapped from an in-memory array with
[`AudioFile(x, sr)`](@ref AudioFile(::AbstractVector, ::Int)).

The samples are stored as a `Vector` of `T` (`AbstractFloat`);
multi-channel sources are averaged to mono at load time.

Accessors: [`get_data`](@ref), [`get_sr`](@ref), [`get_origin_sr`](@ref),
[`is_norm`](@ref), [`get_path`](@ref), [`get_duration`](@ref),
`length`, `eltype`.
"""
struct AudioFile{T<:AbstractFloat} <: AbstractAudioFile
    data::Vector{T}
    sr::Int
    origin_sr::Int
    norm::Bool
    path::String
end

"""
    AudioFile(x::Vector, sr::Int; norm=false, new_sr=0, path="") -> AudioFile

Wrap an in-memory mono signal (a vector of samples) sampled at `sr` Hz.
This is the entry point for audio held in arrays or data-frame columns:
wrap each column with its sample rate and feed it to the pipeline.

- `norm`: peak-normalise to 1
- `new_sr`: resample to this rate (`0` keeps `sr`)
- `path`: the file the samples came from, if any

The element type of `x` (`Float32` or `Float64`) is kept.
"""
function AudioFile(
    data::Vector{T},
    sr::Int;
    norm::Bool=false,
    new_sr::Int=0,
    path::String=""
) where {T<:AbstractFloat}
    sr > 0 || throw(ArgumentError("sample rate must be positive, got $sr"))
    target = iszero(new_sr) ? sr : new_sr
    target === sr || (data = resample(data, sr, target))
    norm && (data = normalize_peak(data))
    return AudioFile{T}(data, target, sr, norm, path)
end

# ---------------------------------------------------------------------------------------- #
#                                          methods                                         #
# ---------------------------------------------------------------------------------------- #
Base.eltype(::AudioFile{T}) where T = T
Base.length(f::AudioFile) = length(f.data)

"""
    get_data(a::AudioFile) -> Vector

The mono samples.
"""
@inline get_data(a::AudioFile) = a.data

"""
    get_sr(a::AudioFile) -> Int

Sample rate in Hz (after resampling, if any).
"""
@inline get_sr(a::AudioFile) = a.sr

"""
    get_origin_sr(a::AudioFile) -> Int

Sample rate of the source before any resampling.
"""
@inline get_origin_sr(a::AudioFile) = a.origin_sr

"""
    is_norm(a::AudioFile) -> Bool

Whether the samples were peak-normalised on load.
"""
@inline is_norm(a::AudioFile) = a.norm

"""
    get_path(a::AudioFile) -> String

Path of the source file (empty for in-memory audio).
"""
@inline get_path(a::AudioFile) = a.path

"""
    get_duration(a::AudioFile) -> Float64

Duration in seconds.
"""
get_duration(a::AudioFile) = length(a) / a.sr

function Base.show(io::IO, a::AudioFile{T}) where T
    print(io, "AudioFile{$T}($(length(a)) samples, sr=$(a.sr) Hz)")
end

function Base.show(io::IO, ::MIME"text/plain", a::AudioFile{T}) where T
    println(io, "AudioFile{$T}")
    isempty(a.path) || println(io, "  Path:        $(a.path)")
    println(io, "  Samples:     $(length(a))")
    println(io, "  Sample rate: $(a.sr) Hz" * (a.sr == a.origin_sr ?
        "" : " (resampled from $(a.origin_sr) Hz)"))
    println(io, "  Duration:    $(round(get_duration(a), digits=3)) s")
    print(io,   "  Normalized:  $(a.norm)")
end

# ---------------------------------------------------------------------------------------- #
#                                       magic bytes                                        #
# ---------------------------------------------------------------------------------------- #
function evalext(e::String)
    e == ".wav" ? :wav :
    e == ".flac" ? :flac :
    e == ".ogg" ? :ogg :
    e == ".mp3" ? :mp3 :
    throw(ArgumentError("Unsupported file format '$e'. Supported formats: " *
        ".wav, .flac, .ogg, .mp3"))
end

_starts_with(buf::Vector{UInt8}, magic) =
    length(buf) ≥ length(magic) && all(i -> buf[i] == magic[i], eachindex(magic))

function magic(buf::Vector{UInt8}, fmt::Symbol)
    # WAV: "RIFF" .... "WAVE" (also RF64 / "RIFX" big endian are accepted by libsndfile)
    return if fmt === :wav
        (_starts_with(buf, b"RIFF") ||
            _starts_with(buf, b"RF64") ||
            _starts_with(buf, b"RIFX")
        ) && length(buf) ≥ 12 && buf[9:12] == b"WAVE"
    elseif fmt === :flac
        _starts_with(buf, b"fLaC")
    elseif fmt === :ogg
        _starts_with(buf, b"OggS")
    else
    # MP3: ID3v2 tag or an MPEG audio frame sync (11 set bits) at the start
        _starts_with(buf, b"ID3") && return true
        length(buf) ≥ 2 || return false
        buf[1] === 0xff && (buf[2] & 0xe0) === 0xe0 &&
            (buf[2] & 0x18) != 0x08 && (buf[2] & 0x06) != 0x00
    end
end

# ---------------------------------------------------------------------------------------- #
#                                      detect format                                       #
# ---------------------------------------------------------------------------------------- #
"""
    detect_format(path) -> Symbol

Format of an audio file from its extension (`:wav`, `:flac`, `:ogg` or
`:mp3`), verified against the file's first bytes. Throws an `ArgumentError`
for an unsupported extension or when the content does not match the extension.
"""
function detect_format(path::String)
    isfile(path) || throw(ArgumentError("File '$path' does not exist."))
    _, e = splitext(path)
    fmt = evalext(lowercase(e))
    buf = open(io -> read(io, 12), path)
    magic(buf, fmt) || throw(ArgumentError(
        "File '$path' has extension '$e' but does not appear to be a valid $(fmt) file."))
    return fmt
end

# ---------------------------------------------------------------------------------------- #
#                                           load                                           #
# ---------------------------------------------------------------------------------------- #
_read_audio(::Type{T}, path::String, format::Symbol) where {T} =
    format === :mp3 ? _read_mp3(T, path) : _read_sndfile(T, path)

_read_audio(::Type{T}, p::String, format::Symbol) where {T} =
    format === :mp3 ? _read_mp3(T, p) : _read_sndfile(T, p)

"""
    load(path::String; sr=0, norm=false, format=Float32) -> AudioFile

Load a WAV, FLAC, OGG (Vorbis) or MP3 file as a mono signal (multi-channel
files are averaged to mono). The format is taken from the extension and
verified against the file's first bytes; WAV, FLAC and OGG are decoded with
libsndfile, MP3 with mpg123 (16-bit PCM scaled by `1/32768`, matching
MATLAB's `audioread`).

# Keyword Arguments
- `sr::Int=0`: resample to this rate (`0` keeps the file's rate)
- `norm::Bool=false`: peak-normalise the samples to 1
- `format::Type=Float32`: element type, `Float32` or `Float64`

Processing order: format conversion, mono mixdown, resampling, normalisation.

# Examples
```julia
audio = load("speech.wav")                                # Float32, original rate
audio = load("speech.wav"; sr=16000, format=Float64)      # resampled, Float64
audio = load("music.mp3"; norm=true)                      # peak-normalised
get_data(audio), get_sr(audio)
```
"""
function load(
    path::String;
    sr::Int=0,
    norm::Bool=false,
    resolution::Type{T}=Float32
)::AudioFile{T} where {T<:AbstractFloat}
    resolution <: AbstractFloat ||
        throw(ArgumentError("resolution must be Float32 or Float64, got $resolution"))
    fmt = detect_format(path)
    data, origin_sr = _read_audio(resolution, path, fmt)
    return AudioFile(data, origin_sr; norm, new_sr=sr, path)
end

# ---------------------------------------------------------------------------------------- #
#                                           save                                           #
# ---------------------------------------------------------------------------------------- #
"""
    save(path::String, x::AbstractVector, sr::Int)
    save(path::String, a::AudioFile)

Write a mono signal to a WAV file with libsndfile. `x` is a vector of
samples in `[-1, 1]`.

# Examples
```julia
save("out.wav", audio)
save("out.wav", get_data(audio), get_sr(audio))
```
"""
function save(path::String, data::Vector{T}, sr::Int) where {T<:AbstractFloat}
    sr > 0 || throw(ArgumentError("sample rate must be positive, got $sr"))
    _write_sndfile(String(path), data, sr)
    return path
end

save(path::String, a::AudioFile{T}) where T = save(path, get_data(a), get_sr(a))