# ---------------------------------------------------------------------------------------- #
#                                    libsndfile bindings                                   #
# ---------------------------------------------------------------------------------------- #
# Minimal bindings to libsndfile (WAV, FLAC, OGG/Vorbis). Multi-channel files
# are averaged to mono on read; the whole Audio911 pipeline works exclusively
# on mono Vector signals. Writing outputs mono 16-bit PCM WAV.
const SFM_READ = Int32(0x10)
const SFM_WRITE = Int32(0x20)

const SF_FORMAT_WAV = Int32(0x010000)
const SF_FORMAT_PCM_16 = Int32(0x0002)

mutable struct SF_INFO
    frames::Int
    samplerate::Int32
    channels::Int32
    format::Int32
    sections::Int32
    seekable::Int32
end
SF_INFO() = SF_INFO(0, 0, 0, 0, 0, 0)

# ---------------------------------------------------------------------------------------- #
#                                          utils                                           #
# ---------------------------------------------------------------------------------------- #
function _sf_strerror(ptr::Ptr{Cvoid})
    s = ccall((:sf_strerror, libsndfile), Ptr{Cchar}, (Ptr{Cvoid},), ptr)
    return s === C_NULL ? "unknown libsndfile error" : unsafe_string(s)
end

function _sf_open(path::String, info::SF_INFO)
    ptr = ccall(
        (:sf_open, libsndfile),
        Ptr{Cvoid},
        (Cstring, Int32, Ref{SF_INFO}),
        path,
        SFM_READ,
        info
    )
    ptr === C_NULL && throw(ArgumentError(
        "libsndfile could not open '$path': $(_sf_strerror(C_NULL))"))
    return ptr
end

_sf_close(ptr::Ptr{Cvoid}) = ccall((:sf_close, libsndfile), Int32, (Ptr{Cvoid},), ptr)

_sf_readf(ptr, dest::Matrix{Float32}, n) = ccall(
    (:sf_readf_float, libsndfile), Int, (Ptr{Cvoid}, Ptr{Float32}, Int), ptr, dest, n)
_sf_readf(ptr, dest::Matrix{Float64}, n) = ccall(
    (:sf_readf_double, libsndfile), Int, (Ptr{Cvoid}, Ptr{Float64}, Int), ptr, dest, n)

_sf_seek(ptr, frames::Int) = ccall(
    (:sf_seek, libsndfile), Int, (Ptr{Cvoid}, Int, Cint), ptr, frames, Cint(0))  # SEEK_SET

# number of frames to read for a (start, duration) request on a file of `nfr` frames
function _check_segment(path::String, nfr::Int, start::Int, duration::Int)
    start ≥ 1 || throw(ArgumentError("start must be ≥ 1, got $start"))
    duration ≥ 0 || throw(ArgumentError("duration must be ≥ 0, got $duration"))

    avail = max(nfr - start + 1, 0)
    iszero(duration) && return avail
    duration ≤ avail || throw(ArgumentError("'$path' has $nfr frames: cannot read " *
        "$duration from frame $start"))

    return duration
end

# ---------------------------------------------------------------------------------------- #
#                                           read                                           #
# ---------------------------------------------------------------------------------------- #
# read `duration` frames from frame `start` (1-based) as a mono Vector{T}; samples are
# scaled to [-1, 1). `duration = 0` reads to the end of the file. Only the requested
# frames are decoded: libsndfile seeks to `start` without reading what precedes it.
# Multi-channel files are averaged to mono (see `to_mono`): the whole Audio911
# analysing pipeline is intended to work exclusively on mono signals.
function _read_sndfile(
    ::Type{T},
    path::String;
    start::Int=1,
    duration::Int=0
) where {T<:AbstractFloat}
    info = SF_INFO()
    ptr  = _sf_open(path, info)
    try
        nch = Int(info.channels)
        nfr = Int(info.frames)
        n = _check_segment(path, nfr, start, duration)
        start > 1 && _sf_seek(ptr, start - 1) < 0 && throw(ArgumentError(
            "libsndfile could not seek '$path': $(_sf_strerror(ptr))"))

        # libsndfile delivers interleaved frames: (channels × frames) column-major
        buf = Matrix{T}(undef, nch, n)
        got = n > 0 ? Int(_sf_readf(ptr, buf, n)) : 0
        got === n || throw(ArgumentError("libsndfile read $got of $n frames from '$path'"))
        # mono: the (1 × n) buffer already is the signal, no copy
        nch === 1 && return vec(buf), Int(info.samplerate)
        # mono mixdown: average channels straight from the interleaved buffer
        return vec(mean(buf; dims=1)), Int(info.samplerate)
    finally
        _sf_close(ptr)
    end
end

# ---------------------------------------------------------------------------------------- #
#                                          wrtite                                          #
# ---------------------------------------------------------------------------------------- #
_sf_writef(ptr, src::Vector{Float32}) = ccall(
    (:sf_writef_float, libsndfile),
    Int,
    (Ptr{Cvoid}, Ptr{Float32}, Int),
    ptr,
    src,
    length(src)
)
_sf_writef(ptr, src::Vector{Float64}) = ccall(
    (:sf_writef_double, libsndfile),
    Int,
    (Ptr{Cvoid}, Ptr{Float64}, Int),
    ptr,
    src,
    length(src)
)

# write a mono signal (Vector of samples in [-1, 1]) to a 16-bit PCM WAV file at sr Hz
function _write_sndfile(path::String, data::Vector{T}, sr::Int) where {T<:AbstractFloat}
    info = SF_INFO(0, sr, 1, SF_FORMAT_WAV | SF_FORMAT_PCM_16, 0, 0)
    ptr = ccall((:sf_open, libsndfile), Ptr{Cvoid},
        (Cstring, Int32, Ref{SF_INFO}), path, SFM_WRITE, info)
    ptr === C_NULL && error(
        "libsndfile could not open '$path' for writing: $(_sf_strerror(C_NULL))")
    try
        # libsndfile expects interleaved frames: (channels × frames) column-major
        n = Int(_sf_writef(ptr, data))
        n === length(data) || error("libsndfile: wrote $n of $(size(data, 1)) frames")
    finally
        _sf_close(ptr)
    end
    return nothing
end
