module AudioTools

# ---------------------------------------------------------------------------------------- #
#                                 audio related packages                                   #
# ---------------------------------------------------------------------------------------- #
using Reexport

using DSP
using  Statistics: mean, std, median

# codecs for the internal audio loader
using  libsndfile_jll: libsndfile
using  mpg123_jll: libmpg123

# reexport DSP's window functions
@reexport using DSP: rect, hanning, hamming, cosine, lanczos, triang
@reexport using DSP: bartlett, bartlett_hann, blackman

# ---------------------------------------------------------------------------------------- #
#                                     abstract types                                       #
# ---------------------------------------------------------------------------------------- #
"""
    AbstractSetup

Supertype of the immutable `info` records every stage carries.
"""
abstract type AbstractSetup end

"""
    AbstractFrame

Supertype of framed time-domain signals ([`Frames`](@ref)).
"""
abstract type AbstractFrame end

"""
    AbstractAudioFile

Supertype of loaded audio ([`AudioFile`](@ref)).
"""
abstract type AbstractAudioFile end

"""
    AbstractSetup

Supertype of the immutable `info` records every stage carries.
"""
abstract type AbstractSetup end

"""
    AbstractFrame

Supertype of framed time-domain signals ([`Frames`](@ref)).
"""
abstract type AbstractFrame end

# ---------------------------------------------------------------------------------------- #
#                                         types                                            #
# ---------------------------------------------------------------------------------------- #
# type alias for `Union{T, Nothing}`
const Maybe{T} = Union{T, Nothing}

"""
    SUPPORTED_FORMATS

Supported audio container formats, identified by `Symbol`: `:wav`, `:flac`,
`:ogg` (Vorbis) and `:mp3`. [`detect_format`](@ref) returns one of these from
a file's extension and magic bytes; [`File`](@ref) carries it as a field.
"""
const SUPPORTED_FORMATS = (:wav, :flac, :ogg, :mp3)

# ---------------------------------------------------------------------------------------- #
#                                        modules                                           #
# ---------------------------------------------------------------------------------------- #
export Wav, Flac, Ogg, Mp3, File, AudioFile, load, save
export detect_format, get_origin_sr, is_norm, get_path
export to_mono, normalize_peak, preemphasis, deemphasis
include("audio/utils.jl")
include("audio/resample.jl")
include("audio/libsndfile.jl")
include("audio/mpg123.jl")
include("audio/audiofile.jl")

export Frames, povey
include("windows.jl")
include("frames.jl")

# ---------------------------------------------------------------------------------------- #
#                                   general methods                                        #
# ---------------------------------------------------------------------------------------- #
# general
export get_data, get_setup

end
