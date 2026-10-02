module AudioTools

# ---------------------------------------------------------------------------------------- #
#                                 audio related packages                                   #
# ---------------------------------------------------------------------------------------- #
using DSP
using  Statistics: mean, std, median

# codecs for the internal audio loader
using  libsndfile_jll: libsndfile
using  mpg123_jll: libmpg123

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

# ---------------------------------------------------------------------------------------- #
#                                         types                                            #
# ---------------------------------------------------------------------------------------- #
# type alias for `Union{T, Nothing}`
const Maybe{T} = Union{T, Nothing}

# ---------------------------------------------------------------------------------------- #
#                                        modules                                           #
# ---------------------------------------------------------------------------------------- #
export Wav, Flac, Ogg, Mp3, File, AudioFile, load, save
export filename, file_extension, formatname, detect_format
export get_origin_sr, is_norm, get_path
export to_mono, normalize_peak, preemphasis, deemphasis
include("audio/utils.jl")
include("audio/resample.jl")
include("audio/windows.jl")
include("audio/formats.jl")
include("audio/libsndfile.jl")
include("audio/mpg123.jl")
include("audio/audiofile.jl")

export Frames, povey, movingwindow
export preemphasis, deemphasis
include("audio/frames.jl")

end
