# ---------------------------------------------------------------------------------------- #
#                      voice quality: jitter, shimmer, hnr, cpp                            #
# ---------------------------------------------------------------------------------------- #
# Interpretable measures of how regular and how clean a voice is, summarized over a
# segment by their median and interquartile range (IQR):
#   jitter   cycle-to-cycle variation of the glottal period, per voiced stretch
#   shimmer  cycle-to-cycle variation of the peak amplitude of the periods, per stretch
#   hnr      harmonics-to-noise ratio in dB, per voiced frame of the pitch track
#   cpp      cepstral peak prominence in dB, per frame
#
# A measure that cannot be taken on a segment gets a fixed value instead of NaN, so that
# the summary is a plain feature vector.

# interquartile range
@inline _iqr(v::AbstractVector) = quantile(v, 0.75) - quantile(v, 0.25)

# median and IQR of v, or the given values when v is empty
@inline _med_iqr(v::AbstractVector, none_median::Real, none_iqr::Real) =
    isempty(v) ? (Float64(none_median), Float64(none_iqr)) :
    (Float64(median(v)), Float64(_iqr(v)))

_kinds(k::Symbol) = (k,)
_kinds(k::Union{Tuple,AbstractVector}) = Tuple(Symbol.(k))

# column stem of a measure: the default kind keeps the bare name
_vq_stem(name::String, kind::Symbol) = kind === :local ? name : "$(name)_$(kind)"

"""
    voice_quality_names(; jitter=:local, shimmer=:local) -> Vector{String}

Names of the values [`voice_quality`](@ref) returns with the same `jitter` and
`shimmer` kinds, in order: `median_<m>` and `iqr_<m>` for every jitter kind, every
shimmer kind, `hnr` and `cpp`. The `:local` kinds are named `jitter` and `shimmer`,
the others `jitter_<kind>` and `shimmer_<kind>` (e.g. `median_jitter_rap`).
"""
function voice_quality_names(; jitter=:local, shimmer=:local)
    stems = String[]
    for k in _kinds(jitter)
        _jitter_spec(k)
        push!(stems, _vq_stem("jitter", k))
    end
    for k in _kinds(shimmer)
        _shimmer_spec(k)
        push!(stems, _vq_stem("shimmer", k))
    end
    # push!(stems, "hnr", "cpp")
    return String[s for st in stems for s in ("median_" * st, "iqr_" * st)]
end

"""
    VOICE_QUALITY_NAMES

Names of the eight values [`voice_quality`](@ref) returns by default:
`median_jitter`, `iqr_jitter`, `median_shimmer`, `iqr_shimmer`, `median_hnr`,
`iqr_hnr`, `median_cpp`, `iqr_cpp`.
"""
const VOICE_QUALITY_NAMES = voice_quality_names()
