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
    push!(stems, "hnr", "cpp")
    return String[s for st in stems for s in ("median_" * st, "iqr_" * st)]
end

"""
    VOICE_QUALITY_NAMES

Names of the eight values [`voice_quality`](@ref) returns by default:
`median_jitter`, `iqr_jitter`, `median_shimmer`, `iqr_shimmer`, `median_hnr`,
`iqr_hnr`, `median_cpp`, `iqr_cpp`.
"""
const VOICE_QUALITY_NAMES = voice_quality_names()

"""
    voice_quality(data::Vector{T}, pitch::PitchTrack{T}[, spec::AbstractMatrix];
                  jitter=:local, shimmer=:local, not_measured=-1.0,
                  hnr_not_measured=-50.0, cpp_not_measured=0.0,
                  period_range, max_period_factor=1.3, max_amplitude_factor=1.6,
                  min_pairs=3, min_correlation=0.45, lag_range=(0.8, 1.2),
                  hnr_periods=4.5, cpp_kwargs=(;)) -> Vector{Float64}

Voice-quality summary of one segment: the median and the interquartile range (IQR) of
* [`jitter`](@ref) of every voiced stretch, for every kind in `jitter` (a `Symbol` or a
  collection of them, see [`JITTER_KINDS`](@ref));
* [`shimmer`](@ref) of every voiced stretch, for every kind in `shimmer`
  ([`SHIMMER_KINDS`](@ref));
* [`hnr`](@ref) of every voiced frame of `pitch` (with `periods = hnr_periods`);
* [`cpp`](@ref) of every row of `spec` (a power spectrogram of `data`, e.g. the speech
  frames of an `Stft`, with the pitch range of the track), or without `spec` of every
  voiced frame of `pitch` (`cpp(data, pitch)`); `cpp_kwargs` are passed on to `cpp`.

The values are in the order of [`voice_quality_names`](@ref) with the same `jitter` and
`shimmer`; with the defaults, [`VOICE_QUALITY_NAMES`](@ref). The period marks are
computed once (see [`period_marks`](@ref)) and shared by all jitter and shimmer kinds.

A measure that cannot be taken gets a fixed value that no real measurement takes,
never `NaN`:
* jitter and shimmer with no stretch of at least `min_pairs` usable windows: median and
  IQR `not_measured` (`-1`);
* HNR with no voiced frame: median `hnr_not_measured` (`-50` dB, HNR is clamped to
  ±40 dB), IQR `not_measured`;
* CPP with no frame: median `cpp_not_measured` (`0` dB, the CPP of silence), IQR
  `not_measured`.

`period_range` (seconds, default: the periods of the pitch range of the track),
`max_period_factor`, `max_amplitude_factor`, `min_pairs`, `min_correlation` and
`lag_range` are the parameters of [`jitter`](@ref), [`shimmer`](@ref) and
[`period_marks`](@ref).
"""
function voice_quality(
    data::Vector{T},
    pitch::PitchTrack{T},
    spec::Union{Nothing,AbstractMatrix}=nothing;
    jitter=:local,
    shimmer=:local,
    not_measured::Real=-1.0,
    hnr_not_measured::Real=-50.0,
    cpp_not_measured::Real=0.0,
    period_range::Tuple{Real,Real}=_track_period_range(pitch),
    max_period_factor::Real=1.3,
    max_amplitude_factor::Real=1.6,
    min_pairs::Int=3,
    min_correlation::Real=0.45,
    lag_range::Tuple{Real,Real}=(0.8, 1.2),
    hnr_periods::Real=4.5,
    cpp_kwargs::NamedTuple=(;)
) where {T<:AbstractFloat}
    jkinds, skinds = _kinds(jitter), _kinds(shimmer)
    marks = period_marks(data, pitch; min_correlation, lag_range)

    out = Float64[]
    for k in jkinds
        v = AudioTools.jitter(marks; kind=k, period_range, max_period_factor, min_pairs)
        push!(out, _med_iqr(v, not_measured, not_measured)...)
    end
    for k in skinds
        v = AudioTools.shimmer(marks; kind=k, period_range, max_period_factor,
            max_amplitude_factor, min_pairs)
        push!(out, _med_iqr(v, not_measured, not_measured)...)
    end

    h = filter(isfinite, hnr(data, pitch; periods=hnr_periods))
    push!(out, _med_iqr(h, hnr_not_measured, not_measured)...)

    c = if spec === nothing
        filter(isfinite, cpp(data, pitch; voiced_only=true, cpp_kwargs...))
    else
        cpp(spec, pitch.setup.sr; pitchrange=pitch.setup.pitchrange, cpp_kwargs...)
    end
    push!(out, _med_iqr(c, cpp_not_measured, not_measured)...)
    return out
end

voice_quality(audio::AudioFile{T}, pitch::PitchTrack{T}, args...; kwargs...) where {T} =
    voice_quality(get_data(audio), pitch, args...; kwargs...)
