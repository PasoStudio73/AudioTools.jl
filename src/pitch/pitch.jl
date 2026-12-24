# ---------------------------------------------------------------------------------------- #
#                                       structs                                            #
# ---------------------------------------------------------------------------------------- #
"""
    Pitch

Result of an f0 estimator, one entry per analysis frame.

Fields:
* `f0::Vector{T}`: estimated fundamental frequency in Hz, `NaN` for
  unvoiced frames.
* `voiced::BitVector`: voicing decision of the tracker
  (`voiced[k] == !isnan(f0[k])`).
* `voicing::Vector{T}`: per-frame voicing strength in `[0, 1]`, computed
  before tracking. For [`pyin`](@ref) it is the voicing probability (the
  total probability mass of the frame's pitch candidates); for
  [`rapt`](@ref) it is the peak normalized cross-correlation of the strongest
  candidate (0 if the frame has no candidate). For `Yin` it is one minus the
  aperiodicity at the selected lag, for `Ncf` the peak normalized correlation,
  for the spectral methods (`Hps`, `Lhs`, `Pef`, `SpecPeak`) the
  normalized peak score of the winning candidate, for `Shs` and `Spinet` the
  correlation between the two periods around the frame centre, and for `PraatAc` and
  `PraatCc` Praat's pitch strength (the chosen candidate's normalized correlation in a
  voiced frame, the strongest candidate's in an unvoiced one); silent frames get 0.
* `amp::Vector{T}`: per-frame RMS amplitude of the input, on the same frame
  grid as `f0`. The RMS window is two periods of the lowest searched f0
  (`2 * sr / fmin` samples) for every algorithm, so it always spans whole
  pitch periods and does not depend on the algorithm's own analysis window;
  windows are clipped at the signal edges.
* `setup`: the setup of the algorithm that produced the track.

Algorithms: `Rapt`, `Pyin`, `Yin`, `Ncf`, `Hps`, `Lhs`, `Pef`, `Shs`, `Spinet`,
`SpecPeak`, `PraatAc`, `PraatCc`, selected with `Pitch(x, sr, Algo; kwargs...)`.
"""
struct Pitch{T<:AbstractFloat} <: AbstractPitch{T}
    f0::Vector{T}
    voiced::BitVector
    voicing::Vector{T}
    amp::Vector{T}
    setup::AbstractSetup
end

# ---------------------------------------------------------------------------------------- #
#                                         methods                                          #
# ---------------------------------------------------------------------------------------- #
Base.length(t::Pitch) = length(t.f0)

@inline get_f0(p::Pitch) = p.f0
@inline get_voiced(p::Pitch) = p.voiced
@inline get_voicing(p::Pitch) = p.voicing
@inline get_amp(p::Pitch) = p.amp

# lowest searched f0 of a setup (Rapt stores the search range as a tuple)
_fmin(s::AbstractSetup) = s.pitchrange[1]

# RMS amplitude of `data` on the shared frame grid: frame k is centred on sample
# 1 + (k - 1) * winstep, the window is two periods of fmin, clipped at the edges
function _frame_amp(data::AbstractVector{T}, nframes::Int, setup::AbstractSetup) where T
    n = length(data)
    half = max(1, round(Int, setup.sr / _fmin(setup)))
    amp = Vector{T}(undef, nframes)
    @inbounds for k in 1:nframes
        c = 1 + (k - 1) * setup.winstep
        lo, hi = max(1, c - half), min(n, c + half - 1)
        acc = zero(T)
        for i in lo:hi
            acc += data[i]^2
        end
        amp[k] = hi ≥ lo ? sqrt(acc / (hi - lo + 1)) : zero(T)
    end
    return amp
end

# builds the track of an algorithm, adding the frame amplitudes of `data`
function _pitch_track(
    f0::Vector{T},
    voiced::AbstractVector{Bool},
    voicing::Vector{T},
    data::AbstractVector,
    setup::AbstractSetup
) where {T<:AbstractFloat}
    amp = _frame_amp(convert(AbstractVector{T}, data), length(f0), setup)
    return Pitch(f0, BitVector(voiced), voicing, amp, setup)
end

# ---------------------------------------------------------------------------------------- #
#                                          show                                            #
# ---------------------------------------------------------------------------------------- #
function Base.show(io::IO, t::Pitch{T}) where T
    print(io, "Pitch{$T}($(length(t)) frames, $(count(t.voiced)) voiced)")
end

function Base.show(io::IO, ::MIME"text/plain", t::Pitch{T}) where T
    n = length(t)
    nv = count(t.voiced)
    println(io, "Pitch{$T}")
    println(io, "  Frames:      $n")
    print(io,   "  Voiced:      $nv" *
        (n > 0 ? " ($(round(100 * nv / n, digits=1))%)" : ""))
    if nv > 0
        lo, hi = extrema(t.f0[t.voiced])
        println(io)
        print(io, "  f0 range:    $(round(lo, digits=1)) - $(round(hi, digits=1)) Hz")
    end
end

# ---------------------------------------------------------------------------------------- #
#                                         main                                             #
# ---------------------------------------------------------------------------------------- #
function Pitch(
    data::Vector{T}, 
    sr::Int,
    algo::Type{P};
    kwargs...
) where{T<:AbstractFloat,P<:AbstractPitchAlgo}
    _calc_pitch(algo, data, sr; kwargs...)
end

function Pitch(
    audio::AudioFile{T}, 
    algo::Type{P};
    kwargs...
) where{T<:AbstractFloat,P<:AbstractPitchAlgo}
    _calc_pitch(algo, get_data(audio), get_sr(audio); kwargs...)
end

