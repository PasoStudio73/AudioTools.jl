# ---------------------------------------------------------------------------------------- #
#                                       structs                                            #
# ---------------------------------------------------------------------------------------- #
"""
    PitchTrack

Result of an f0 estimator, one entry per analysis frame.

Fields:
* `f0::Vector{T}`: estimated fundamental frequency in Hz, `NaN` for
  unvoiced frames.
* `voiced::Vector{Bool}`: voicing decision of the tracker
  (`voiced[k] == !isnan(f0[k])`).
* `voicing::Vector{T}`: per-frame voicing strength in `[0, 1]`, computed
  before tracking. For [`pyin`](@ref) it is the voicing probability (the
  total probability mass of the frame's pitch candidates); for
  [`rapt`](@ref) it is the peak normalized cross-correlation of the strongest
  candidate (0 if the frame has no candidate).
"""
struct PitchTrack{T<:AbstractFloat} <: AbstractPitch{T}
    f0::Vector{T}
    voiced::Vector{Bool}
    voicing::Vector{T}
    info::AbstractSetup
end

Base.length(t::PitchTrack) = length(t.f0)

# ---------------------------------------------------------------------------------------- #
#                                           show                                           #
# ---------------------------------------------------------------------------------------- #
function Base.show(io::IO, t::PitchTrack{T}) where T
    print(io, "PitchTrack{$T}($(length(t)) frames, $(count(t.voiced)) voiced)")
end

function Base.show(io::IO, ::MIME"text/plain", t::PitchTrack{T}) where T
    n = length(t)
    nv = count(t.voiced)
    println(io, "PitchTrack{$T}")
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
function PitchTrack(
    data::Vector{T}, 
    sr::Int,
    algo::Type{P};
    kwargs...
) where{T<:AbstractFloat,P<:AbstractPitchAlgo}
    _calc_pitch(algo, data, sr; kwargs...)
end

# ---------------------------------------------------------------------------------------- #
#                                      common utils                                        #
# ---------------------------------------------------------------------------------------- #
# Zero-pad `data` by `pad` samples on each side (as T).
function _padded(data::Vector{T}, n::Int, pad::Int) where {T<:AbstractFloat}
    xpad = zeros(T, n + 2pad)
    for i in eachindex(data)
        xpad[pad + i] = data[i]
    end
    return xpad
end