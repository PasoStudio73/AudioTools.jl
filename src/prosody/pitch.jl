"""
    PitchTrack

Result of an f0 estimator, one entry per analysis frame.

Fields:

* `times::Vector{T}`: frame centre times in seconds. Frame `k` is
  centred on sample `1 + (k - 1) * hop_samples`, so `times[1] == 0` and the
  frames cover the whole signal (the signal is zero-padded at both ends).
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
    times::Vector{T}
    f0::Vector{T}
    voiced::Vector{Bool}
    voicing::Vector{T}
end

Base.length(t::PitchTrack) = length(t.times)

function Base.show(io::IO, t::PitchTrack)
    n = length(t)
    nv = count(t.voiced)
    print(io, "PitchTrack(", n, " frames, ", nv, " voiced")
    if nv > 0
        f = filter(!isnan, t.f0)
        print(io, ", f0 ", round(minimum(f); digits=1), "-", round(maximum(f); digits=1), " Hz")
    end
    print(io, ")")
end

function PitchTrack(
    data::Vector{T}, 
    sr::Int,
    algo::Type{P};
    kwargs...
) where{T<:AbstractFloat,P<:AbstractPitchAlgo}
    _calc_pitch(algo, data, sr; kwargs...)
end