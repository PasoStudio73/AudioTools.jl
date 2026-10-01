# ---------------------------------------------------------------------------------------- #
#                                       audio utils                                        #
# ---------------------------------------------------------------------------------------- #
"""
    to_mono(x::Matrix) -> Matrix

Average the channels (columns) of a `frames × channels` signal into a
single-channel matrix (librosa `to_mono`). The loaders call it once, right
after decoding; every other function in Audio911 works on mono `Vector`
signals, so nothing downstream converts channels again.
"""
to_mono(data::Array{T}) where {T<:AbstractFloat} = mean(data, dims=2)

"""
    normalize_peak(x::Vector) -> Vector

Scale a mono signal so that its largest absolute sample is 1
(`x ./ maximum(abs, x)`). A silent signal is returned unchanged.
"""
function normalize_peak(data::Vector{T}) where {T<:AbstractFloat}
    m = maximum(abs, data; init=zero(T))
    return m > zero(T) ? data ./ m : data
end

# ---------------------------------------------------------------------------------------- #
#                                       pre-emphasis                                       #
# ---------------------------------------------------------------------------------------- #
"""
    preemphasis(x::Vector; coef=0.97, zi=x[1]) -> Vector

First-order high-pass pre-emphasis `y[n] = x[n] - coef * x[n-1]`.

`zi` is the virtual sample preceding `x[1]`; the default `x[1]` gives
`y[1] = (1 - coef) * x[1]`, the HTK and Kaldi convention. Use `zi=0` for the
python_speech_features convention (`y[1] = x[1]`) and
`zi=-(2x[1] - x[2]) / coef` to reproduce librosa's default initial state.

Per-frame pre-emphasis (HTK, Kaldi, ETSI) is applied by [`Frames`](@ref)
with its `preemph` keyword; this function is the signal-level (librosa) form.

See also [`deemphasis`](@ref).
"""
function preemphasis(x::Vector{T}; coef::Real=0.97, zi::Real=x[1]) where {T<:AbstractFloat}
    y = Vector{T}(undef, length(x))
    k = T(coef)
    prev = T(zi)
    for i in eachindex(x)
        y[i] = x[i] - k * prev
        prev = x[i]
    end
    return y
end

"""
    deemphasis(y::Vector; coef=0.97, zi=0) -> Vector

Inverse of [`preemphasis`](@ref): `x[n] = y[n] + coef * x[n-1]`, with `zi` the
value of `x[0]`.
"""
function deemphasis(y::Vector{T}; coef::Real=0.97, zi::Real=0) where {T<:AbstractFloat}
    x = Vector{T}(undef, length(y))
    k = T(coef)
    prev = T(zi)
    for i in eachindex(y)
        prev = y[i] + k * prev
        x[i] = prev
    end
    return x
end
