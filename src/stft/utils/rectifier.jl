# ---------------------------------------------------------------------------------------- #
#                                   rectifier methods                                      #
# ---------------------------------------------------------------------------------------- #
"""
    Mlog <: AbstractRectifier

Base-10 logarithm rectification `log10(x)`, MATLAB's `Rectification="log"`.

See also [`Nlog`](@ref), [`CubicRoot`](@ref), [`Db`](@ref).
"""
struct Mlog <: AbstractRectifier end

"""
    Nlog <: AbstractRectifier

Natural logarithm rectification `log(x)` (HTK, Kaldi, ETSI, `python_speech_features`).

See also [`Mlog`](@ref), [`CubicRoot`](@ref), [`Db`](@ref).
"""
struct Nlog <: AbstractRectifier end

"""
    CubicRoot <: AbstractRectifier

Cubic-root rectification `cbrt(x)`, MATLAB's `Rectification="cubic-root"`.

See also [`Mlog`](@ref), [`Nlog`](@ref), [`Db`](@ref).
"""
struct CubicRoot <: AbstractRectifier end

"""
    Db <: AbstractRectifier

Decibel rectification `10 log10(x)` (librosa's `power_to_db`). Combine with
the `top_db` keyword of [`Mfcc`](@ref) to clip the dynamic range like librosa.

See also [`Mlog`](@ref), [`Nlog`](@ref), [`CubicRoot`](@ref).
"""
struct Db <: AbstractRectifier end

@inline rectifier(::Type{Mlog}, x::T) where {T<:AbstractFloat} = mlog(x)
@inline rectifier(::Type{Nlog}, x::T) where {T<:AbstractFloat} = nlog(x)
@inline rectifier(::Type{CubicRoot}, x::T) where {T<:AbstractFloat} = cubic_root(x)
@inline rectifier(::Type{Db}, x::T) where {T<:AbstractFloat} = db(x)

# ---------------------------------------------------------------------------------------- #
#                                      rectifications                                      #
# ---------------------------------------------------------------------------------------- #
# Each rectification has two methods:
#   rect(x)    scalar form, applied element-wise to the bands by `cepstrum`
#   rect(x, y) scaled, broadcast form `x .* rect.(y)` for an array `y`

# base-10 logarithm, MATLAB's `Rectification="log"`
@inline mlog(x::T) where {T<:AbstractFloat} = log10(x)
@inline mlog(x::T, y::AbstractArray{T}) where {T<:AbstractFloat} = x * log10.(y)

# natural logarithm (HTK, Kaldi, ETSI, python_speech_features)
@inline nlog(x::T) where {T<:AbstractFloat} = log(x)
@inline nlog(x::T, y::AbstractArray{T}) where {T<:AbstractFloat} = x * log.(y)

# cubic root, MATLAB's `Rectification="cubic-root"`
@inline cubic_root(x::T) where {T<:AbstractFloat} = cbrt(x)
@inline cubic_root(x::T, y::AbstractArray{T}) where {T<:AbstractFloat} = x * cbrt.(y)

# decibel `10 log10(x)`, librosa's `power_to_db`
@inline db(x::T) where {T<:AbstractFloat} = 10 * log10(x)
@inline db(x::T, y::AbstractArray{T}) where {T<:AbstractFloat} = x * (10 .* log10.(y))
