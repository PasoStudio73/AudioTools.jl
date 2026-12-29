# ---------------------------------------------------------------------------------------- #
#                            spectrum and window normalizations                            #
# ---------------------------------------------------------------------------------------- #
"""
    Power <: AbstractNormalization

Power spectrum: every complex FFT value `z` becomes `|z|²`. Pass the type itself,
`spectrum=Power`, to [`Stft`](@ref) (the default).
"""
struct Power <: AbstractNormalization end

"""
    Magnitude <: AbstractNormalization

Magnitude spectrum: every complex FFT value `z` becomes `|z|`. Pass the type itself,
`spectrum=Magnitude`, to [`Stft`](@ref).
"""
struct Magnitude <: AbstractNormalization end

"""
    WinPower <: AbstractNormalization

Window normalization of a [`Power`](@ref) spectrum: every value is divided by
`sum(w)^2`, with `w` the analysis window.
"""
struct WinPower <: AbstractNormalization end

"""
    WinMagnitude <: AbstractNormalization

Window normalization of a [`Magnitude`](@ref) spectrum: every value is divided by
`sum(w)`, with `w` the analysis window.
"""
struct WinMagnitude <: AbstractNormalization end

normalize(::Type{Power}, z::Complex{T}) where {T<:AbstractFloat} = abs2(z)
normalize(::Type{Magnitude}, z::Complex{T}) where {T<:AbstractFloat} = abs(z)

win_norm(::Type{WinPower}, f::T, w::Vector{T}) where {T<:AbstractFloat} = f / sum(w)^2
win_norm(::Type{WinMagnitude}, f::T, w::Vector{T}) where {T<:AbstractFloat} = f / sum(w)