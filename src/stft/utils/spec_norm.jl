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

normalize(::Type{Power}, z::Complex{T}) where {T<:AbstractFloat} = abs2(z)
normalize(::Type{Magnitude}, z::Complex{T}) where {T<:AbstractFloat} = abs(z)

win_norm(::Type{Power}, f::T, w::Vector{T}) where {T<:AbstractFloat} = f / sum(w)^2
win_norm(::Type{Magnitude}, f::T, w::Vector{T}) where {T<:AbstractFloat} = f / sum(w)