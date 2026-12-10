# ---------------------------------------------------------------------------------------- #
#                                      energy source                                       #
# ---------------------------------------------------------------------------------------- #
struct RawEnergy <: AbstractEnergySource end
struct SpecEnergy <: AbstractEnergySource end

"""
    raw_energy(s) -> Vector

Per-frame energy of the raw signal, `sum(x.^2)` before pre-emphasis and
windowing (HTK `RAWENERGY=T`, Kaldi `raw_energy=true`). Pass as
`energy=raw_energy` to [`Mfcc`](@ref).
"""
energy_vec(::Type{RawEnergy}, s::AbstractAudioSpectrum{T}) where {T<:AbstractFloat} =
    get_energy(s)

"""
    spectrum_energy(s) -> Vector

Per-frame energy taken as the sum of the front-end spectrum bins
(python_speech_features `appendEnergy`). Pass as `energy=spectrum_energy`
to [`Mfcc`](@ref).
"""
function energy_vec(
    ::Type{SpecEnergy},
    s::AbstractAudioSpectrum{T}
) where {T<:AbstractFloat}
    parent = get_parent(s)
    frontend = parent isa AbstractFrame ? s : get_frontend(parent)
    vec(sum(get_spec(frontend), dims=1))
end

# ---------------------------------------------------------------------------------------- #
#                                         energy                                           #
# ---------------------------------------------------------------------------------------- #
struct NoEnergy <: AbstractEnergyMethod end
struct Replace <: AbstractEnergyMethod end
struct Append <: AbstractEnergyMethod end
struct Prepend <: AbstractEnergyMethod end

@inline place_energy(
    ::Type{NoEnergy},
    ::Type{<:AbstractEnergySource},
    ::AbstractAudioSpectrum{T},
    c::Matrix{T}
) where {T<:AbstractFloat} = c

function place_energy(
    ::Type{Replace},
    energy_source::Type{<:AbstractEnergySource},
    s::AbstractAudioSpectrum{T},
    c::Matrix{T}
) where {T<:AbstractFloat}
    e = energy_vec(energy_source, s)
    log_e = [log(max(v, eps(T))) for v in e]
    return c[1, :] .= log_e
end

function place_energy(
    ::Type{Append},
    energy_source::Type{<:AbstractEnergySource},
    s::AbstractAudioSpectrum{T},
    c::Matrix{T}
) where {T<:AbstractFloat}
    e = energy_vec(energy_source, s)
    log_e = [log(max(v, eps(T))) for v in e]
    return vcat(c, permutedims(log_e))
end

function place_energy(
    ::Type{Prepend},
    energy_source::Type{<:AbstractEnergySource},
    s::AbstractAudioSpectrum{T},
    c::Matrix{T}
) where {T<:AbstractFloat}
    e = energy_vec(energy_source, s)
    log_e = [log(max(v, eps(T))) for v in e]
    return vcat(permutedims(log_e), c)
end

