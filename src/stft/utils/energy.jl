# ---------------------------------------------------------------------------------------- #
#                                      energy source                                       #
# ---------------------------------------------------------------------------------------- #
# Energy sources are singleton types passed as `energy_source=` to `Mfcc` / `Gtcc`;
# they select the `energy_vec` method that produces one energy value per frame.
"""
    RawEnergy <: AbstractEnergySource

Energy source that uses the energy of the raw signal, `sum(x.^2)` per frame,
computed after DC removal and before pre-emphasis and windowing
(HTK `RAWENERGY=T`, Kaldi `raw_energy=true`). Default `energy_source` of
[`Mfcc`](@ref Mfcc(::AbstractSpectrogram)).

```julia
mfcc = Mfcc(mel; energy_source=RawEnergy, energy_mode=Append)
```
"""
struct RawEnergy <: AbstractEnergySource end

"""
    SpecEnergy <: AbstractEnergySource

Energy source that sums the bins of the front-end spectrum (the
[`Stft`](@ref) the band spectrogram was built from) for every frame
(python_speech_features `appendEnergy`).

```julia
mfcc = Mfcc(mel; energy_source=SpecEnergy, energy_mode=Replace)
```
"""
struct SpecEnergy <: AbstractEnergySource end

# energy_vec(source, s) -> Vector{T}: one energy value per frame of `s`, linear scale
# (the log is taken later, in `place_energy`)

# RawEnergy: `get_energy` forwards down the parent chain to the `Frames`,
# which compute the energy from the raw signal (see `get_energy(::Frames)`)
energy_vec(::Type{RawEnergy}, s::AbstractAudioSpectrum{T}) where {T<:AbstractFloat} =
    get_energy(s)

# SpecEnergy: sum over the frequency bins of the underlying Stft
function energy_vec(
    ::Type{SpecEnergy},
    s::AbstractAudioSpectrum{T}
) where {T<:AbstractFloat}
    vec(sum(get_spec(get_frontend(s)), dims=2)) # Stft is frames x bins, sum each row
end

# walk the parent chain (e.g. MelSpec → Stft) down to the Stft it was computed from
@inline get_frontend(s::Stft) = s
@inline get_frontend(s::AbstractAudioSpectrum) = get_frontend(get_parent(s))

# ---------------------------------------------------------------------------------------- #
#                                         energy                                           #
# ---------------------------------------------------------------------------------------- #
# Append: stack the log energy below the coefficients, as a 1 x frames row
function place_energy(
    energy_source::Type{<:AbstractEnergySource},
    energy_floor::T,
    s::AbstractAudioSpectrum{T},
    c::Matrix{T}
) where {T<:AbstractFloat}
    e = energy_vec(energy_source, s)
    log_e = [log(max(v, energy_floor)) for v in e]
    return vcat(c, permutedims(log_e))
end

# ---------------------------------------------------------------------------------------- #
#                                      split energy                                        #
# ---------------------------------------------------------------------------------------- #
# Append: the energy is the last column
split_energy(c::AbstractMatrix{T}) where {T<:AbstractFloat} =
    c[:, end], c[:, 1:end-1]

