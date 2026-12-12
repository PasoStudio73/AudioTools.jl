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
# Energy methods are singleton types passed as `energy_mode=` to `Mfcc` / `Gtcc`; they
# select the `place_energy` method that combines the log energy with the coefficients.
"""
    NoEnergy <: AbstractEnergyMethod

Energy mode that adds no energy term: the cepstrum keeps exactly `ncoeffs`
rows (MATLAB `LogEnergy="Ignore"`).

```julia
mfcc = Mfcc(mel; ncoeffs=13, energy_mode=NoEnergy)   # 13 x frames
```
"""
struct NoEnergy <: AbstractEnergyMethod end

"""
    Replace <: AbstractEnergyMethod

Energy mode that overwrites the first coefficient (C0, or whichever
coefficient `first` selects) with the log energy (Kaldi, python_speech_features,
MATLAB `LogEnergy="Replace"`). The number of rows stays `ncoeffs`.

```julia
mfcc = Mfcc(mel; ncoeffs=13, energy_mode=Replace)    # 13 x frames
```
"""
struct Replace <: AbstractEnergyMethod end

"""
    Append <: AbstractEnergyMethod

Energy mode that adds the log energy as an extra last row (HTK `_E`).
Default `energy_mode` of [`Mfcc`](@ref Mfcc(::AbstractSpectrogram)).

```julia
mfcc = Mfcc(mel; ncoeffs=13, energy_mode=Append)     # 14 x frames, energy last
```
"""
struct Append <: AbstractEnergyMethod end

"""
    Prepend <: AbstractEnergyMethod

Energy mode that adds the log energy as an extra first row (MATLAB
`LogEnergy="Append"`, audioFlux `CepstralEnergyType.APPEND`).

```julia
mfcc = Mfcc(mel; ncoeffs=13, energy_mode=Prepend)    # 14 x frames, energy first
```
"""
struct Prepend <: AbstractEnergyMethod end

# place_energy(mode, source, energy_floor, s, c) -> Matrix{T}
# Combine the cepstral coefficients `c` (ncoeffs x frames) with the natural-log energy
# of `s` taken from `source`. The energy is floored at `energy_floor` before the log, so
# silent frames give `log(energy_floor)` instead of `-Inf`. `Replace` modifies `c` in place.

# NoEnergy: return the coefficients untouched, without computing the energy
@inline place_energy(
    ::Type{NoEnergy},
    ::Type{<:AbstractEnergySource},
    ::T,
    ::AbstractAudioSpectrum{T},
    c::Matrix{T}
) where {T<:AbstractFloat} = c

# Replace: overwrite the first row with the log energy
function place_energy(
    ::Type{Replace},
    energy_source::Type{<:AbstractEnergySource},
    energy_floor::T,
    s::AbstractAudioSpectrum{T},
    c::Matrix{T}
) where {T<:AbstractFloat}
    e = energy_vec(energy_source, s)
    log_e = [log(max(v, energy_floor)) for v in e]
    c[1, :] .= log_e
    return c
end

# Append: stack the log energy below the coefficients, as a 1 x frames row
function place_energy(
    ::Type{Append},
    energy_source::Type{<:AbstractEnergySource},
    energy_floor::T,
    s::AbstractAudioSpectrum{T},
    c::Matrix{T}
) where {T<:AbstractFloat}
    e = energy_vec(energy_source, s)
    log_e = [log(max(v, energy_floor)) for v in e]
    return vcat(c, permutedims(log_e))
end

# Prepend: stack the log energy above the coefficients, as a 1 x frames row
function place_energy(
    ::Type{Prepend},
    energy_source::Type{<:AbstractEnergySource},
    energy_floor::T,
    s::AbstractAudioSpectrum{T},
    c::Matrix{T}
) where {T<:AbstractFloat}
    e = energy_vec(energy_source, s)
    log_e = [log(max(v, energy_floor)) for v in e]
    return vcat(permutedims(log_e), c)
end
