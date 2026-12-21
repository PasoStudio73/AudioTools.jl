# ---------------------------------------------------------------------------------------- #
#                                      energy source                                       #
# ---------------------------------------------------------------------------------------- #
# Energy sources are singleton types passed as `source=` to `Energy`; they select the
# `energy_vec` method that produces one energy value per frame.
"""
    RawEnergy <: AbstractEnergySource

Energy source that uses the energy of the raw signal, `sum(x.^2)` per frame,
computed after DC removal and before pre-emphasis and windowing
(HTK `RAWENERGY=T`, Kaldi `raw_energy=true`). Default `source` of
[`Energy`](@ref Energy(::AbstractAudioSpectrum)).

```julia
energy = Energy(mel; source=RawEnergy)
```
"""
struct RawEnergy <: AbstractEnergySource end

"""
    SpecEnergy <: AbstractEnergySource

Energy source that sums the bins of the front-end spectrum (the
[`Stft`](@ref) the input was built from) for every frame
(python_speech_features `appendEnergy`).

```julia
energy = Energy(mel; source=SpecEnergy)
```
"""
struct SpecEnergy <: AbstractEnergySource end

# ---------------------------------------------------------------------------------------- #
#                                       energy setup                                       #
# ---------------------------------------------------------------------------------------- #
"""
    EnergySetup{T,E} <: AbstractSetup{T}

Parameters an [`Energy`](@ref) was computed with, stored in its `setup` field.
Every field and type parameter mirrors the keyword of the same name in
[`Energy`](@ref Energy(::AbstractAudioSpectrum)).

# Type parameters
- `T<:AbstractFloat`: element type of the energy
- `E<:AbstractEnergySource`: where the energy comes from
  ([`RawEnergy`](@ref) or [`SpecEnergy`](@ref)), keyword `source`

# Fields
- `sr::Int`: sample rate of the source audio, in Hz
- `floor::T`: floor applied to the energy before its log

    EnergySetup{T}(sr; kwargs...)

Keyword constructor; the keywords and their defaults are those of
[`Energy`](@ref Energy(::AbstractAudioSpectrum)).
"""
struct EnergySetup{T<:AbstractFloat, E<:AbstractEnergySource} <: AbstractSetup{T}
    sr::Int
    floor::T

    # `source` becomes the type parameter E; `floor` is converted to T
    function EnergySetup{T}(
        sr::Int;
        source::Type{<:AbstractEnergySource}=RawEnergy,
        floor::Real=eps(T)
    ) where {T<:AbstractFloat}
        new{T,source}(sr, floor)
    end
end

# ---------------------------------------------------------------------------------------- #
#                                   energy setup getters                                   #
# ---------------------------------------------------------------------------------------- #
# Internal: one getter per field and type parameter of `EnergySetup`;
# `get_energy_source` returns the E type.
@inline get_energy_source(::EnergySetup{T,E}) where {T,E} = E

@inline get_sr(s::EnergySetup) = s.sr
@inline get_floor(s::EnergySetup) = s.floor

# ---------------------------------------------------------------------------------------- #
#                                      energy struct                                       #
# ---------------------------------------------------------------------------------------- #
"""
    Energy{T,S} <: AbstractAudioSpectrum{T}

Natural-log frame energy, one value per frame: the energy term that HTK, Kaldi and
python_speech_features combine with the cepstral coefficients. Build one with
[`Energy(s; kwargs...)`](@ref Energy(::AbstractAudioSpectrum)).

# Type parameters
- `T<:AbstractFloat`: element type of the energy
- `S<:AbstractAudioSpectrum`: type of the spectrum it was computed from
  (an [`Stft`](@ref) or a band spectrogram built on one)

# Fields
- `energy::Vector{T}`: the log energy of every frame
- `parent::S`: the spectrum it was computed from
- `setup::EnergySetup`: the parameters used, see [`EnergySetup`](@ref)
"""
struct Energy{T<:AbstractFloat, S<:AbstractAudioSpectrum} <: AbstractAudioSpectrum{T}
    energy::Vector{T}
    parent::S
    setup::EnergySetup{T}
end

"""
    Energy(s::AbstractAudioSpectrum; kwargs...) -> Energy

Natural-log energy of every frame of `s`, an [`Stft`](@ref) or any spectrum built
on one (e.g. a [`MelSpec`](@ref)): `log(max(e, floor))`, with `e` the frame energy
taken from `source`.

# Keyword Arguments
- `source=RawEnergy`: [`RawEnergy`](@ref) (frame energy of the raw signal) or
  [`SpecEnergy`](@ref) (sum of the front-end spectrum bins)
- `floor::Real=eps(T)`: floor for the energy before its log

# Examples
```julia
stft   = Stft(audio; winsize=512, winstep=256)
energy = Energy(stft)                       # HTK / Kaldi raw energy
energy = Energy(stft; source=SpecEnergy)    # python_speech_features
```
"""
function Energy(s::AbstractAudioSpectrum{T}; kwargs...) where {T<:AbstractFloat}
    setup = EnergySetup{T}(get_sr(s); kwargs...)
    # function barrier: specializes `log_energy` on the source type E
    Energy{T,typeof(s)}(log_energy(s, setup), s, setup)
end

# ---------------------------------------------------------------------------------------- #
#                                          methods                                         #
# ---------------------------------------------------------------------------------------- #
Base.eltype(::Energy{T}) where T = T
Base.length(e::Energy) = length(e.energy)

# Internal getters: log energy per frame, parameters, sample rate and source spectrum
@inline get_data(e::Energy) = e.energy
@inline get_spec(e::Energy) = e.energy
@inline get_setup(e::Energy) = e.setup
@inline get_sr(e::Energy) = get_sr(e.setup)
@inline get_parent(e::Energy) = e.parent

# ---------------------------------------------------------------------------------------- #
#                                         base show                                        #
# ---------------------------------------------------------------------------------------- #
function Base.show(io::IO, e::Energy{T,S}) where {T,S}
    print(io, "Energy{$(nameof(S)),$T}($(length(e)) frames, " *
        "source=$(nameof(get_energy_source(e.setup))))")
end

function Base.show(io::IO, ::MIME"text/plain", e::Energy{T,S}) where {T,S}
    println(io, "Energy{$(nameof(S)),$T}")
    println(io, "  Frames:      $(length(e))")
    println(io, "  Sample rate: $(get_sr(e)) Hz")
    println(io, "  Source:      $(nameof(get_energy_source(e.setup)))")
    print(io,   "  Floor:       $(get_floor(e.setup))")
end

# ---------------------------------------------------------------------------------------- #
#                                        log energy                                        #
# ---------------------------------------------------------------------------------------- #
# kernel: compiled once per (T, E); floors the linear energy and takes its natural log
function log_energy(
    s::AbstractAudioSpectrum{T},
    setup::EnergySetup{T,E}
) where {T<:AbstractFloat,E<:AbstractEnergySource}
    floor = get_floor(setup)
    return T[log(max(v, floor)) for v in energy_vec(E, s)]
end

# energy_vec(source, s) -> Vector{T}: one energy value per frame of `s`, linear scale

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
