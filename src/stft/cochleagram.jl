# ---------------------------------------------------------------------------------------- #
#                                     praat cochleagram                                    #
# ---------------------------------------------------------------------------------------- #
# Praat's cochleagram (`Sound: To Cochleagram...`, Sound_to_Cochleagram in
# Cochleagram.cpp), ported from JuliaPraat (cochleagram.jl) onto the AudioTools front
# end: the excitation pattern of every frame of an `Stft` (the core of loudness.jl), with
# Praat's forward masking, as a band spectrogram next to MelSpec, BarkSpec and ErbSpec.
#
# Praat frames the sound itself (30 ms Hann windows every 10 ms, centred in the sound);
# here the frames, window and step are those of the Stft. With frames equal to Praat's the
# values are Praat's.

# Praat's forward masking of the excitation `phon` (block × bands) of the consecutive
# `frames`, into those columns of `spec` (bands × frames): every frame adds the previous
# column of `spec` times `damping`. The previous block must already be in `spec`.
function forward_masking!(
    spec::AbstractMatrix{T},
    phon::AbstractMatrix{T},
    frames::UnitRange{Int},
    damping::T
) where {T<:AbstractFloat}
    @inbounds for (row, t) in enumerate(frames)
        @simd for b in axes(spec, 1)
            previous = t > 1 ? damping * spec[b, t-1] : zero(T)
            spec[b, t] = phon[row, b] + previous
        end
    end

    return spec
end

# phon to sones per bark, in place; a loop, because a broadcast of `simd_exp2` is slower
function phon_to_sone!(spec::AbstractMatrix{T}) where {T<:AbstractFloat}
    @inbounds @simd for i in eachindex(spec)
        spec[i] = simd_exp2((spec[i] - 40) / 10)
    end

    return spec
end

# ---------------------------------------------------------------------------------------- #
#                                          setup                                           #
# ---------------------------------------------------------------------------------------- #
struct CochleagramSetup{T<:AbstractFloat} <: AbstractSetup{T}
    sr::Int
    frequency_resolution::T
    forward_masking_time::T
    unit::Symbol

    function CochleagramSetup{T}(
        sr::Int;
        frequency_resolution::Real=0.1,
        forward_masking_time::Real=0.03,
        unit::Symbol=:phon
    ) where {T<:AbstractFloat}
        frequency_resolution > 0 || throw(ArgumentError(
            "frequency_resolution must be positive, got $frequency_resolution"))
        forward_masking_time ≥ 0 && isfinite(forward_masking_time) || throw(ArgumentError(
            "forward_masking_time must be ≥ 0 and finite, got $forward_masking_time"))
        unit in (:phon, :sone) || throw(ArgumentError(
            "unit must be :phon or :sone, got :$unit"))
        new{T}(sr, frequency_resolution, forward_masking_time, unit)
    end
end

@inline get_frequency_resolution(s::CochleagramSetup) = s.frequency_resolution
@inline get_forward_masking_time(s::CochleagramSetup) = s.forward_masking_time
@inline get_unit(s::CochleagramSetup) = s.unit

# ---------------------------------------------------------------------------------------- #
#                                       cochleagram                                        #
# ---------------------------------------------------------------------------------------- #
"""
    Cochleagram(stft::Stft; frequency_resolution=0.1, forward_masking_time=0.03,
                unit=:phon) -> Cochleagram

Praat's cochleagram (`Sound: To Cochleagram...`) of the frames of a power `Stft`:
the excitation pattern of every frame (its spectrum in Pa/Hz summed into bands of
`frequency_resolution` bark on Praat's bark scale, [`PraatBark`](@ref), up to 25.6 bark,
convolved with an auditory masking filter and converted to loudness level), with forward
masking: every frame adds the previous frame's pattern damped by
`exp(-dt / forward_masking_time)` (`dt` the hop of the front end; 0 for none), and the
sum is scaled by one minus that factor.

`unit = :phon` keeps Praat's loudness level per band; `unit = :sone` converts it to
specific loudness, `2^((phon - 40) / 10)` sones per band, a linear quantity whose
logarithm ([`Mfcc`](@ref) with `Mlog`, `Nlog` or `Db`) is the phon pattern up to scale
and offset: use it to compute cepstra.

The frames, window and hop are those of `stft` (Praat's cochleagram uses 30 ms Hann
windows every 10 ms). Forward masking runs over consecutive frames: after a voice activity
selection it bridges the removed frames.

!!! warning
    `stft` should be the [`Stft`](@ref) of a signal in Pa, with `spectrum=Power` (the
    default). This is not checked: a magnitude spectrum gives wrong values without an
    error.

# Examples
```julia
stft  = Stft(audio)                     # spectrum=Power
coch  = Cochleagram(stft)
sones = Cochleagram(stft; unit=:sone)   # for Mfcc
```

# References
- P. Boersma and D. Weenink, *Praat: doing phonetics by computer*,
  `Sound: To Cochleagram...`.
"""
struct Cochleagram{T<:AbstractFloat,S<:AbstractSpectrogram{T}} <: AbstractSpectrogram{T}
    spec::Matrix{T}
    bark::Vector{T}
    parent::S
    setup::CochleagramSetup{T}
end

function Cochleagram(
    setup::CochleagramSetup{T},
    stft::Stft{T}
) where {T<:AbstractFloat}
    delta_bark = get_frequency_resolution(setup)
    masking = get_forward_masking_time(setup)
    plan = ExcitationPlan(delta_bark, stft)

    power = get_spec(stft) # frames × bins
    nframes = size(power, 1)
    nbands = min(ceil(Int, 25.6 / delta_bark - 0.5), plan.nbark)
    dt = get_winstep(stft) / get_sr(stft)
    damping = T(masking > 0 ? exp(-dt / masking) : 0.0)

    block = min(LOUDNESS_BLOCK, nframes)
    phon = Matrix{T}(undef, block, plan.nbark)
    bands = Matrix{T}(undef, block, length(plan.bins))
    spec = Matrix{T}(undef, nbands, nframes)

    # Blocks of frames, as in `Loudness`. They run in order: the masking of a block starts
    # from the last frame of the previous one.
    @views for frames in Iterators.partition(1:nframes, LOUDNESS_BLOCK)
        rows = 1:length(frames)
        excitation!(phon[rows, :], bands[rows, :], plan, power[frames, :])
        forward_masking!(spec, phon[rows, :], frames, damping)
    end

    spec .*= one(T) - damping
    get_unit(setup) === :sone && phon_to_sone!(spec)
    bark = T[(i - 0.5) * delta_bark for i in 1:nbands]

    return Cochleagram{T,typeof(stft)}(spec, bark, stft, setup)
end

@inline Cochleagram(stft::Stft{T}; kwargs...) where {T<:AbstractFloat} =
    Cochleagram(CochleagramSetup{T}(get_sr(stft); kwargs...), stft)

# ---------------------------------------------------------------------------------------- #
#                                         methods                                          #
# ---------------------------------------------------------------------------------------- #
Base.eltype(::Cochleagram{T}) where {T} = T

# bands × frames, like the filterbank spectrograms; `get_data` is frames × bands
@inline get_spec(c::Cochleagram) = c.spec
@inline get_data(c::Cochleagram) = c.spec'
# band centres in Hz
@inline get_freq(c::Cochleagram{T}) where {T} = T[unwarp(PraatBark, b) for b in c.bark]
@inline get_energy(c::Cochleagram) = get_energy(c.parent)
@inline get_sr(c::Cochleagram) = c.setup.sr
@inline get_parent(c::Cochleagram) = c.parent

# ---------------------------------------------------------------------------------------- #
#                                        base show                                         #
# ---------------------------------------------------------------------------------------- #
function Base.show(io::IO, c::Cochleagram{T,S}) where {T,S}
    nbands, nframes = size(c.spec)
    print(io, "Cochleagram{$(nameof(S)),$T}($nframes frames x $nbands bands of " *
        "$(c.setup.frequency_resolution) bark, $(c.setup.unit))")
end

function Base.show(io::IO, ::MIME"text/plain", c::Cochleagram{T,S}) where {T,S}
    nbands, nframes = size(c.spec)
    println(io, "Cochleagram{$(nameof(S)),$T}")
    println(io, "  Frames:          $nframes")
    println(io, "  Bands:           $nbands of $(c.setup.frequency_resolution) bark")
    println(io, "  Sample rate:     $(c.setup.sr) Hz")
    println(io, "  Forward masking: $(c.setup.forward_masking_time) s")
    print(io,   "  Unit:            $(c.setup.unit)")
end
