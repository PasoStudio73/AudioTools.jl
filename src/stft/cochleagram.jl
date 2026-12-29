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

# ---------------------------------------------------------------------------------------- #
#                                          setup                                           #
# ---------------------------------------------------------------------------------------- #
struct CochleagramSetup{T<:AbstractFloat} <: AbstractSetup{T}
    sr::Int
    frequency_resolution::Float64
    forward_masking_time::Float64
    unit::Symbol
end

# ---------------------------------------------------------------------------------------- #
#                                         struct                                           #
# ---------------------------------------------------------------------------------------- #
"""
    Cochleagram{T,F} <: AbstractSpectrogram

Praat's cochleagram of a front end: the excitation pattern of every frame on Praat's
bark scale, with forward masking. `F` is the front-end type. Build one with
[`Cochleagram(stft; kwargs...)`](@ref Cochleagram(::Stft)).
"""
struct Cochleagram{T<:AbstractFloat,F} <: AbstractSpectrogram{T}
    spec::Matrix{T}
    bark::Vector{T}
    parent::F
    setup::CochleagramSetup{T}
end

# ---------------------------------------------------------------------------------------- #
#                                         methods                                          #
# ---------------------------------------------------------------------------------------- #
Base.eltype(::Cochleagram{T}) where {T} = T

# bands × frames, like the filterbank spectrograms; `get_data` is frames × bands
@inline get_spec(c::Cochleagram) = c.spec
@inline get_data(c::Cochleagram) = c.spec'
# band centres in Hz, and in bark
@inline get_freq(c::Cochleagram{T}) where {T} = T[unwarp(PraatBark, b) for b in c.bark]
@inline get_bark(c::Cochleagram) = c.bark
@inline get_energy(c::Cochleagram) = get_energy(c.parent)
@inline get_setup(c::Cochleagram) = c.setup
@inline get_sr(c::Cochleagram) = c.setup.sr
@inline get_nbands(c::Cochleagram) = length(c.bark)
@inline get_parent(c::Cochleagram) = c.parent

# the spectral descriptors take it as it is stored (bands × frames)
_bins_frames(c::Cochleagram) = get_spec(c)

function Base.show(io::IO, c::Cochleagram{T,F}) where {T,F}
    nbands, nframes = size(c.spec)
    print(io, "Cochleagram{$(nameof(F)),$T}($nframes frames x $nbands bands of " *
        "$(c.setup.frequency_resolution) bark, $(c.setup.unit))")
end

function Base.show(io::IO, ::MIME"text/plain", c::Cochleagram{T,F}) where {T,F}
    nbands, nframes = size(c.spec)
    println(io, "Cochleagram{$(nameof(F)),$T}")
    println(io, "  Frames:          $nframes")
    println(io, "  Bands:           $nbands of $(c.setup.frequency_resolution) bark")
    println(io, "  Sample rate:     $(c.setup.sr) Hz")
    println(io, "  Forward masking: $(c.setup.forward_masking_time) s")
    print(io,   "  Unit:            $(c.setup.unit)")
end

# ---------------------------------------------------------------------------------------- #
#                                          core                                            #
# ---------------------------------------------------------------------------------------- #
# Praat's Sound_to_Cochleagram from the per-frame squared magnitudes `P` (bins × frames,
# |X dx|², bin 1 at 0 Hz, bin width `df`) at time step `dt`: the bands × frames phon
# matrix. The excitation of every frame is added to the previous frame's, damped by
# exp(-dt / masking), and the result is scaled by 1 - damping.
function _pr_cochleagram(P::AbstractMatrix{T}, df::Float64, dbark::Float64, dt::Float64,
    masking::Float64) where {T<:AbstractFloat}
    plan = _PrExcitationPlan(T, T(dbark), df) # TODO è in loudness spostalo e cava qui Float64
    nbands = min(ceil(Int, 25.6 / dbark - 0.5), plan.nbark)
    nframes = size(P, 2)
    damping = T(masking > 0 ? exp(-dt / masking) : 0.0)
    integration_correction = one(T) - damping
    excitation = zeros(T, plan.nbark)
    value = zeros(T, nbands, nframes)
    for t in 1:nframes
        _pr_excitation!(excitation, plan, view(P, :, t), df)
        @inbounds for b in 1:nbands
            previous = t > 1 ? damping * value[b, t-1] : zero(T)
            value[b, t] = excitation[b] + previous
        end
    end
    value .*= integration_correction
    return value, nbands
end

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

# References
- P. Boersma and D. Weenink, *Praat: doing phonetics by computer*,
  `Sound: To Cochleagram...`.
"""
function Cochleagram(
    s::Stft{T};
    frequency_resolution::Real=0.1,
    forward_masking_time::Real=0.03,
    unit::Symbol=:phon
) where {T<:AbstractFloat}
    _pr_check_resolution(frequency_resolution)
    forward_masking_time ≥ 0 && isfinite(forward_masking_time) || throw(ArgumentError(
        "forward_masking_time must be ≥ 0 and finite, got $forward_masking_time"))
    unit in (:phon, :sone) || throw(ArgumentError("unit must be :phon or :sone, " *
        "got :$unit"))
    dbark = Float64(frequency_resolution)
    P, df = frame_power(get_sr(s), s)
    dt = get_winstep(s) / get_sr(s)
    value, nbands = _pr_cochleagram(P, df, dbark, dt, Float64(forward_masking_time))
    unit === :sone && (value .= exp2.((value .- T(40)) ./ T(10)))
    bark = T[(i - 0.5) * dbark for i in 1:nbands]
    setup = CochleagramSetup{T}(get_sr(s), dbark, Float64(forward_masking_time), unit)
    return Cochleagram{T,typeof(s)}(value, bark, s, setup)
end
