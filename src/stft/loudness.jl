# ---------------------------------------------------------------------------------------- #
#                                 praat excitation, loudness                               #
# ---------------------------------------------------------------------------------------- #
# Praat's excitation pattern (`Spectrum: To Excitation...`, Spectrum_to_Excitation.cpp,
# Excitation.cpp) and its loudness (`Excitation: Get loudness`), ported from JuliaPraat
# (excitation.jl, utils/scales.jl). The power spectrum is summed into bands of `dbark`
# on Praat's bark scale (`PraatBark`), convolved with an auditory masking filter and
# converted to loudness level (phon) per place on the basilar membrane; the loudness in
# sones is `dbark Σ 2^((phon - 40) / 10)`.
#
# Two front ends: `excitation_praat`, Praat's analysis of the whole sound (one FFT), and
# the spectral descriptor `Loudness`, the loudness of every frame of an `Stft` or
# `LinSpec`, as Praat's cochleagram computes it per frame (without forward masking).

# ---------------------------------------------------------------------------------------- #
#                                     excitation core                                      #
# ---------------------------------------------------------------------------------------- #
# Bands and masking filter of an excitation pattern for band width `dbark` and spectrum
# bin width `df`, with the scratch memory of `_pr_excitation!`.
# - `filter`: masking filter of `nbark` taps, centred at tap `nbark ÷ 2`
# - `rfreqs`: band edges in Hz (`nbark + 1`); `ifreqs`: the bin nearest to each edge
#   (bin 1 at 0 Hz)
# - `insig`: energy per band; `outsig`: the energies convolved with the filter
struct _PrExcitationPlan{T<:AbstractFloat}
    dbark::T
    nbark::Int
    filter::Vector{T}
    rfreqs::Vector{T}
    ifreqs::Vector{Int}
    insig::Vector{T}
    outsig::Vector{T}
end

function _PrExcitationPlan(::Type{T}, dbark::T, df::Float64) where {T<:AbstractFloat}
    nbark = floor(Int, 25.6 / dbark + 0.5)
    half = nbark ÷ 2
    filter = Vector{T}(undef, nbark)
    for i in 1:nbark
        bark = dbark * (i - half) + 0.474
        filter[i] = T(10.0^(1.581 + 0.75 * bark - 1.75 * sqrt(1 + bark * bark)))
    end
    rfreqs = [unwarp(PraatBark, dbark * (i - 1)) for i in 1:nbark+1]
    ifreqs = [floor(Int, f / df + 1.0 + 0.5) for f in rfreqs]
    return _PrExcitationPlan{T}(dbark, nbark, filter, rfreqs, ifreqs, zeros(T, nbark),
        zeros(T, 2nbark))
end

# Praat's per-frame squared magnitudes `|X dx|²` of a power spectrogram, bin 1 at 0 Hz,
# as a (full bins × frames) matrix, and the bin width. An Stft holds `|X|²`; a LinSpec
# holds `2|X|²` for every bin but DC and Nyquist (taken as doubled too) and may cover a
# part of the bins only (the others are zero).
function frame_power(
    sr::Int,
    s::AbstractSpectrogram{T}
) where {T<:AbstractFloat}
    f = get_freq(s)

    get_spectrum(s) === Power || throw(ArgumentError("Loudness needs a " *
        "power spectrum, got $(get_spectrum(s))"))
    f = get_freq(s)
    length(f) ≥ 2 || throw(ArgumentError("Loudness needs at least 2 frequency bins"))

    spec = get_spec(s) # frames × bins

    df = Float64(f[2] - f[1])
    nbins = round(Int, sr / 2 / df) + 1
    scale = T((1 / sr)^2 * (s isa LinSpec ? 0.5 : 1.0))
    f_power = zeros(T, nbins, size(spec, 1))
    @inbounds for (j, fj) in enumerate(f)
        k = round(Int, fj / df) + 1
        1 ≤ k ≤ nbins || continue
        for t in axes(spec, 1)
            f_power[k, t] = spec[t, j] * scale
        end
    end
    return f_power, df
end

# Praat's NUMsoundPressureToPhon: the loudness level (phon) of the pressure `p` (Pa) at
# `bark`; NaN for a zero pressure.
function _pr_sound_pressure_to_phon(p::T, bark::T) where {T<:AbstractFloat}
    (p ≤ 0 || bark < 0) && return T(NaN)
    result = T(20) * log10(p / T(2.0e-5))
    # equal-loudness correction below 90 dB and 8 bark
    if result < 90 && bark < 8
        result -= ((T(90) - result) * (T(8) - bark))^2 / T(2500)
    end
    # sensitivity peak around 18 bark, roll-off above 20 bark
    result += T(5) * exp(-(bark / T(3.6) - T(5))^2)
    bark > 20 && (result -= T(0.5) * (bark - T(20))^2)
    return max(result, zero(T))
end

# Praat's Spectrum_to_Excitation into `out` (phon per band) from `power[k]`, the squared
# magnitude `re² + im²` of bin `k` (bin 1 at 0 Hz) of a spectrum in Pa/Hz with bin width
# `df`. Bands with no energy get 0 phon (Praat reports them as undefined).
function _pr_excitation!(out::AbstractVector{T}, plan::_PrExcitationPlan{T},
    power::AbstractVector{T}, df::Float64) where {T<:AbstractFloat}
    nbark = plan.nbark
    nbins = length(power)
    insig, outsig = plan.insig, plan.outsig
    fill!(insig, zero(T))
    fill!(outsig, zero(T))
    # energy per band, as a density over the band's width in Hz
    @inbounds for i in 1:nbark
        low = max(1, plan.ifreqs[i])
        high = min(plan.ifreqs[i+1] - 1, nbins)
        s = zero(T)
        for j in low:high
            s += power[j]
        end
        if high ≥ low
            s *= T(2.0 * (plan.rfreqs[i+1] - plan.rfreqs[i]) / (high - low + 1) * df)
        end
        insig[i] = s
    end
    # convolution with the masking filter
    @inbounds for i in 1:nbark
        v = insig[i]
        v == 0 && continue
        for j in 1:nbark
            outsig[i+j] += v * plan.filter[j]
        end
    end
    # sound pressure to phon
    half = nbark ÷ 2
    @inbounds for i in 1:min(nbark, length(out))
        phon = _pr_sound_pressure_to_phon(sqrt(outsig[i+half]), T((i - 0.5) * plan.dbark))
        out[i] = isnan(phon) ? zero(T) : phon
    end
    return out
end

# Praat's Excitation_getLoudness: `dbark Σ 2^((phon - 40) / 10)` sones.
_pr_loudness(phon::AbstractVector{T}, dbark::T) where {T<:AbstractFloat} =
    T(dbark) * sum(p -> exp2((p - T(40)) / T(10)), phon)

_pr_check_resolution(r::Real) = r > 0 && isfinite(r) || throw(ArgumentError(
    "frequency_resolution must be positive and finite, got $r"))

# ---------------------------------------------------------------------------------------- #
#                                  praat: the whole sound                                  #
# ---------------------------------------------------------------------------------------- #
"""
    excitation_praat(data, sr::Int; frequency_resolution=0.1) -> (bark, excitation, dbark)

Praat's excitation pattern of the whole sound `data` (in Pa) at `sr` Hz
(`Sound: To Spectrum (fast)` then `Spectrum: To Excitation...`). The spectrum of the
sound, zero-padded to a power of two, is summed into bands of `frequency_resolution`
bark on Praat's bark scale ([`PraatBark`](@ref), up to 25.6 bark), convolved with an
auditory masking filter and converted to loudness level per band.

Returns a named tuple with `bark` (the band centres, `(i - 0.5) dbark`), `excitation`
(phon per band; 0 for a band without energy, which Praat reports as undefined) and
`dbark`. Its total loudness in sones is [`loudness_praat`](@ref).

# References
- f_power. Boersma and D. Weenink, *Praat: doing phonetics by computer*,
  `Spectrum: To Excitation...`, `Excitation: Get loudness`.
"""
function excitation_praat(data::AbstractVector{<:Real}, sr::Int;
    frequency_resolution::Real=0.1)
    sr > 0 || throw(ArgumentError("sampling rate sr must be positive, got $sr"))
    isempty(data) && throw(ArgumentError("data must not be empty"))
    all(isfinite, data) || throw(ArgumentError("data must be finite"))
    _pr_check_resolution(frequency_resolution)
    dbark = Float64(frequency_resolution)
    dx = 1 / sr
    # Praat's Sound_to_Spectrum (fast): DFT of the zero-padded sound times dx, real
    # first and (even length) last bins
    nfft = nextpow(2, length(data))
    padded = zeros(nfft)
    copyto!(padded, data)
    X = _pr_rfft(padded)
    nbins = length(X)
    power = Vector{Float64}(undef, nbins)
    @inbounds for k in 1:nbins
        re = real(X[k]) * dx
        im = (k == 1 || (iseven(nfft) && k == nbins)) ? 0.0 : imag(X[k]) * dx
        power[k] = re * re + im * im
    end
    df = 1 / (dx * nfft)
    plan = _PrExcitationPlan(Float64, dbark, df)
    excitation = _pr_excitation!(zeros(plan.nbark), plan, power, df)
    bark = [(i - 0.5) * dbark for i in 1:plan.nbark]
    return (; bark, excitation, dbark)
end

excitation_praat(audio::AudioFile; kwargs...) =
    excitation_praat(get_data(audio), get_sr(audio); kwargs...)

"""
    loudness_praat(e) -> Float64
    loudness_praat(data, sr::Int; frequency_resolution=0.1) -> Float64

Total loudness in sones of an excitation pattern `e` from [`excitation_praat`](@ref)
(Praat's `Excitation: Get loudness`), `dbark Σ 2^((phon - 40) / 10)`, or of the
excitation pattern of `data`. Every band counts, so silence gives `25.6 / 16 = 1.6`
sones (0 phon per band).
"""
loudness_praat(e::NamedTuple) = _pr_loudness(e.excitation, e.dbark)
loudness_praat(data::AbstractVector{<:Real}, sr::Int; kwargs...) =
    loudness_praat(excitation_praat(data, sr; kwargs...))
loudness_praat(audio::AudioFile; kwargs...) =
    loudness_praat(excitation_praat(audio; kwargs...))

# ---------------------------------------------------------------------------------------- #
#                                 descriptor: every frame                                  #
# ---------------------------------------------------------------------------------------- #
struct LoudnessSetup{T<:AbstractFloat} <: AbstractSetup{T}
    sr::Int
    frequency_resolution::T

    function LoudnessSetup{T}(
        sr::Int;
        frequency_resolution::Real=0.1
    ) where {T<:AbstractFloat}
        frequency_resolution > 0 || throw(ArgumentError(
            "frequency_resolution must be positive, got $frequency_resolution"))
        new{T}(sr, frequency_resolution)
    end
end

@descriptor Loudness LoudnessSetup """
    Loudness(spec::Union{Stft,LinSpec}; frequency_resolution=0.1) -> Loudness

Loudness of every frame in sones, by Praat's excitation pattern (see
[`excitation_praat`](@ref)): the frame's power spectrum in Pa/Hz, summed into bands of
`frequency_resolution` bark on Praat's bark scale, convolved with the masking filter,
converted to phon per band and to `dbark Σ 2^((phon - 40) / 10)` sones. This is the
loudness of Praat's cochleagram frames without forward masking; the frames carry the
front end's window (Praat's cochleagram uses a 30 ms Hann window). The input must be a
power spectrum of a signal in Pa; with a [`LinSpec`](@ref) the bins outside its
frequency range carry no energy.
"""

@inline get_frequency_resolution(s::LoudnessSetup) = s.frequency_resolution

# ---------------------------------------------------------------------------------------- #
#                                        loudness                                          #
# ---------------------------------------------------------------------------------------- #
function Loudness(
    setup::AbstractSetup{T},
    spec::AbstractSpectrogram{T}
) where {T<:AbstractFloat}
    sr = get_sr(setup)
    freq_res = get_frequency_resolution(setup)

    f_power, df = frame_power(sr, spec)

    plan = _PrExcitationPlan(T, freq_res, df)
    phon = zeros(T, plan.nbark)
    loud = T[_pr_loudness(_pr_excitation!(phon, plan, view(f_power, :, t), df), freq_res)
             for t in axes(f_power, 2)]

    return Loudness{T,typeof(spec)}(loud, spec, setup)
end

@inline Loudness(spec::AbstractSpectrogram{T}; kwargs...) where {T<:AbstractFloat} =
    Loudness(LoudnessSetup{T}(get_sr(spec); kwargs...), spec)

# julia> a.spec
# 2528-element Vector{Float32}:
#  1.6
#  2.7297628
#  5.1800756
#  3.2339532
#  ⋮
#  2.454642
#  2.8175397
#  2.2922418

# julia> loud.spec
# 2528-element Vector{Float32}:
#  1.6
#  2.7297626
#  5.1800756
#  3.2339535
#  ⋮
#  2.4546416
#  2.8175378
#  2.2922413