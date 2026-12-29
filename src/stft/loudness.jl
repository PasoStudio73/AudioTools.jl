# ---------------------------------------------------------------------------------------- #
#                                 praat excitation, loudness                               #
# ---------------------------------------------------------------------------------------- #
# Praat's excitation pattern (`Spectrum: To Excitation...`, Spectrum_to_Excitation.cpp,
# Excitation.cpp) and its loudness (`Excitation: Get loudness`), ported from JuliaPraat
# (excitation.jl, utils/scales.jl). The power spectrum is summed into bands of `delta_bark`
# on Praat's bark scale (`PraatBark`), convolved with an auditory masking filter and
# converted to loudness level (phon) per place on the basilar membrane; the loudness in
# sones is `delta_bark Σ 2^((phon - 40) / 10)`.
#
# Two front ends: `excitation_praat`, Praat's analysis of the whole sound (one FFT), and
# the spectral descriptor `Loudness`, the loudness of every frame of an `Stft` or
# `LinSpec`, as Praat's cochleagram computes it per frame (without forward masking).

# ---------------------------------------------------------------------------------------- #
#                                     excitation core                                      #
# ---------------------------------------------------------------------------------------- #
# Bands and masking filter of an excitation pattern for band width `delta_bark` and spectrum
# bin width `df`, with the scratch memory of `excitation!`.
# - `filter`: masking filter of `nbark` taps, centred at tap `nbark ÷ 2`
# - `rfreqs`: band edges in Hz (`nbark + 1`); `ifreqs`: the bin nearest to each edge
#   (bin 1 at 0 Hz)
# - `insig`: energy per band; `outsig`: the energies convolved with the filter
# - `phon`: loudness level per band of the current frame; `loud`: loudness in sones of
#   every frame (`nframes`)
struct ExcitationPlan{T<:AbstractFloat}
    delta_bark::T
    nbark::Int
    nbins::Int
    nframes::Int
    filter::Vector{T}
    rfreqs::Vector{T}
    ifreqs::Vector{Int}
    insig::Vector{T}
    outsig::Vector{T}
    phon::Vector{T}
    loud::Vector{T}

    function ExcitationPlan(
        delta_bark::T,
        df::T,
        nbins::Int,
        nframes::Int
    ) where {T<:AbstractFloat}
        nbark = floor(Int, 25.6 / delta_bark + 0.5)
        half = nbark ÷ 2

        filter = Vector{T}(undef, nbark)
        for i in 1:nbark
            bark = delta_bark * (i - half) + 0.474
            filter[i] = T(10.0^(1.581 + 0.75 * bark - 1.75 * sqrt(1 + bark * bark)))
        end

        rfreqs = T[unwarp(PraatBark, delta_bark * (i - 1)) for i in 1:nbark+1]
        ifreqs = [floor(Int, f / df + 1.0 + 0.5) for f in rfreqs]

        new{T}(
            delta_bark,
            nbark,
            nbins,
            nframes,
            filter,
            rfreqs,
            ifreqs,
            Vector{T}(undef, nbark),
            Vector{T}(undef, 2nbark),
            Vector{T}(undef, nbark),
            Vector{T}(undef, nframes))
    end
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
    spec = get_spec(s) # frames × bins

    df = f[2] - f[1]
    nbins = round(Int, sr / 2 / df) + 1
    scale = (1 / sr)^2 * (s isa LinSpec ? 0.5 : 1.0)

    nframes = size(spec, 1)
    f_power = zeros(T, nbins, nframes)
    @inbounds @simd for i in eachindex(f)
        k = round(Int, f[i] / df) + 1
        1 ≤ k ≤ nbins && (@views f_power[k, :] .= spec[:, i] .* scale)
    end

    return f_power, df, nbins, nframes
end

# Praat's Spectrum_to_Excitation into `out` (phon per band) from `power[k]`, the squared
# magnitude `re² + im²` of bin `k` (bin 1 at 0 Hz) of a spectrum in Pa/Hz with bin width
# `df`. Bands with no energy get 0 phon (Praat reports them as undefined).
function excitation!(
    plan::ExcitationPlan{T},
    f_power::AbstractVector{T},
    df::T
) where {T<:AbstractFloat}
    nbark = plan.nbark
    insig, outsig = plan.insig, plan.outsig

    # outsig is accumulated below, so clear the previous frame's values
    fill!(outsig, zero(T))

    # energy per band, as a density over the band's width in Hz
    @inbounds for i in 1:nbark
        low = plan.ifreqs[i]
        high = min(plan.ifreqs[i+1] - 1, plan.nbins)

        s = zero(T)
        @simd for j in low:high
            s += f_power[j]
        end
        if high ≥ low
            s *= 2 * (plan.rfreqs[i+1] - plan.rfreqs[i]) / (high - low + 1) * df
        end
        insig[i] = s
    end

    # convolution with the masking filter
    @inbounds for i in 1:nbark
        v = insig[i]
        v === zero(T) || begin
            @simd for j in 1:nbark
                outsig[i+j] += v * plan.filter[j]
            end
        end
    end

    # sound pressure to phon
    half = nbark ÷ 2
    @inbounds for i in 1:nbark
        plan.phon[i] = sound_pressure_to_phon(
            sqrt(outsig[i+half]), T(i - 0.5) * plan.delta_bark
        )
    end

    return nothing
end

# Praat's NUMsoundPressureToPhon: the loudness level (phon) of the pressure `p` (Pa) at
# `bark`; NaN for a zero pressure.
function sound_pressure_to_phon(p::T, bark::T) where {T<:AbstractFloat}
    (p ≤ 0 || bark < 0) && return zero(T)

    result = 20 * log10(p / 2.0e-5)

    # equal-loudness correction below 90 dB and 8 bark
    if result < 90 && bark < 8
        result -= ((90 - result) * (8 - bark))^2 / 2500
    end

    # sensitivity peak around 18 bark, roll-off above 20 bark
    result += 5 * exp(-(bark / 3.6 - 5)^2)
    bark > 20 && (result -= 0.5 * (bark - 20)^2)

    return max(result, zero(T))
end

# Praat's Excitation_getLoudness: `delta_bark Σ 2^((phon - 40) / 10)` sones.
_pr_loudness(phon::AbstractVector{T}, delta_bark::T) where {T<:AbstractFloat} =
    T(delta_bark) * sum(p -> exp2((p - T(40)) / T(10)), phon)

_pr_check_resolution(r::Real) = r > 0 && isfinite(r) || throw(ArgumentError(
    "frequency_resolution must be positive and finite, got $r"))

# ---------------------------------------------------------------------------------------- #
#                                  praat: the whole sound                                  #
# ---------------------------------------------------------------------------------------- #
"""
    excitation_praat(data, sr::Int; frequency_resolution=0.1) -> (bark, excitation, delta_bark)

Praat's excitation pattern of the whole sound `data` (in Pa) at `sr` Hz
(`Sound: To Spectrum (fast)` then `Spectrum: To Excitation...`). The spectrum of the
sound, zero-padded to a power of two, is summed into bands of `frequency_resolution`
bark on Praat's bark scale ([`PraatBark`](@ref), up to 25.6 bark), convolved with an
auditory masking filter and converted to loudness level per band.

Returns a named tuple with `bark` (the band centres, `(i - 0.5) delta_bark`), `excitation`
(phon per band; 0 for a band without energy, which Praat reports as undefined) and
`delta_bark`. Its total loudness in sones is [`loudness_praat`](@ref).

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
    delta_bark = Float64(frequency_resolution)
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
    plan = ExcitationPlan(Float64, delta_bark, df)
    excitation = excitation!(zeros(plan.nbark), plan, power, df)
    bark = [(i - 0.5) * delta_bark for i in 1:plan.nbark]
    return (; bark, excitation, delta_bark)
end

excitation_praat(audio::AudioFile; kwargs...) =
    excitation_praat(get_data(audio), get_sr(audio); kwargs...)

"""
    loudness_praat(e) -> Float64
    loudness_praat(data, sr::Int; frequency_resolution=0.1) -> Float64

Total loudness in sones of an excitation pattern `e` from [`excitation_praat`](@ref)
(Praat's `Excitation: Get loudness`), `delta_bark Σ 2^((phon - 40) / 10)`, or of the
excitation pattern of `data`. Every band counts, so silence gives `25.6 / 16 = 1.6`
sones (0 phon per band).
"""
loudness_praat(e::NamedTuple) = _pr_loudness(e.excitation, e.delta_bark)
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
    Loudness(spec::AbstractSpectrogram; frequency_resolution=0.1) -> Loudness

Loudness of every frame in sones, by Praat's excitation pattern (see
[`excitation_praat`](@ref)): the frame's power spectrum in Pa/Hz, summed into bands of
`frequency_resolution` bark on Praat's bark scale, convolved with the masking filter,
converted to phon per band and to `delta_bark Σ 2^((phon - 40) / 10)` sones. This is the
loudness of Praat's cochleagram frames without forward masking; the frames carry the
front end's window (Praat's cochleagram uses a 30 ms Hann window). With a
[`LinSpec`](@ref) the bins outside its frequency range carry no energy.

!!! warning
    `spec` should be an [`Stft`](@ref) or a [`LinSpec`](@ref) of a signal in Pa, with
    - `spectrum=Power` (the default): a magnitude spectrum gives wrong values
    - no window normalization (`win_norm=false`, the `LinSpec` default): the scaling to
      Pa/Hz is done here, so a normalized spectrum gives far too low a loudness, and is
      slower to compute in `Float32`

    None of this is checked: other input gives wrong values without an error. Band
    spectrograms such as [`MelSpec`](@ref) are not suitable either, because the bins must
    be evenly spaced in Hz.

# Examples
```julia
stft = Stft(audio)              # spectrum=Power
loud = Loudness(stft)
loud = Loudness(LinSpec(stft))  # win_norm=false
```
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
    delta_bark = get_frequency_resolution(setup)

    f_power, df, nbins, nframes = frame_power(sr, spec)
    plan = ExcitationPlan(delta_bark, df, nbins, nframes)

    for t in 1:nframes
        excitation!(plan, view(f_power, :, t), df)
        plan.loud[t] = _pr_loudness(plan.phon, delta_bark)
    end

    return Loudness{T,typeof(spec)}(plan.loud, spec, setup)
end

@inline Loudness(spec::AbstractSpectrogram{T}; kwargs...) where {T<:AbstractFloat} =
    Loudness(LoudnessSetup{T}(get_sr(spec); kwargs...), spec)
