# ---------------------------------------------------------------------------------------- #
#                                          consts                                          #
# ---------------------------------------------------------------------------------------- #
# Frames are processed in blocks that share the scratch memory, so that it does not grow
# with the length of the audio.
const LOUDNESS_BLOCK = 256

# log2 without branches, so that loops over it vectorize (Base's does not). Values below
# `floatmin` count as `floatmin`; NaN and Inf give NaN. With `x = m 2^e`, `m` in
# [√½, √2), it is `e + 2 atanh(s) / log(2)`, `s = (m - 1) / (m + 1)`, as a series in `s²`.
const LOG2_SERIES = ntuple(k -> 2 / (log(2) * (2k - 1)), 12)
@inline log2_series(::Type{Float32}) = Float32.(LOG2_SERIES[1:5])
@inline log2_series(::Type{Float64}) = LOG2_SERIES

# exp2 without branches, for the same reason, and without overflow checks: `x` must be well
# inside the exponent range of `T`. `2^x = 2^n 2^r`, `n` the nearest integer, as a series
# in `r`.
const EXP2_SERIES = ntuple(k -> log(2)^(k - 1) / factorial(k - 1), 14)
@inline exp2_series(::Type{Float32}) = Float32.(EXP2_SERIES[1:8])
@inline exp2_series(::Type{Float64}) = EXP2_SERIES

# ---------------------------------------------------------------------------------------- #
#                                 praat excitation, loudness                               #
# ---------------------------------------------------------------------------------------- #
# Praat's excitation pattern (`Spectrum: To Excitation...`, Spectrum_to_Excitation.cpp,
# Excitation.cpp) and its loudness (`Excitation: Get loudness`), ported from JuliaPraat
# (excitation.jl, utils/scales.jl). The power spectrum is summed into bands of `delta_bark`
# on Praat's bark scale (`PraatBark`), convolved with an auditory masking filter and
# converted to loudness level (phon) per place on the basilar membrane; the loudness in
# sones is `delta_bark Σ 2^((phon - 40) / 10)`.

# Two front ends: `excitation_praat`, Praat's analysis of the whole sound (one FFT), and
# the spectral descriptor `Loudness`, the loudness of every frame of an `Stft` or
# `LinSpec`, as Praat's cochleagram computes it per frame (without forward masking).

# Everything about an excitation pattern that does not depend on the signal, for spectra of
# `nbins` bins of width `df` (bin 1 at 0 Hz) and bands of `delta_bark`. The spectra may hold
# only the bins `stored`; the others count as zero.
# - `bins`: the columns of the spectra summed into each band, for the bands that have any
# - `weights`: (those bands × `nbark`) the masking filter centred on each band, times the
#   factor from the summed bins to the band's energy (Pa²)
# - `correction`, `offset`: the terms of the phon conversion that depend on bark only (see
#   `energy_to_phon`)
struct ExcitationPlan{T<:AbstractFloat}
    nbark::Int
    bins::Vector{UnitRange{Int}}
    weights::Matrix{T}
    correction::Vector{T}
    offset::Vector{T}

    function ExcitationPlan(
        delta_bark::T,
        df::T,
        nbins::Int;
        stored::UnitRange{Int},
        scale::Real
    ) where {T<:AbstractFloat}
        nbark = floor(Int, 25.6 / delta_bark + 0.5)
        half = nbark ÷ 2

        # band edges in Hz, and the bin nearest to each
        rfreqs = T[unwarp(PraatBark, delta_bark * (i - 1)) for i in 1:nbark+1]
        ifreqs = [floor(Int, f / df + 1.0 + 0.5) for f in rfreqs]
        ranges = [ifreqs[i]:min(ifreqs[i+1] - 1, nbins) for i in 1:nbark]
        used = [i for i in 1:nbark if !isempty(ranges[i] ∩ stored)]
        bins = [(ranges[i] ∩ stored) .- (first(stored) - 1) for i in used]

        # masking filter of `nbark` taps, centred at tap `half`
        filter = map(1:nbark) do i
            bark = delta_bark * (i - half) + 0.474
            10.0^(1.581 + 0.75 * bark - 1.75 * sqrt(1 + bark * bark))
        end

        weights = zeros(T, length(used), nbark)
        @inbounds for b in eachindex(used)
            i = used[b]
            # a density over the band's width in Hz
            density = scale * (2 * (rfreqs[i+1] - rfreqs[i]) / length(ranges[i]) * df)
            shift = half - i
            @simd for k in max(1, 1 - shift):min(nbark, nbark - shift)
                weights[b, k] = density * filter[k+shift]
            end
        end

        # equal-loudness correction below 8 bark; sensitivity peak around 18 bark and
        # roll-off above 20 bark
        barks = [(i - 0.5) * delta_bark for i in 1:nbark]
        correction = T[max(8 - b, 0)^2 / 2500 for b in barks]
        offset = T[5 * exp(-(b / 3.6 - 5)^2) - 0.5 * max(b - 20, 0)^2 for b in barks]

        new{T}(nbark, bins, weights, correction, offset)
    end
end

# The plan for the frames of a power spectrogram, scaled to Praat's squared magnitudes
# `|X dx|²`. An Stft holds `|X|²`; a LinSpec holds `2|X|²` for every bin but DC and Nyquist
# (taken as doubled too) and may cover a part of the bins only.
function ExcitationPlan(
    delta_bark::T,
    s::AbstractSpectrogram{T}
) where {T<:AbstractFloat}
    sr = get_sr(s)
    f = get_freq(s)
    df = f[2] - f[1]
    nbins = round(Int, sr / 2 / df) + 1
    start = round(Int, f[1] / df) + 1
    scale = (1 / sr)^2 * (s isa LinSpec ? 0.5 : 1.0)

    return ExcitationPlan(delta_bark, df, nbins; stored=start:start+length(f)-1, scale)
end

# Praat's Spectrum_to_Excitation of every row of `spec` (frames × bins): the frames ×
# `nbark` matrix of phon. Bands with no energy get 0 phon (Praat reports them as undefined).
function excitation(
    plan::ExcitationPlan{T},
    spec::AbstractMatrix{T}
) where {T<:AbstractFloat}
    nframes = size(spec, 1)
    phon = Matrix{T}(undef, nframes, plan.nbark)
    bands = Matrix{T}(undef, nframes, length(plan.bins))

    return excitation!(phon, bands, plan, spec)
end

# The same into `phon`, with `bands` (frames × non-empty bands) as scratch memory.
function excitation!(
    phon::AbstractMatrix{T},
    bands::AbstractMatrix{T},
    plan::ExcitationPlan{T},
    spec::AbstractMatrix{T}
) where {T<:AbstractFloat}
    nframes = size(spec, 1)

    fill!(bands, zero(T))
    @inbounds for (b, bins) in enumerate(plan.bins), j in bins
        @simd for t in 1:nframes
            bands[t, b] += spec[t, j]
        end
    end

    # convolution with the masking filter, then energy to phon in place
    mul!(phon, bands, plan.weights)
    @inbounds for k in 1:plan.nbark
        correction, offset = plan.correction[k], plan.offset[k]
        @simd for t in 1:nframes
            phon[t, k] = energy_to_phon(phon[t, k], correction, offset)
        end
    end

    return phon
end

# Praat's NUMsoundPressureToPhon, from the squared pressure `energy` (Pa²); 0 without
# energy. `correction` is the equal-loudness correction, applied below 90 dB, and `offset`
# the sensitivity of the ear, both at the bark of the band.
@inline function energy_to_phon(
    energy::T,
    correction::T,
    offset::T
) where {T<:AbstractFloat}
    level = 10 * log10(2) * simd_log2(energy / T(4.0e-10)) # dB re (20 µPa)²
    level -= correction * max(90 - level, zero(T))^2

    return max(level + offset, zero(T))
end

@inline function simd_log2(x::T) where {T<:Union{Float32,Float64}}
    U = Base.uinttype(T)
    shift, bias = Base.significand_bits(T), Base.exponent_bias(T)
    low = reinterpret(U, T(sqrt(0.5)))
    bits = reinterpret(U, max(x, floatmin(T))) - low + reinterpret(U, one(T))
    m = reinterpret(T, (bits & Base.significand_mask(T)) + low)
    # e + bias as a float: put in the low bits of 2^shift, faster than a conversion
    big = T(2)^shift
    e = reinterpret(T, (bits >> shift) | reinterpret(U, big)) - (big + bias)
    s = (m - 1) / (m + 1)

    return e + s * (@inline evalpoly(s * s, log2_series(T))) + (x - x) # x - x: keeps NaN
end

@inline function simd_exp2(x::T) where {T<:Union{Float32,Float64}}
    U = Base.uinttype(T)
    shift = Base.significand_bits(T)
    # adding `big` rounds x to an integer and leaves n + bias in the low bits
    big = T(1.5) * T(2)^shift + Base.exponent_bias(T)
    y = x + big
    power = reinterpret(T, reinterpret(U, y) << shift)

    return power * @inline evalpoly(x - (y - big), exp2_series(T))
end

# phon to sones per bark
@inline phon_to_sone(phon::T) where {T<:AbstractFloat} = simd_exp2((phon - 40) / 10)

# Praat's Excitation_getLoudness of every row of `phon` (frames × bands) into `loud`:
# `delta_bark Σ 2^((phon - 40) / 10)` sones.
function total_loudness!(
    loud::AbstractVector{T},
    phon::AbstractMatrix{T},
    delta_bark::T
) where {T<:AbstractFloat}
    fill!(loud, zero(T))
    @inbounds for k in axes(phon, 2)
        @simd for t in axes(phon, 1)
            loud[t] += phon_to_sone(phon[t, k])
        end
    end
    return loud .*= delta_bark
end

check_resolution(r::Real) = r > 0 && isfinite(r) || throw(ArgumentError(
    "frequency_resolution must be positive and finite, got $r"))

# ---------------------------------------------------------------------------------------- #
#                                  praat: the whole sound                                  #
# ---------------------------------------------------------------------------------------- #
"""
    excitation_praat(data, sr::Int; frequency_resolution=0.1) -> 
        (bark, excitation, delta_bark)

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
    check_resolution(frequency_resolution)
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
    plan = ExcitationPlan(delta_bark, df, nbins; stored=1:nbins, scale=1)
    phon = vec(excitation(plan, reshape(power, 1, :)))
    bark = [(i - 0.5) * delta_bark for i in 1:plan.nbark]
    return (; bark, excitation=phon, delta_bark)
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
loudness_praat(e::NamedTuple) =
    only(total_loudness!([0.0], reshape(e.excitation, 1, :), e.delta_bark))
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
    delta_bark = get_frequency_resolution(setup)
    plan = ExcitationPlan(delta_bark, spec)
    power = get_spec(spec) # frames × bins
    nframes = size(power, 1)

    block = min(LOUDNESS_BLOCK, nframes)
    phon = Matrix{T}(undef, block, plan.nbark)
    bands = Matrix{T}(undef, block, length(plan.bins))
    loud = Vector{T}(undef, nframes)

    @views for frames in Iterators.partition(1:nframes, LOUDNESS_BLOCK)
        rows = 1:length(frames)
        excitation!(phon[rows, :], bands[rows, :], plan, power[frames, :])
        total_loudness!(loud[frames], phon[rows, :], delta_bark)
    end

    return Loudness{T,typeof(spec)}(loud, spec, setup)
end

@inline Loudness(spec::AbstractSpectrogram{T}; kwargs...) where {T<:AbstractFloat} =
    Loudness(LoudnessSetup{T}(get_sr(spec); kwargs...), spec)
