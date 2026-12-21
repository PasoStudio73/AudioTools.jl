# ---------------------------------------------------------------------------------------- #
#                                     filterbank setup                                     #
# ---------------------------------------------------------------------------------------- #
# The linspace, ERB, octave and log scales and the window filter styles are
# ported from audioFlux's filterbank/ (MIT licence, Copyright (c) 2023
# libAudioFlux).
"""
    FBankSetup{T,S} <: AbstractSetup

Parameters a filterbank ([`AuditoryFilterBank`](@ref) or
[`GammatoneFilterBank`](@ref)) was designed with. Every field and type parameter
mirrors the keyword of the same name in
[`AuditoryFilterBank`](@ref AuditoryFilterBank(::AbstractSpectrogram)).

# Type parameters
- `T<:AbstractFloat`: element type of the filterbank
- `S<:AbstractScale`: frequency scale the bands are placed on ([`Htk`](@ref),
  [`Slaney`](@ref), [`Bark`](@ref), [`Erb`](@ref), [`LinSpace`](@ref),
  [`LogSpace`](@ref) or [`Octave`](@ref)); always `Erb` for a gammatone filterbank

# Fields
- `sr::Int`: sample rate of the source audio, in Hz
- `nbands::Int`: number of bands
- `norm::Type{<:AbstractNormalization}`: band normalization ([`Bandwidth`](@ref),
  [`Area`](@ref) or [`NoNorm`](@ref))
- `domain::Type{<:AbstractDomain}`: how the bands are drawn ([`Linear`](@ref),
  [`Warped`](@ref) or [`Bins`](@ref)); unused by a gammatone filterbank
- `window::Type{<:AbstractWindow}`: band shape; unused by a gammatone filterbank
- `freqrange::FreqRange`: frequency range covered by the bands, in Hz

Read the parameters through the filterbank getters [`get_sr`](@ref),
[`get_nbands`](@ref), `get_scale`, `get_norm`, `get_domain`, `get_window` and
`get_freqrange`.

    FBankSetup{T}(sr; kwargs...)

Keyword constructor; the keywords and their defaults are those of
[`AuditoryFilterBank`](@ref AuditoryFilterBank(::AbstractSpectrogram)). `scale`
becomes the type parameter `S`. The keywords are not validated here:
[`auditory_fbank`](@ref) and [`gammatone_fbank`](@ref) check them.
"""
struct FBankSetup{T<:AbstractFloat,S<:AbstractScale} <: AbstractSetup{T}
    sr::Int
    nbands::Int
    norm::Type{<:AbstractNormalization}
    domain::Type{<:AbstractDomain}
    window::Type{<:AbstractWindow}
    freqrange::FreqRange

    # keyword constructor, called by `auditory_fbank` and `gammatone_fbank` with the
    # user's keywords; `scale` becomes the type parameter S
    function FBankSetup{T}(
        sr::Int;
        nbands::Int=26,
        scale::Type{<:AbstractScale}=Htk,
        norm::Type{<:AbstractNormalization}=Bandwidth,
        domain::Type{<:AbstractDomain}=Linear,
        window::Type{<:AbstractWindow}=Bartlett,
        freqrange::FreqRange=(0, sr÷2),
    ) where {T<:AbstractFloat}
    new{T,scale}(
        sr,
        nbands,
        norm,
        domain,
        window,
        freqrange,
    )
    end
end

# ---------------------------------------------------------------------------------------- #
#                                filterbank setup getters                                  #
# ---------------------------------------------------------------------------------------- #
# `get_scale` returns the S type parameter; the other fields are read straight from
# the setup by the filterbank getters below.
@inline get_scale(::FBankSetup{T,S}) where {T,S} = S

# ---------------------------------------------------------------------------------------- #
#                                filterbank data                               #
# ---------------------------------------------------------------------------------------- #
"""
    AuditoryFilterBank{T} <: AbstractFBank

Auditory filterbank (MATLAB's `designAuditoryFilterBank`): `nbands` triangular or
window-shaped bands placed on a perceptual frequency scale and evaluated on a
frequency grid. Build one with
[`AuditoryFilterBank(spec; kwargs...)`](@ref AuditoryFilterBank(::AbstractSpectrogram))
or [`auditory_fbank`](@ref).

# Type parameters
- `T<:AbstractFloat`: element type of the weights and frequencies

# Fields
- `fbank::Matrix{T}`: the weights, stored as `nbands x nbins`
- `freq::Vector{T}`: centre frequency of every band, in Hz
- `bw::Vector{T}`: bandwidth of every band (distance between its outer edges), in Hz
- `grid::Vector{T}`: frequency of every column of `fbank`, in Hz
- `setup::FBankSetup`: the parameters used, see [`FBankSetup`](@ref)

# Accessors
- [`get_data`](@ref): the `nbands x nbins` weight matrix
- [`get_freq`](@ref), [`get_bandwidth`](@ref): band centres and bandwidths, in Hz
- [`get_sr`](@ref), [`get_nbands`](@ref), `get_scale`, `get_norm`, `get_domain`,
  `get_window`, `get_freqrange`: design parameters

See also [`GammatoneFilterBank`](@ref), and [`MelSpec`](@ref), which applies a
filterbank to a spectrogram.
"""
struct AuditoryFilterBank{T<:AbstractFloat} <: AbstractFBank
    fbank::Matrix{T}
    freq::Vector{T}
    bw::Vector{T}
    grid::Vector{T}
    setup::FBankSetup
end

"""
    GammatoneFilterBank{T} <: AbstractFBank

Gammatone filterbank (MATLAB's `designAuditoryFilterBank` with
`FrequencyScale="erb"`): `nbands` gammatone filters spaced uniformly on the ERB
scale, evaluated on a frequency grid. Same layout, fields and accessors as
[`AuditoryFilterBank`](@ref); here `bw` holds the ERB of every filter, and the
setup's `domain` and `window` keep their defaults and are unused. Build one with
[`GammatoneFilterBank(spec; kwargs...)`](@ref GammatoneFilterBank(::AbstractSpectrogram))
or [`gammatone_fbank`](@ref).

See also [`ErbSpec`](@ref), which applies it to a spectrogram.
"""
struct GammatoneFilterBank{T<:AbstractFloat} <: AbstractFBank
    fbank::Matrix{T}
    freq::Vector{T}
    bw::Vector{T}
    grid::Vector{T}
    setup::FBankSetup
end

const FilterBank{T} = Union{AuditoryFilterBank{T},GammatoneFilterBank{T}}

"""
    AuditoryFilterBank(spec::AbstractSpectrogram; kwargs...) -> AuditoryFilterBank

Design an auditory filterbank on the frequency grid of `spec`, in its element type.
`spec` can be any front end (`Stft`, `Cwt`, ...); the result can be applied with
[`MelSpec(spec, fbank)`](@ref MelSpec(::AbstractSpectrogram, ::AbstractFBank)).

# Keyword Arguments
- `nbands::Int=26`: number of bands. 26 is the MFCC standard, 40 gives more
  resolution for speech, 64-128 a detailed spectral representation. To isolate a
  feature close to a specific frequency use more bands; for a feature spread over
  an interval, start from 26 and adjust until the centres isolate it.
- `scale=Htk`: frequency scale, [`Htk`](@ref) or [`Slaney`](@ref) mel,
  [`Bark`](@ref), [`Erb`](@ref), or audioFlux's [`LinSpace`](@ref),
  [`LogSpace`](@ref) and [`Octave`](@ref) (`Octave{B}`: `B` bands per octave). For
  `LinSpace`, `LogSpace` and `Octave` the `freqrange` bounds are band *centres*;
  see each scale.
- `norm=Bandwidth`: band normalization, [`Bandwidth`](@ref), [`Area`](@ref) or
  [`NoNorm`](@ref)
- `domain=Linear`: how the bands are drawn. [`Linear`](@ref) and [`Warped`](@ref)
  draw triangles on the exact edge frequencies, straight in Hz or in scale units;
  [`Bins`](@ref) draws `window` on the grid bins nearest to the edges (audioFlux)
- `window=Bartlett`: band shape. `Linear` and `Warped` take `Bartlett` only (the
  triangle); `Bins` takes any window: `Bartlett` (audioFlux `ETSI`),
  [`Hanning`](@ref), [`Hamming`](@ref), [`Blackman`](@ref), [`Bohman`](@ref),
  [`Kaiser`](@ref), [`Gauss`](@ref), [`Rect`](@ref), [`Point`](@ref), ...
- `freqrange::FreqRange=(0, sr÷2)`: frequency range in Hz. Narrow it to isolate the
  feature you are looking for: buzz and static noise sit in the low end, crackle and
  hiss in the high end.

# Throws
`ArgumentError` if `freqrange` is not `0 ≤ low < high ≤ sr/2`, if the grid does not
reach the last band centre, or for a window other than `Bartlett` in the `Linear`
or `Warped` domain; see the scales for their own limits.

# Examples
```julia
stft = Stft(audio; winsize=512, winstep=256)
fb = AuditoryFilterBank(stft)                                          # HTK mel, MFCC
fb = AuditoryFilterBank(stft; nbands=64, scale=Slaney, freqrange=(20, 8000))
fb = AuditoryFilterBank(stft; nbands=24, scale=Bark, norm=Area)
fb = AuditoryFilterBank(stft; nbands=40, domain=Warped)                # straight in mel
fb = AuditoryFilterBank(stft; nbands=40, domain=Bins, window=Hanning)  # audioFlux style
mel = MelSpec(stft, fb)
```
"""
@inline AuditoryFilterBank(s::AbstractSpectrogram{T}; kwargs...) where {T<:AbstractFloat} =
    auditory_fbank(get_sr(s), Vector{T}(get_freq(s)); kwargs...)

"""
    GammatoneFilterBank(spec::AbstractSpectrogram; kwargs...) -> GammatoneFilterBank

Design a gammatone filterbank on the frequency grid of `spec`, in its element type.
The result can be applied with
[`ErbSpec(spec, fbank)`](@ref ErbSpec(::AbstractSpectrogram, ::AbstractFBank)).

The filter responses are evaluated directly on the grid, and every bin strictly
between DC and Nyquist is doubled (one-sided spectrum convention of MATLAB's
`designAuditoryFilterBank`).

# Keyword Arguments
- `nbands::Int=26`: number of bands, see
  [`AuditoryFilterBank`](@ref AuditoryFilterBank(::AbstractSpectrogram))
- `norm=Bandwidth`: band normalization, [`Bandwidth`](@ref), [`Area`](@ref) or
  [`NoNorm`](@ref)
- `freqrange::FreqRange=(0, sr÷2)`: frequency range in Hz

The scale is always [`Erb`](@ref) and the bands are gammatone responses, so
`scale`, `domain` and `window` are not accepted.

# Throws
`ArgumentError` if `freqrange` is not `0 ≤ low < high ≤ sr/2`, or if a `scale`,
`domain` or `window` keyword is given.

# Examples
```julia
fb  = GammatoneFilterBank(stft; nbands=40)
fb  = GammatoneFilterBank(stft; nbands=128, freqrange=(20, 8000))
erb = ErbSpec(stft, fb)
```
"""
@inline GammatoneFilterBank(s::AbstractSpectrogram{T}; kwargs...) where {T<:AbstractFloat} =
    gammatone_fbank(get_sr(s), Vector{T}(get_freq(s)); kwargs...)

# ---------------------------------------------------------------------------------------- #
#                                         methods                                          #
# ---------------------------------------------------------------------------------------- #
# Shared by both filterbank types through the `FilterBank` union.
"""
    get_data(f::AuditoryFilterBank) -> Matrix
    get_data(f::GammatoneFilterBank) -> Matrix

The filterbank weights as an `nbands x nbins` matrix: one row per band, one
column per point of the frequency grid. This is the stored matrix, not a copy.
"""
@inline get_data(f::FilterBank) = f.fbank
Base.eltype(::FilterBank{T}) where T = T
@inline get_freq(f::FilterBank) = f.freq
@inline get_bandwidth(f::FilterBank) = f.bw
@inline get_sr(f::FilterBank) = f.setup.sr
@inline get_nbands(f::FilterBank) = f.setup.nbands
@inline get_scale(f::FilterBank) = get_scale(f.setup)
@inline get_domain(f::FilterBank) = f.setup.domain
@inline get_window(f::FilterBank) = f.setup.window
@inline get_norm(f::FilterBank) = f.setup.norm
@inline get_freqrange(f::FilterBank) = f.setup.freqrange

# ---------------------------------------------------------------------------------------- #
#                                        base show                                         #
# ---------------------------------------------------------------------------------------- #
function Base.show(io::IO, fb::FilterBank)
    println(io, nameof(typeof(fb)), ":")
    println(io, "  Sample Rate:     $(get_sr(fb)) Hz")
    println(io, "  Number of Bands: $(get_nbands(fb))")
    println(io, "  Scale:           $(get_scale(fb))")
    println(io, "  Normalization:   $(get_norm(fb))")
    println(io, "  Frequency Range: $(get_low(get_freqrange(fb))) - " *
        "$(get_hi(get_freqrange(fb))) Hz")
    print(io, "  Filterbank Size: $(size(get_data(fb)))")
end
Base.show(io::IO, ::MIME"text/plain", fb::FilterBank) = show(io, fb)

# ---------------------------------------------------------------------------------------- #
#                                     auditory fbank                                       #
# ---------------------------------------------------------------------------------------- #
"""
    auditory_fbank(sr::Int, sfreq::AbstractVector; kwargs...) -> AuditoryFilterBank
    auditory_fbank(sr::Int; nfft=512, T=Float64, kwargs...) -> AuditoryFilterBank

Design an auditory filterbank on an explicit frequency grid, without a spectrogram.
[`AuditoryFilterBank(spec; kwargs...)`](@ref AuditoryFilterBank(::AbstractSpectrogram))
calls the first form with the grid of `spec`.

# Arguments
- `sr::Int`: sample rate, in Hz
- `sfreq::AbstractVector{<:AbstractFloat}`: ascending frequency grid (Hz) the
  filterbank is evaluated on: an FFT grid, the geometric grid of a scalogram, ...;
  its element type is the element type of the filterbank

# Keyword Arguments
- `nfft::Int=512`: second form only, FFT length of the one-sided grid. 512 suits
  sample rates around 16 kHz; use 256 around 4-8 kHz, 1024 at 44.1-48 kHz and 2048
  at 88.2-96 kHz.
- `T::Type{<:AbstractFloat}=Float64`: second form only, element type of the grid
  and the filterbank
- `nbands`, `scale`, `norm`, `domain`, `window`, `freqrange`: as in
  [`AuditoryFilterBank`](@ref AuditoryFilterBank(::AbstractSpectrogram))

# Throws
As [`AuditoryFilterBank`](@ref AuditoryFilterBank(::AbstractSpectrogram)).

# Examples
```julia
fb = auditory_fbank(16000; nbands=26)                                   # HTK mel, MFCC
fb = auditory_fbank(44100; nfft=2048, nbands=64, scale=Slaney, freqrange=(20, 20000))
fb = auditory_fbank(16000, get_freq(cwt); nbands=40)                    # scalogram grid
```
"""
function auditory_fbank(
    sr::Int,
    sfreq::AbstractVector{T};
    kwargs...
) where {T<:AbstractFloat}
    setup = FBankSetup{T}(sr; kwargs...)
    scale, nbands, freqrange = get_scale(setup), setup.nbands, setup.freqrange
    0 ≤ get_low(freqrange) < get_hi(freqrange) ≤ sr ÷ 2 || throw(ArgumentError(
        "freqrange must satisfy 0 ≤ low < high ≤ sr/2, got $freqrange with sr = $sr"))

    grid = Vector{T}(sfreq)
    edges = band_edges(scale, T, freqrange, nbands)
    # only the outermost edge may lie beyond the grid (a band centre or an
    # inner edge outside it would give empty bands)
    edges[end-1] ≤ grid[end] * (1 + 4eps(T)) || throw(ArgumentError(
        "the frequency grid (up to $(round(grid[end], digits=1)) Hz) does not reach " *
        "the last band centre ($(round(edges[end-1], digits=1)) Hz); check freqrange"))

    filtfreq = edges[2:end-1]
    bw = edges[3:end] .- edges[1:end-2]

    filterbank = design_bands(setup.domain, scale, setup.window, edges, grid)
    normalize!(setup.norm, filterbank, bw)

    return AuditoryFilterBank{T}(filterbank, filtfreq, bw, grid, setup)
end


"""
    gammatone_fbank(sr::Int, sfreq::AbstractVector; kwargs...) -> GammatoneFilterBank
    gammatone_fbank(sr::Int; nfft=512, T=Float64, kwargs...) -> GammatoneFilterBank

Design a gammatone filterbank on an explicit frequency grid, without a spectrogram.
[`GammatoneFilterBank(spec; kwargs...)`](@ref GammatoneFilterBank(::AbstractSpectrogram))
calls the first form with the grid of `spec`.

# Arguments
As [`auditory_fbank`](@ref).

# Keyword Arguments
- `nfft::Int=512`, `T::Type{<:AbstractFloat}=Float64`: second form only, as in
  [`auditory_fbank`](@ref)
- `nbands`, `norm`, `freqrange`: as in
  [`GammatoneFilterBank`](@ref GammatoneFilterBank(::AbstractSpectrogram))

# Throws
As [`GammatoneFilterBank`](@ref GammatoneFilterBank(::AbstractSpectrogram)).

# Examples
```julia
fb = gammatone_fbank(16000; nbands=40)                                  # 40 x 257
fb = gammatone_fbank(44100; nfft=2048, nbands=128, freqrange=(20, 20000))
```
"""
function gammatone_fbank(
    sr::Int,
    sfreq::AbstractVector{T};
    kwargs...
) where {T<:AbstractFloat}
    # gammatone responses on the ERB scale: `scale`, `domain` and `window` do not apply
    for k in (:scale, :domain, :window)
        haskey(kwargs, k) && throw(ArgumentError(
            "gammatone_fbank does not accept a `$k` keyword: its bands are gammatone " *
            "responses on the ERB scale; use AuditoryFilterBank for triangular or " *
            "window-shaped bands"))
    end
    setup = FBankSetup{T}(sr; scale=Erb, kwargs...)
    nbands, freqrange = setup.nbands, setup.freqrange
    0 ≤ get_low(freqrange) < get_hi(freqrange) ≤ sr ÷ 2 || throw(ArgumentError(
        "freqrange must satisfy 0 ≤ low < high ≤ sr/2, got $freqrange with sr = $sr"))

    # centre frequencies, equally spaced on the ERB scale (design in Float64)
    erbrange = @. log(10) * 1000 / (24.673 * 4.368) * log10(1 + 0.004368 * freqrange)
    erb = LinRange(get_low(erbrange), get_hi(erbrange), nbands)
    cf  = @. (10 ^ (erb / (log(10) * 1000 / (24.673 * 4.368))) - 1) / 0.004368
    coeffs = compute_gammatone_coeffs(sr, collect(Float64, cf))

    # |H(f)| of the 4-section cascade evaluated directly on the grid
    nf = length(sfreq)
    filterbank = zeros(T, nbands, nf)
    Threads.@threads for i in 1:nbands
        @inbounds for k in 1:nf
            z = cis(-2π * Float64(sfreq[k]) / sr)
            h = one(ComplexF64)
            for r in 1:4
                b0, b1, b2 = coeffs[r, 1, i], coeffs[r, 2, i], coeffs[r, 3, i]
                a0, a1, a2 = coeffs[r, 4, i], coeffs[r, 5, i], coeffs[r, 6, i]
                h *= (b0 + b1 * z + b2 * z * z) / (a0 + a1 * z + a2 * z * z)
            end
            filterbank[i, k] = T(abs(h))
        end
    end

    filtfreq = T.(cf)
    bw = T(1.019 * 24.7) .* T.(0.00437 .* cf .+ 1)

    # one-sided spectrum: double every bin strictly between DC and Nyquist.
    # this happens before the normalisation so that `Area` sums the response
    # over the full two-sided grid, as MATLAB does.
    nyq = T(sr) / 2
    tol = 8 * eps(T) * nyq
    @inbounds for k in 1:nf
        f = sfreq[k]
        (f > tol && f < nyq - tol) && (filterbank[:, k] .*= 2)
    end

    normalize!(setup.norm, filterbank, bw)

    return GammatoneFilterBank{T}(filterbank, filtfreq, bw, Vector{T}(sfreq), setup)
end

# without a grid: the one-sided FFT grid of `nfft`, in `T`
_fft_grid(::Type{T}, sr::Int, nfft::Int) where {T<:AbstractFloat} =
    collect((0:_onesided_length(nfft)-1) .* (T(sr) / T(nfft)))

auditory_fbank(sr::Int; nfft::Int=512, T::Type{<:AbstractFloat}=Float64, kwargs...) =
    auditory_fbank(sr, _fft_grid(T, sr, nfft); kwargs...)

gammatone_fbank(sr::Int; nfft::Int=512, T::Type{<:AbstractFloat}=Float64, kwargs...) =
    gammatone_fbank(sr, _fft_grid(T, sr, nfft); kwargs...)

# ---------------------------------------------------------------------------------------- #
#                               window-shaped bands (audioFlux)                            #
# ---------------------------------------------------------------------------------------- #

# nearest grid index of every edge (audioFlux rounds `nfft * f / sr`)
_nearest_bins(sfreq::AbstractVector, edges) = [argmin(abs.(sfreq .- e)) for e in edges]

# fill row k of `fb` with a window-shaped band: the rising half of a symmetric
# window of length 2(cur-left)+1 on bins left:cur and the falling half of one of
# length 2(right-cur)+1 on bins cur:right (audioFlux __auditory_windowFilterBank).
# Every window is 1 at its centre, so `Point` keeps only bin `cur` and `Rect`
# fills left:right.
function _window_band!(
    fb::AbstractMatrix{T},
    k::Int,
    window::Type{<:AbstractWindow},
    left::Int,
    cur::Int,
    right::Int
) where T
    # the windows are symmetric, so the falling half is a rising half reversed;
    # both halves write the centre bin, with the same value
    fb[k, left:cur] .= _rise(T, window, cur - left)
    fb[k, cur:right] .= reverse(_rise(T, window, right - cur))
    return fb
end

# first m+1 samples of a symmetric window of length 2m+1: from the edge up to the centre
_rise(::Type{T}, window, m::Int) where T = make_window(T, window, 2m + 1, false)[1:m+1]

# ---------------------------------------------------------------------------------------- #
#                                 gammatone coefficients                                   #
# ---------------------------------------------------------------------------------------- #
# Gammatone filters model the impulse response of the human auditory system
# using a cascade of second-order sections (SOS). This function computes the
# filter coefficients based on the Equivalent Rectangular Bandwidth (ERB) scale.
function compute_gammatone_coeffs(sr::Int, bands::AbstractVector{<:AbstractFloat})
    t = 1 / sr
    erb = @. bands / 9.26449 + 24.7
    filt = 1.019 * 2π * erb

    sqrt_plus = √(3 + 2^(3/2))
    sqrt_minus = √(3 - 2^(3/2))
    img = @. 2im * π * bands * t

    exp_f = @. exp(filt * t)
    exp_im = @. exp(2img)
    exp_it = @. -2 * exp_im * t
    exp_t = @. 2 * exp(-(filt * t) + img) * t

    cos_t = @. cos(2 * bands * π * t)
    sin_t = @. sin(2 * bands * π * t)
    cos_e = @. cos_t / exp_f
    sin_e = @. sin_t / exp_f

    a11 = @. -(t * cos_e + sqrt_plus * t * sin_e)
    a12 = @. -(t * cos_e - sqrt_plus * t * sin_e)
    a13 = @. -(t * cos_e + sqrt_minus * t * sin_e)
    a14 = @. -(t * cos_e - sqrt_minus * t * sin_e)

    gain = @. abs((
        (exp_it + exp_t * (cos_t - sqrt_minus * sin_t)) *
        (exp_it + exp_t * (cos_t + sqrt_minus * sin_t)) *
        (exp_it + exp_t * (cos_t - sqrt_plus * sin_t)) *
        (exp_it + exp_t * (cos_t + sqrt_plus * sin_t))) /
        (-2 / exp(2 * filt * t) - 2 * exp_im + 2 * (1 + exp_im) / exp_f)^4
    )

    nbands = length(bands)
    b1 = @. -2 * cos_e
    b2 = @. exp(-2 * filt * t)

    cat([[
            t / gain[ind] a11[ind]/gain[ind] 0 1 b1[ind] b2[ind]
            t a12[ind] 0 1 b1[ind] b2[ind]
            t a13[ind] 0 1 b1[ind] b2[ind]
            t a14[ind] 0 1 b1[ind] b2[ind]
        ] for ind in 1:nbands
    ]..., dims=3)
end
