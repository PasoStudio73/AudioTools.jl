# ---------------------------------------------------------------------------- #
#                               filterbank setup                               #
# ---------------------------------------------------------------------------- #
# The linspace, ERB, octave and log scales and the window filter styles are
# ported from audioFlux's filterbank/ (MIT licence, Copyright (c) 2023
# libAudioFlux).
struct FBankSetup <: AbstractSetup
    sr::Int
    nbands::Int
    scale::Symbol # :htk, :slaney, :erb, :bark, :semitones
    norm::Base.Callable # bandwidth, area, none_norm
    freqrange::FreqRange
end

# ---------------------------------------------------------------------------- #
#                                filterbank data                               #
# ---------------------------------------------------------------------------- #
"""
    FBank{T} <: AbstractFBank

A filterbank: a `nbands × nbins` weight matrix evaluated on a frequency grid,
that grid in Hz, the centre frequency and bandwidth of every band, and the
design parameters.
Built by [`auditory_fbank`](@ref) (triangular mel/bark filters) or
[`gammatone_fbank`](@ref) (gammatone ERB filters).
"""
struct FBank{T<:AbstractFloat} <: AbstractFBank
    fbank::Matrix{T}
    freq::Vector{T}
    bw::Vector{T}
    grid::Vector{T}
    setup::FBankSetup

    function FBank(
        filterbank::AbstractMatrix{T},
        filtfreq::AbstractVector{T},
        bw::AbstractVector{T},
        sr::Int,
        nbands::Int,
        scale::Symbol,
        norm::Base.Callable,
        freqrange::FreqRange,
        # frequency of every column; defaults to a uniform one-sided FFT grid
        grid::AbstractVector=range(0, sr / 2; length=size(filterbank, 2)),
    ) where {T<:AbstractFloat}
        length(grid) == size(filterbank, 2) || throw(ArgumentError(
            "the grid has $(length(grid)) points but the filterbank $(size(filterbank, 2)) columns"))
        new{T}(
            Matrix{T}(filterbank),
            Vector{T}(filtfreq),
            Vector{T}(bw),
            Vector{T}(grid),
            FBankSetup(sr, nbands, scale, norm, freqrange)
        )
    end
end

# ---------------------------------------------------------------------------- #
#                                    methods                                   #
# ---------------------------------------------------------------------------- #
"""
    get_data(f::FBank) -> AbstractArray

Get the filter bank, returned as an M-by-N matrix,
where M is the number of bands,
and N is the number of frequency points of a one-sided spectrum.
"""
@inline get_data(f::FBank) = f.fbank
Base.eltype(::FBank{T}) where T = T

"""
    get_freq(f::FBank) -> AbstractVector

Get the center frequencies of bandpass filters in Hz.
```
"""
@inline get_freq(f::FBank) = f.freq

"""
    get_bandwidth(f::FBank) -> AbstractVector

Get the bandwidth of bandpass filters in Hz.
"""
@inline get_bandwidth(f::FBank) = f.bw

"""
    get_sr(f::FBank) -> Int

Get the sampling rate used to design the filterbank.
"""
@inline get_sr(f::FBank) = f.setup.sr

"""
    get_nbands(f::FBank) -> Int

Get the number of filter bands in the filterbank.
"""
@inline get_nbands(f::FBank) = f.setup.nbands

"""
    get_scale(f::FBank) -> Symbol

Get the frequency scale used in the filterbank design.
"""
@inline get_scale(f::FBank) = f.setup.scale

"""
    get_norm(f::FBank) -> Base.Callable

Get the normalization function used in the filterbank.
"""
@inline get_norm(f::FBank) = f.setup.norm

"""
    get_freqrange(f::FBank) -> FreqRange

Get the frequency range covered by the filterbank.
"""
@inline get_freqrange(f::FBank) = f.setup.freqrange

# ---------------------------------------------------------------------------- #
#                                     show                                     #
# ---------------------------------------------------------------------------- #
function Base.show(io::IO, fb::FBank)
    println(io, "FBank:")
    println(io, "  Sample Rate: $(get_sr(fb)) Hz")
    println(io, "  Number of Bands: $(get_nbands(fb))")
    println(io, "  Scale: $(get_scale(fb))")
    println(io, "  Normalization: $(get_norm(fb))")
    println(io, "  Frequency Range: $(get_low(get_freqrange(fb)))-" *
        "$(get_hi(get_freqrange(fb))) Hz")
    print(io, "  Filterbank Size: $(size(get_data(fb)))")
end

function Base.show(io::IO, ::MIME"text/plain", fb::FBank)
    show(io, fb)
end

# ---------------------------------------------------------------------------- #
#                         scale convertions functions                          #
# ---------------------------------------------------------------------------- #
"""
    htk

Mel scale of HTK, `2595 log10(1 + f/700)` (MATLAB's `"oshaughnessy"`).
Pass as `scale=htk` to [`auditory_fbank`](@ref) or [`MelSpec`](@ref).
`htk(T, freqrange, nbands)` returns the `nbands + 2` band edges in Hz;
`htk(hz)` maps frequencies to mel.
"""
const htk(::Type{T}, hz::FreqRange, nbands::Int) where {T<:AbstractFloat} = begin
    melrange = @. 2595 * log10(1 + T.(hz) / 700)
    melvec = LinRange(get_low(melrange), get_hi(melrange), nbands + 2)  
    return @. 700 * (exp10(melvec / 2595) - 1)
end

"""
    slaney

Slaney's mel scale (linear below 1 kHz, logarithmic above; librosa's
default, MATLAB's `"slaney"`). Pass as `scale=slaney`. Same call forms as
[`htk`](@ref).
"""
const slaney(::Type{T}, hz::FreqRange, nbands::Int) where {T<:AbstractFloat} = begin
    lin_step = T(200 / 3)
    cp_mel = T(1000 / lin_step)
    logstep = T(log(6.4) / 27)
    hz_T = T.(hz)
    melrange = @. ifelse(hz_T < 1000, hz_T / lin_step,
        log(hz_T * T(0.001)) / logstep + cp_mel)
    melvec = LinRange(get_low(melrange), get_hi(melrange), nbands + 2)
    return @. ifelse(melvec < cp_mel, melvec * lin_step,
        1000 * exp(logstep * (melvec - cp_mel)))
end

"""
    bark

Traunmüller's bark scale with the corrections below 2 and above 20.1 bark
(MATLAB's `"bark"`). Used by [`BarkSpec`](@ref); same call forms as [`htk`](@ref).
"""
const bark(::Type{T}, hz::FreqRange, nbands::Int) where {T<:AbstractFloat} = begin
    bark_val = @. 26.81 * hz / (1960 + hz) - 0.53
    barkrange = map(x -> x < 2 ?
        0.85 * x + 0.3 :
        x > 20.1 ?
            1.22 * x - 4.422 :
            x, bark_val
    )
    barkvec = LinRange(get_low(barkrange), get_hi(barkrange), nbands + 2)
    # inverse of the Traunmüller corrections: (x - 0.3)/0.85 below 2 bark,
    # (x + 4.422)/1.22 above 20.1 bark
    bark2 = map(x -> x < 2 ?
        (x - 0.3) / 0.85 :
        x > 20.1 ?
            (x + 0.22 * 20.1) / 1.22 :
            x, barkvec
    )
    return @. T(1960 * (bark2 + 0.53) / (26.28 - bark2))
end

# these functions are exclusively used in case of `domain = :warped`
const htk(hz::AbstractVector{<:AbstractFloat}) =
    @. 2595 * log10(1 + hz / 700)

const slaney(hz::AbstractVector{<:AbstractFloat}) = begin
    lin_step = 200 / 3
    return @. ifelse(hz < 1000, hz / lin_step,
        log(hz * 0.001) / (log(6.4) / 27) + (1000 / lin_step))  
end

const bark(hz::AbstractVector{<:AbstractFloat}) =
    @. 26.81 * hz / (1960 + hz) - 0.53

# ---------------------------------------------------------------------------- #
#                         audioFlux frequency scales                           #
# ---------------------------------------------------------------------------- #
# The four scales below follow audioFlux (src/filterbank/auditory_filterBank.c).
# For `linspace`, `octave` and `logspace` the frequency range gives the first
# and last band *centre* (audioFlux's convention); the two outer edges are one
# band step beyond. For `erb` the range gives the outer edges like `htk`.

"""
    linspace

Linearly spaced band centres between the two ends of the frequency range
(audioFlux `LINSPACE`). Pass as `scale=linspace` to [`auditory_fbank`](@ref)
or [`MelSpec`](@ref). Same call forms as [`htk`](@ref).
"""
const linspace(::Type{T}, hz::FreqRange, nbands::Int) where {T<:AbstractFloat} = begin
    lo, hi = T(get_low(hz)), T(get_hi(hz))
    nbands ≥ 2 || throw(ArgumentError("linspace needs at least 2 bands"))
    step = (hi - lo) / (nbands - 1)
    return collect(LinRange(lo - step, hi + step, nbands + 2))
end
const linspace(hz::AbstractVector{<:AbstractFloat}) = hz

"""
    erb

Glasberg–Moore ERB-rate scale `21.3654 log10(1 + 0.004368 f)` used to place
triangular (or window-shaped) filters (audioFlux `ERB`). Pass as `scale=erb`.
[`ErbSpec`](@ref) uses gammatone filters instead; this scale gives the
triangular variant. Same call forms as [`htk`](@ref).
"""
const erb(::Type{T}, hz::FreqRange, nbands::Int) where {T<:AbstractFloat} = begin
    a = T(21.3654)
    erbrange = @. a * log10(1 + T(hz) * T(0.004368))
    erbvec = LinRange(get_low(erbrange), get_hi(erbrange), nbands + 2)
    return @. (exp10(erbvec / a) - 1) / T(0.004368)
end
const erb(hz::AbstractVector{<:AbstractFloat}) = @. 21.3654 * log10(1 + hz * 0.004368)

"""
    octave

Musical scale with `bins_per_octave` bands per octave anchored on 440 Hz
(audioFlux `OCTAVE`, the grid of a constant-Q transform): the low end of the
frequency range is rounded to the nearest bin and `nbands` consecutive bins
follow; the high end is ignored. Pass as `scale=octave` together with the
`bins_per_octave` keyword of [`auditory_fbank`](@ref).
"""
const octave(::Type{T}, hz::FreqRange, nbands::Int; bins_per_octave::Int=12) where {T<:AbstractFloat} = begin
    get_low(hz) > 0 || throw(ArgumentError("the octave scale needs a positive low frequency"))
    4 ≤ bins_per_octave ≤ 48 || throw(ArgumentError("bins_per_octave must be in 4:48, got $bins_per_octave"))
    b = bins_per_octave
    low = round(b * log2(get_low(hz) / 440)) - 1
    return T[440 * 2.0^((low + k) / b) for k in 0:nbands+1]
end
const octave(hz::AbstractVector{<:AbstractFloat}; bins_per_octave::Int=12) = @. bins_per_octave * log2(hz / 440)

"""
    logspace

Geometrically spaced band centres between the two ends of the frequency
range (audioFlux `LOG`). Pass as `scale=logspace`. Same call forms as
[`htk`](@ref).
"""
const logspace(::Type{T}, hz::FreqRange, nbands::Int) where {T<:AbstractFloat} = begin
    get_low(hz) > 0 || throw(ArgumentError("the logspace scale needs a positive low frequency"))
    nbands ≥ 2 || throw(ArgumentError("logspace needs at least 2 bands"))
    lo, hi = log2(get_low(hz) / 440), log2(get_hi(hz) / 440)
    step = (hi - lo) / (nbands - 1)
    return T[440 * 2.0^v for v in LinRange(lo - step, hi + step, nbands + 2)]
end
const logspace(hz::AbstractVector{<:AbstractFloat}) = @. log2(hz / 440)

const AVAIL_SCALES = (htk, slaney, bark, linspace, erb, octave, logspace)
_band_edges(::Type{T}, scale, hz::FreqRange, nbands::Int, bins_per_octave::Int) where T =
    scale === octave ? octave(T, hz, nbands; bins_per_octave) : scale(T, hz, nbands)
_warp(scale, hz, bins_per_octave) = scale === octave ? octave(hz; bins_per_octave) : scale(hz)

# ---------------------------------------------------------------------------- #
#                          audioFlux filter styles                             #
# ---------------------------------------------------------------------------- #
const AVAIL_STYLES = (triangular, etsi, point, rect, hanning, hamming, blackman, bohman, kaiser, gauss)

# symmetric window of odd length used to shape one half of a band
_style_window(style, n::Int) = Vector{Float64}(style(n))

# nearest grid index of every edge (audioFlux rounds `nfft * f / sr`)
_nearest_bins(sfreq::AbstractVector, edges) = [argmin(abs.(sfreq .- e)) for e in edges]

# fill row k of `fb` with a window-shaped band: the rising half of a window
# of length 2(cur-left)+1 on bins left:cur, the falling half of a window of
# length 2(right-cur)+1 on bins cur+1:right (audioFlux __auditory_windowFilterBank)
function _window_band!(fb::AbstractMatrix{T}, k::Int, style, left::Int, cur::Int, right::Int) where T
    if style === point
        fb[k, cur] = one(T)
    elseif style === etsi
        cur > left && (@inbounds for j in left:cur; fb[k, j] = T(j - left) / T(cur - left); end)
        right > cur && (@inbounds for j in cur+1:right; fb[k, j] = T(right - j) / T(right - cur); end)
    elseif style === rect
        fb[k, left:right] .= one(T)
    else
        if cur > left
            w = _style_window(style, 2 * (cur - left) + 1)
            @inbounds for (i, j) in enumerate(left:cur)
                fb[k, j] = T(w[i])
            end
        end
        if right > cur
            m = right - cur
            w = _style_window(style, 2m + 1)
            @inbounds for (i, j) in enumerate(cur+1:right)
                fb[k, j] = T(w[m + 1 + i])
            end
        end
    end
    return fb
end

# ---------------------------------------------------------------------------- #
#                                 normalization                                #
# ---------------------------------------------------------------------------- #
"""
    area

Filterbank normalisation dividing every filter by its area (sum of its
weights); MATLAB `"area"`. Pass as `norm=area`.
"""
const area = (filterbank, bw) -> sum(filterbank, dims=2)

"""
    bandwidth

Filterbank normalisation dividing every filter by half its bandwidth
(MATLAB `"bandwidth"`, librosa's Slaney normalisation). Pass as `norm=bandwidth`.
"""
const bandwidth = (filterbank, bw) -> bw / 2

"""
    none_norm

No filterbank normalisation (MATLAB `"none"`). Pass as `norm=none_norm`.
"""
const none_norm = (filterbank, bw) -> 1

function normalize!(
    filterbank::AbstractMatrix{T},
    norm_func::Function,
    bw::AbstractVector{T}
) where {T<:AbstractFloat}
    weight_per_band = norm_func(filterbank, bw)
    @. filterbank /= (weight_per_band + (weight_per_band == 0))
end

# ---------------------------------------------------------------------------- #
#                           gammatone coefficients                             #
# ---------------------------------------------------------------------------- #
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

# ---------------------------------------------------------------------------- #
#                           design filterbank matrix                           #
# ---------------------------------------------------------------------------- #

"""
    auditory_fbank(sr::Int; kwargs...) -> FBank

Design an auditory-inspired filterbank with triangular filters.

Creates a bank of triangular bandpass filters distributed according to
perceptual frequency scales (mel, bark). Filters can be designed in linear
or warped frequency domains for different spectral analysis applications.

# Arguments
- `sr::Int`: Sampling rate in Hz (required)

# Keyword Arguments
- `sfreq::Union{AbstractVector{<:Real},Nothing}`: frequency grid (Hz)
  the filterbank is evaluated on. Any ascending grid works (an FFT grid, the
  geometric grid of a scalogram, ...), integer or float; it is converted to
  `T`. If `nothing`, the one-sided FFT grid of `nfft` is
  used. default = `nothing`
- `nfft::Int`: FFT length used to build the grid when `sfreq` is not given.
  Setting tips:
  default = `512`: good for sample rates around 16000 Hz,
  for sample rates around 4000 - 8000 Hz, would be better to set it at 256,
  while for sample rates around 44100 - 48000 Hz, set it at 1024,
  at 88200 and 96000 Hz, set it at 2048.
- `nbands::Int=26`: Number of filter bands. Common values:
  - 26: Standard for mel-frequency cepstral coefficients (MFCCs)
  - 40: Higher resolution for speech/audio analysis
  - 64-128: Very detailed spectral representation
  Setting tip:
  Depending on uses cases, if you are look for a feature that is very close to a
  specific frequnecy, then it would be good to go with a detailed
  representation.
  But if you are looking for a feature that is spanning around an interval of
  frequencies, then my adivice is to start with 26 bands, and then move around
  to match the best frequency center that isolate the feature you are
  looking for.
- `scale::Function`: Frequency scale function. Available options:
  - `htk`: HTK-style mel scale (default) - standard in speech recognition
  - `slaney`: Slaney-style mel scale - better low-frequency resolution
  - `bark`: Bark scale - based on critical bands of hearing
  - `linspace`, `erb`, `octave`, `logspace`: audioFlux's linear, ERB-rate,
    musical (`bins_per_octave` bins per octave) and geometric scales; for
    `linspace`, `octave` and `logspace` the `freqrange` bounds are the first
    and last band *centre*
- `style::Function=triangular`: shape of every band. `triangular` is the
  Slaney/MATLAB triangle; `etsi` (bin-based triangle), `point`, `rect`,
  `hanning`, `hamming`, `blackman`, `bohman`, `kaiser`, `gauss` are
  audioFlux's styles, evaluated on the grid bins nearest to the band edges
  (linear domain only)
- `bins_per_octave::Int=12`: bands per octave of the `octave` scale
- `norm::Function`: Normalization method:
  - `bandwidth`: normalize by half the filter bandwidth
  (energy preservation, default)
  - `area`: normalize by filter area (sum normalization)
  - `none_norm`: no normalization (raw triangular filters)
- `domain::Symbol`: Filter design domain:
  - `:linear`: Triangular filters with fixed edges in Hz (default)
  - `:warped`: Triangular filters uniformly spaced in perceptual scale
- `freqrange::FreqRange`: Frequency range as tuple `(min_freq, max_freq)` in Hz.
  Filters cover only this range.
  Default is full range (0, sr÷2), but keep in mind that you should play with
  frequency ranges to isolate the feature you are looking for and remove
  unwanted noise: buzz and static noise in the low end,
  crackle and hiss in the high end.

The returned object contains:
- Filter matrix
- Center frequencies of each band
- Bandwidth of each band
- Configuration metadata

# Frequency Scales

## HTK Mel Scale
Standard mel scale widely used in speech recognition:

Properties:
- Logarithmic mapping above ~1000 Hz
- Linear below ~1000 Hz
- Standard in Hidden Markov Model Toolkit (HTK)

## Slaney Mel Scale
Modified mel scale with piecewise linear/logarithmic mapping:

Properties:
- Better resolution at low frequencies

## Bark Scale
Based on critical bands of human hearing,
with piecewise corrections for extreme values.

# Design Domains

## Linear Domain (`:linear`)
Triangular filters with edges at specific frequencies:
- Simple, efficient implementation
- Filters have varying bandwidths in perceptual scale
- Standard for most applications

## Warped Domain (`:warped`)
Triangular filters with uniform spacing in perceptual scale:
- All filters have equal bandwidth in mel/bark domain
- Better models perceptual uniformity

# Normalization Methods

## Bandwidth Normalization
Normalizes each filter by half its bandwidth:
- Preserves energy across frequency
- Standard in speech processing
- Recommended for most applications

## Area Normalization
Normalizes each filter so sum of coefficients equals 1:
- Unit response to flat spectrum
- Useful for magnitude spectra

## No Normalization
Raw triangular filters without scaling:
- Preserves original filter shapes
- Useful for custom post-processing

# Examples

## Basic Usage - Speech Processing
```julia
# Standard 26-band mel filterbank for MFCC extraction
fb = auditory_fbank(16000; nfft=512, nbands=26, scale=htk)

# Get filterbank properties
filters = get_data(fb)      # 26×257 matrix
freqs = get_freq(fb)        # Center frequencies
bw = get_bandwidth(fb)      # Bandwidths
```

## High-Resolution Audio Analysis
```julia
# 64-band Slaney mel filterbank for music
fb = auditory_fbank(44100; 
    nfft=2048, 
    nbands=64, 
    scale=slaney, 
    freqrange=(20, 20000)
)
```

## Bark Scale for Psychoacoustic Analysis
```julia
# 24-band bark filterbank
fb = auditory_fbank(16000; 
    nfft=512, 
    nbands=24, 
    scale=bark,
    norm=area
)
```

## Warped Domain Design
```julia
# Uniform perceptual spacing
fb = auditory_fbank(16000; 
    nbands=40, 
    scale=htk, 
    domain=:warped
)
```
"""
function auditory_fbank(
    sr::Int;
    sfreq::Union{AbstractVector{<:Real},Nothing}=nothing,
    nfft::Int=512,
    nbands::Int=26,
    scale::Function=htk, # htk, slaney, bark, linspace, erb, octave, logspace
    norm::Function=bandwidth, # area, bandwidth, or none_norm
    domain::Symbol=:linear, # :linear, :warped
    freqrange::FreqRange=(0, sr÷2),
    style::Function=triangular, # triangular, point, rect, hanning, hamming, blackman, bohman, kaiser, gauss
    bins_per_octave::Int=12,
    T::Type=Float64
)::FBank
    if isnothing(sfreq)
        sfreq = (0:_onesided_length(nfft) - 1) .* (T(sr) / T(nfft))
    end

    # the grid may be integer (Stft keeps an integer Hz range): design in `T`
    T <: AbstractFloat || throw(ArgumentError("T must be an AbstractFloat type, got $T"))
    sfreq = T.(sfreq)
    scale in AVAIL_SCALES || throw(ArgumentError(
        "scale must be one of $(AVAIL_SCALES), got $scale"))
    style in AVAIL_STYLES || throw(ArgumentError(
        "style must be one of $(AVAIL_STYLES), got $style"))
    domain in (:linear, :warped) || throw(ArgumentError(
        "domain must be :linear or :warped, got $domain"))
    0 ≤ get_low(freqrange) < get_hi(freqrange) ≤ sr ÷ 2 || throw(ArgumentError(
        "freqrange must satisfy 0 ≤ low < high ≤ sr/2, got $freqrange with sr = $sr"))
    band_edges = _band_edges(T, scale, freqrange, nbands, bins_per_octave)
    # only the outermost edge may lie beyond the grid (a band centre or an
    # inner edge outside it would give empty bands)
    band_edges[end - 1] ≤ sfreq[end] * (1 + 4 * eps(T)) || throw(ArgumentError(
        "the frequency grid (up to $(round(sfreq[end], digits=1)) Hz) does not reach the last band centre " *
        "($(round(band_edges[end - 1], digits=1)) Hz); check freqrange"))

    filtfreq = collect(band_edges[2:(end - 1)])
    nbands = length(filtfreq)

    # bandwidth
    bw = @views band_edges[3:end] .- band_edges[1:(end - 2)]

    if style !== triangular
        # window-shaped bands on the nearest grid bins (audioFlux styles)
        domain == :linear || throw(ArgumentError("window styles are designed in the linear domain only"))
        bins = _nearest_bins(sfreq, band_edges)
        filterbank = zeros(T, nbands, length(sfreq))
        for k in 1:nbands
            _window_band!(filterbank, k, style, bins[k], bins[k + 1], bins[k + 2])
        end
        norm === none_norm || normalize!(filterbank, norm, Vector{T}(bw))
        return FBank(filterbank, filtfreq, Vector{T}(bw), sr, nbands, nameof(scale), norm, freqrange, sfreq)
    end

    # p[k]: first grid bin above edge k. An inner edge at the top of the grid
    # (a last band centred on sr/2, as linspace and logspace give for
    # freqrange = (.., sr÷2)) has none: its rise then runs to the last bin.
    p = [something(findfirst(sfreq .> edge), length(sfreq) + 1) for edge in band_edges]
    p[end] = min(p[end], length(sfreq))

    # create triangular filters for each band
    filterbank = zeros(T, nbands, length(sfreq))

    grid = collect(sfreq)
    # apply warping transformation if domain is warped
    domain == :warped && (band_edges = _warp(scale, band_edges, bins_per_octave); sfreq = _warp(scale, sfreq, bins_per_octave))

    for k in 1:nbands
        # rising side of triangle
        rise_range = p[k]:(p[k + 1] - 1)
        @views @. filterbank[k, rise_range] =
            (sfreq[rise_range] - band_edges[k]) /
            (band_edges[k + 1] - band_edges[k])
        # falling side of triangle
        fall_range = p[k + 1]:(p[k + 2] - 1)
        @views @. filterbank[k, fall_range] =
            (band_edges[k + 2] - sfreq[fall_range]) /
            (band_edges[k + 2] - band_edges[k + 1])
    end

    # normalization
    norm === none_norm || normalize!(filterbank, norm, bw)

    FBank(filterbank, filtfreq, bw, sr, nbands, nameof(scale), norm, freqrange, grid)
end

"""
    auditory_fbank(s::AbstractSpectrogram; kwargs...) -> FBank

Design an auditory filterbank from an existing stft spectrogram.

Convenience constructor that extracts sampling rate, frequency bins, and
FFT length from a stft spectrogram object, ensuring perfect compatibility
between the filterbank and the spectrum.

# Arguments
- `s::AbstractSpectrogram`: Audio 911's Stft Spectrogram object

# Keyword Arguments
Same as [`auditory_fbank(sr::Int; kwargs...)`](@ref), except `sfreq` is
the frequency grid of the spectrogram (`get_freq(s)`), so the filterbank
matches any front end (`Stft`, `Cwt`, ...). Available keywords:
- `nbands::Int`: Number of filter bands
- `scale::Function`: Frequency scale (`htk`, `slaney`, `bark`)
- `norm::Function`: Normalization (`bandwidth`, `area`, `none_norm`)
- `domain::Symbol`: Design domain (`:linear` or `:warped`)
- `freqrange::FreqRange`: Frequency range tuple

# Examples
```julia
# Load audio and compute spectrogram
test_files_dir()    = joinpath(dirname(@__FILE__), "test_files")
test_file(filename) = joinpath(test_files_dir(), filename)

audiofile = Audio911.load(wav_file, format=Float64)
frames = Frames(
    audiofile;
    winsize=1024,
    winstep=512,
    type=hamming,
    periodic=true
)
stft = Stft(frames; spectrum=power)
fbank = auditory_fbank(
    stft;
    nbands=26,
    norm=bandwidth,
    domain=:linear,
    freqrange=(100,1000)
)
fb, f, bw = get_data(fbank), get_freq(fbank), get_bandwidth(fbank)
```

# See Also
- [`auditory_fbank(sr::Int; kwargs...)`](@ref): Standalone filterbank design
- [`Stft`](@ref): Stft Spectrogram computation
"""
auditory_fbank(s::AbstractSpectrogram; kwargs...) =
    auditory_fbank(get_sr(s); sfreq=get_freq(s), T=eltype(s), kwargs...)

"""
    gammatone_fbank(sr::Int; kwargs...) -> FBank

Design an ERB-scale filterbank using gammatone filters.

Creates a bank of gammatone filters that model the frequency selectivity
of the human cochlea. Filters are spaced uniformly on the Equivalent
Rectangular Bandwidth (ERB) scale, providing superior perceptual modeling
compared to triangular mel/bark filters.

# Arguments
- `sr::Int`: Sampling rate in Hz (required)

# Keyword Arguments
- `nfft::Int`: FFT length used to build the grid when `sfreq` is not given.
  Setting tips:
  default = `512`: good for sample rates around 16000 Hz,
  for sample rates around 4000 - 8000 Hz, would be better to set it at 256,
  while for sample rates around 44100 - 48000 Hz, set it at 1024,
  at 88200 and 96000 Hz, set it at 2048.
- `nbands::Int=26`: Number of filter bands. Common values:
  - 26: Standard for mel-frequency cepstral coefficients (MFCCs)
  - 40: Higher resolution for speech/audio analysis
  - 64-128: Very detailed spectral representation
  Setting tip:
  Depending on uses cases, if you are look for a feature that is very close to a
  specific frequnecy, then it would be good to go with a detailed
  representation.
  But if you are looking for a feature that is spanning around an interval of
  frequencies, then my adivice is to start with 26 bands, and then move around
  to match the best frequency center that isolate the feature you are
  looking for.
- `norm::Function`: Normalization method:
  - `bandwidth`: normalize by half the filter bandwidth
  (energy preservation, default)
  - `area`: normalize by filter area (sum normalization)
  - `none_norm`: no normalization (raw triangular filters)
- `freqrange::FreqRange`: Frequency range as tuple `(min_freq, max_freq)` in Hz.
  Filters cover only this range.
  Default is full range (0, sr÷2), but keep in mind that you should play with
  frequency ranges to isolate the feature you are looking for and remove
  unwanted noise: buzz and static noise in the low end,
  crackle and hiss in the high end.
- `sfreq`: frequency grid, as in [`auditory_fbank`](@ref)

The filter responses are evaluated directly on the grid, and every bin
strictly between DC and Nyquist is doubled (one-sided spectrum convention of
MATLAB's `designAuditoryFilterBank`).

# Examples

## Basic Usage - Auditory Model
```julia
# Standard 40-band ERB filterbank
fb = gammatone_fbank(16000; nfft=512, nbands=40)

# Get filterbank properties
filters = get_data(fb)      # 40×257 matrix
freqs = get_freq(fb)        # Center frequencies in Hz
bw = get_bandwidth(fb)      # ERB bandwidths
```

## High-Resolution Cochlear Model
```julia
# 128-band ERB filterbank for detailed auditory analysis
fb = gammatone_fbank(44100; 
    nfft=2048, 
    nbands=128, 
    freqrange=(20, 20000)
)
# Filters span entire audible range with ERB spacing
```
"""
function gammatone_fbank(
    sr::Int;
    sfreq::Union{AbstractVector{<:Real},Nothing}=nothing,
    nfft::Int=512,
    nbands::Int=26,
    norm::Function=bandwidth, # area, bandwidth, or none_norm
    freqrange::FreqRange=(0, round(Int, sr / 2)),
    T::Type=Float64
)
    if isnothing(sfreq)
        sfreq = (0:_onesided_length(nfft) - 1) .* (T(sr) / T(nfft))
    end
    # the grid may be integer (Stft keeps an integer Hz range): design in `T`
    T <: AbstractFloat || throw(ArgumentError("T must be an AbstractFloat type, got $T"))
    sfreq = T.(sfreq)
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
    # this happens before the normalisation so that `area` sums the response
    # over the full two-sided grid, as MATLAB does.
    nyq = T(sr) / 2
    tol = 8 * eps(T) * nyq
    @inbounds for k in 1:nf
        f = sfreq[k]
        (f > tol && f < nyq - tol) && (filterbank[:, k] .*= 2)
    end

    norm === none_norm || normalize!(filterbank, norm, bw)

    FBank(filterbank, filtfreq, bw, sr, nbands, :erb, norm, freqrange, sfreq)
end

"""
    gammatone_fbank(s::AbstractSpectrogram; kwargs...) -> FBank

Design a gammatone ERB filterbank from an existing spectrogram.

Convenience constructor that extracts sampling rate and FFT length from a
stft spectrogram object, ensuring perfect compatibility between the filterbank
and the spectrum.

# Arguments
- `s::AbstractSpectrogram`: Audio 911's Stft Spectrogram object

# Keyword Arguments
Same as [`gammatone_fbank(sr::Int; kwargs...)`](@ref), except `sfreq` is
the frequency grid of the spectrogram (`get_freq(s)`):
- `nbands::Int`: Number of ERB-spaced filter bands
- `norm::Function`: Normalization method
- `freqrange::FreqRange`: Frequency range tuple

# Examples

```julia
# Load audio and compute spectrogram
test_files_dir()    = joinpath(dirname(@__FILE__), "test_files")
test_file(filename) = joinpath(test_files_dir(), filename)

audiofile = Audio911.load(wav_file, format=Float64)
frames = Frames(
    audiofile;
    winsize=1024,
    winstep=512,
    type=hamming,
    periodic=true
)
stft = Stft(frames; spectrum=power)
fbank = gammatone_fbank(stft; nbands=26, norm=bandwidth, freqrange=(100,1000))
fb, f, bw = get_data(fbank), get_freq(fbank), get_bandwidth(fbank)
```
Also
- [`gammatone_fbank(sr::Int; kwargs...)`](@ref): Standalone filterbank design
- [`Stft`](@ref): Stft Spectrogram computation
"""
gammatone_fbank(s::AbstractSpectrogram; kwargs...) =
    gammatone_fbank(get_sr(s); sfreq=get_freq(s), T=eltype(s), kwargs...)
