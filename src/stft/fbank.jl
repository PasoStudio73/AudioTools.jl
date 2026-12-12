# ---------------------------------------------------------------------------------------- #
#                                     filterbank setup                                     #
# ---------------------------------------------------------------------------------------- #
# The linspace, ERB, octave and log scales and the window filter styles are
# ported from audioFlux's filterbank/ (MIT licence, Copyright (c) 2023
# libAudioFlux).
struct FBankSetup{T<:AbstractFloat,S<:AbstractScale} <: AbstractSetup
    sr::Int
    nbands::Int
    norm::Type{<:AbstractNormalization}
    domain::Type{<:AbstractDomain}
    window::Type{<:AbstractWindow}
    freqrange::FreqRange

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
@inline get_scale(::FBankSetup{T,S}) where {T,S} = S

# ---------------------------------------------------------------------------------------- #
#                                filterbank data                               #
# ---------------------------------------------------------------------------------------- #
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
        # frequency of every column; defaults to a uniform one-sided FFT grid
        grid::AbstractVector=range(0, sr / 2; length=size(filterbank, 2));
        kwargs...
    ) where {T<:AbstractFloat}
        length(grid) == size(filterbank, 2) || throw(ArgumentError(
            "the grid has $(length(grid)) points but the filterbank $(size(filterbank, 2)) columns"))
        new{T}(
            Matrix{T}(filterbank),
            Vector{T}(filtfreq),
            Vector{T}(bw),
            Vector{T}(grid),
            FBankSetup{T}(sr; kwargs...)
        )
    end
end

# ---------------------------------------------------------------------------------------- #
#                                    methods                                   #
# ---------------------------------------------------------------------------------------- #
"""
    get_data(f::FBank) -> AbstractArray

Get the filter bank, returned as an M-by-N matrix,
where M is the number of bands,
and N is the number of frequency points of a one-sided spectrum.
"""
@inline get_data(f::FBank) = f.fbank
Base.eltype(::FBank{T}) where T = T
@inline get_freq(f::FBank) = f.freq
@inline get_bandwidth(f::FBank) = f.bw
@inline get_sr(f::FBank) = f.setup.sr
@inline get_nbands(f::FBank) = f.setup.nbands
@inline get_scale(f::FBank) = get_scale(f.setup)
@inline get_domain(f::FBank) = f.setup.domain
@inline get_window(f::FBank) = f.setup.window
@inline get_norm(f::FBank) = f.setup.norm
@inline get_freqrange(f::FBank) = f.setup.freqrange

# ---------------------------------------------------------------------------------------- #
#                                     show                                     #
# ---------------------------------------------------------------------------------------- #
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
    fb::AbstractMatrix{T}, k::Int, window::Type{<:AbstractWindow}, left::Int, cur::Int, right::Int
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
#                           gammatone coefficients                             #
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

# ---------------------------------------------------------------------------------------- #
#                           design filterbank matrix                           #
# ---------------------------------------------------------------------------------------- #

# ---------------------------------------------------------------------------------------- #
#                                      band design                                         #
# ---------------------------------------------------------------------------------------- #
# Both return the `nbands x length(grid)` filterbank for the `nbands + 2` band `edges`
# (Hz), evaluated on the ascending frequency `grid` (Hz).

# Triangular bands on the exact edge frequencies (MATLAB designAuditoryFilterBank,
# librosa): band k rises from edges[k] to 1 at edges[k+1] and falls to edges[k+2],
# linearly on the axis of the domain D (Hz for Linear, scale units for Warped).
function _triangles(
    D::Type{<:AbstractDomain},
    S::Type{<:AbstractScale},
    edges::AbstractVector{T},
    grid::AbstractVector{T}
) where {T<:AbstractFloat}
    nbands, nbins = length(edges) - 2, length(grid)
    # p[k]: first grid bin above edge k. `warp` is increasing, so the bins are the same
    # on every axis: find them in Hz. An inner edge at the top of the grid (a last band
    # centred on sr/2, as LinSpace and LogSpace give for freqrange = (.., sr÷2)) has
    # none: its rise then runs to the last bin.
    p = [searchsortedlast(grid, e) + 1 for e in edges]
    p[end] = min(p[end], nbins)

    e = design_axis(D, S, edges)
    x = design_axis(D, S, grid)
    filterbank = zeros(T, nbands, nbins)
    @inbounds for k in 1:nbands
        for j in p[k]:p[k+1]-1      # rising side
            filterbank[k, j] = (x[j] - e[k]) / (e[k+1] - e[k])
        end
        for j in p[k+1]:p[k+2]-1    # falling side
            filterbank[k, j] = (e[k+2] - x[j]) / (e[k+2] - e[k+1])
        end
    end
    return filterbank
end

# Window-shaped bands on the grid bins nearest to the edges (audioFlux styles).
function _window_bands(
    window::Type{<:AbstractWindow},
    edges::AbstractVector{T},
    grid::AbstractVector{T}
) where {T<:AbstractFloat}
    bins = _nearest_bins(grid, edges)
    filterbank = zeros(T, length(edges) - 2, length(grid))
    for k in axes(filterbank, 1)
        _window_band!(filterbank, k, window, bins[k], bins[k+1], bins[k+2])
    end
    return filterbank
end

# design_bands(D, S, window, edges, grid): the filterbank of domain D
# Linear and Warped draw triangles only; Bins takes any window
function design_bands(
    D::Type{<:Union{Linear,Warped}},
    S::Type{<:AbstractScale},
    window::Type{<:AbstractWindow},
    edges::AbstractVector{T},
    grid::AbstractVector{T}
) where {T<:AbstractFloat}
    window === Bartlett || throw(ArgumentError(
        "the $(nameof(D)) domain designs triangular bands (window=Bartlett), got $window; " *
        "use domain=Bins for other window shapes"))
    return _triangles(D, S, edges, grid)
end

design_bands(
    ::Type{Bins},
    ::Type{<:AbstractScale},
    window::Type{<:AbstractWindow},
    edges::AbstractVector{T},
    grid::AbstractVector{T}
) where {T<:AbstractFloat} = _window_bands(window, edges, grid)

# ---------------------------------------------------------------------------------------- #
#                                     auditory fbank                                       #
# ---------------------------------------------------------------------------------------- #
"""
    auditory_fbank(sr::Int; kwargs...) -> FBank

Design an auditory filterbank: `nbands` bands placed on a perceptual frequency scale
(mel, bark, ERB, ...), evaluated on a frequency grid, MATLAB's
`designAuditoryFilterBank`.

# Keyword Arguments
- `sfreq=nothing`: ascending frequency grid (Hz) the filterbank is evaluated on: an
  FFT grid, the geometric grid of a scalogram, ...; integer or float, converted to
  `T`. With `nothing`, the one-sided FFT grid of `nfft` is used.
- `nfft::Int=512`: FFT length of the grid when `sfreq` is not given. 512 suits sample
  rates around 16 kHz; use 256 around 4–8 kHz, 1024 at 44.1–48 kHz and 2048 at
  88.2–96 kHz.
- `nbands::Int=26`: number of bands. 26 is the MFCC standard, 40 gives more
  resolution for speech, 64–128 a detailed spectral representation. To isolate a
  feature close to a specific frequency use more bands; for a feature spread over
  an interval, start from 26 and adjust until the centres isolate it.
- `scale=Htk`: frequency scale, [`Htk`](@ref) or [`Slaney`](@ref) mel,
  [`Bark`](@ref), [`Erb`](@ref), or audioFlux's [`LinSpace`](@ref),
  [`LogSpace`](@ref) and [`Octave`](@ref) (`Octave{B}`: `B` bands per octave). For
  `LinSpace`, `LogSpace` and `Octave` the `freqrange` bounds are band *centres*;
  see each scale.
- `norm=Bandwidth`: band normalization, [`Bandwidth`](@ref), [`Area`](@ref) or
  [`NoNorm`](@ref).
- `domain=Linear`: how the bands are drawn. [`Linear`](@ref) and [`Warped`](@ref)
  draw triangles on the exact edge frequencies, straight in Hz or in scale units;
  [`Bins`](@ref) draws `window` on the grid bins nearest to the edges (audioFlux).
- `window=Bartlett`: band shape. `Linear` and `Warped` take `Bartlett` only (the
  triangle); `Bins` takes any window: `Bartlett` (audioFlux `ETSI`),
  [`Hanning`](@ref), [`Hamming`](@ref), [`Blackman`](@ref), [`Bohman`](@ref),
  [`Kaiser`](@ref), [`Gauss`](@ref), [`Rect`](@ref), [`Point`](@ref), ...
- `freqrange::FreqRange=(0, sr÷2)`: frequency range in Hz. Narrow it to isolate the
  feature you are looking for: buzz and static noise sit in the low end, crackle and
  hiss in the high end.
- `T::Type{<:AbstractFloat}=Float64`: element type of the filterbank.

# Throws
`ArgumentError` if `freqrange` is not `0 ≤ low < high ≤ sr/2`, if the grid does not
reach the last band centre, or for a window other than `Bartlett` in the `Linear`
or `Warped` domain; see the scales for their own limits.

# Examples
```julia
fb = auditory_fbank(16000; nbands=26)                                   # HTK mel, MFCC
fb = auditory_fbank(44100; nfft=2048, nbands=64, scale=Slaney, freqrange=(20, 20000))
fb = auditory_fbank(16000; nbands=24, scale=Bark, norm=Area)
fb = auditory_fbank(16000; nbands=40, domain=Warped)                    # straight in mel
fb = auditory_fbank(16000; nbands=40, domain=Bins, window=Hanning)      # audioFlux style
fb = auditory_fbank(16000; nbands=40, domain=Bins)                      # audioFlux ETSI

get_data(fb)        # nbands x nbins matrix
get_freq(fb)        # band centres, Hz
get_bandwidth(fb)   # distance between the outer edges of every band, Hz
```
"""
function auditory_fbank(
    sr::Int;
    sfreq::Union{AbstractVector{<:Real},Nothing}=nothing,
    nfft::Int=512,
    nbands::Int=26,
    scale::Type{<:AbstractScale}=Htk,
    norm::Type{<:AbstractNormalization}=Bandwidth,
    domain::Type{<:AbstractDomain}=Linear,
    window::Type{<:AbstractWindow}=Bartlett,
    freqrange::FreqRange=(0, sr÷2),
    T::Type{<:AbstractFloat}=Float64
)
    0 ≤ get_low(freqrange) < get_hi(freqrange) ≤ sr ÷ 2 || throw(ArgumentError(
        "freqrange must satisfy 0 ≤ low < high ≤ sr/2, got $freqrange with sr = $sr"))

    # the grid may be integer (Stft keeps an integer Hz range): design in `T`
    grid = isnothing(sfreq) ?
        collect((0:_onesided_length(nfft)-1) .* (T(sr) / T(nfft))) :
        Vector{T}(sfreq)

    edges = band_edges(scale, T, freqrange, nbands)
    # only the outermost edge may lie beyond the grid (a band centre or an
    # inner edge outside it would give empty bands)
    edges[end-1] ≤ grid[end] * (1 + 4eps(T)) || throw(ArgumentError(
        "the frequency grid (up to $(round(grid[end], digits=1)) Hz) does not reach the last band centre " *
        "($(round(edges[end-1], digits=1)) Hz); check freqrange"))

    filtfreq = edges[2:end-1]
    bw = edges[3:end] .- edges[1:end-2]

    filterbank = design_bands(domain, scale, window, edges, grid)
    normalize!(norm, filterbank, bw)

    return FBank(filterbank, filtfreq, bw, sr, grid;
        nbands=length(filtfreq), scale, norm, domain, window, freqrange)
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
matches any front end (`Stft`, `Cwt`, ...) and `T` is its element type:
`nbands`, `scale`, `norm`, `domain`, `window` and `freqrange`.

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
    type=Hamming,
    periodic=true
)
stft = Stft(frames; spectrum=power)
fbank = auditory_fbank(
    stft;
    nbands=26,
    norm=Bandwidth,
    domain=Linear,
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
- `norm=Bandwidth`: band normalization, [`Bandwidth`](@ref), [`Area`](@ref) or
  [`NoNorm`](@ref)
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
    norm::Type{<:AbstractNormalization}=Bandwidth,
    freqrange::FreqRange=(0, sr÷2),
    T::Type{<:AbstractFloat}=Float64
)
    if isnothing(sfreq)
        sfreq = (0:_onesided_length(nfft) - 1) .* (T(sr) / T(nfft))
    end
    # the grid may be integer (Stft keeps an integer Hz range): design in `T`
    sfreq = Vector{T}(sfreq)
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

    normalize!(norm, filterbank, bw)

    # gammatone responses, not windows: `window` keeps the setup default
    FBank(filterbank, filtfreq, bw, sr, sfreq; nbands, scale=Erb, norm, freqrange)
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
- `norm`: band normalization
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
    type=Hamming,
    periodic=true
)
stft = Stft(frames; spectrum=power)
fbank = gammatone_fbank(stft; nbands=26, norm=Bandwidth, freqrange=(100,1000))
fb, f, bw = get_data(fbank), get_freq(fbank), get_bandwidth(fbank)
```
Also
- [`gammatone_fbank(sr::Int; kwargs...)`](@ref): Standalone filterbank design
- [`Stft`](@ref): Stft Spectrogram computation
"""
gammatone_fbank(s::AbstractSpectrogram; kwargs...) =
    gammatone_fbank(get_sr(s); sfreq=get_freq(s), T=eltype(s), kwargs...)
