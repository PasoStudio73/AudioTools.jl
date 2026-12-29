# ---------------------------------------------------------------------------------------- #
#                                    macro descriptors                                     #
# ---------------------------------------------------------------------------------------- #
# Every descriptor is a struct with one value per frame, its parent stage and a setup
# record; the macro only writes the boilerplate.
#
#     @descriptor Centroid SpectralSetup """docstring"""
#
# expands, when the file is loaded, to
# - `struct Centroid{T,S} <: AbstractSpectral{T}` with its docstring and the fields
#   `spec` (one value per frame), `parent` (the input spectrogram, of type S) and `setup`
# - the methods `eltype`, `get_parent` and the one-line `show`
#
# The constructor from a spectrogram is not generated: write it after the macro call, as
# `Centroid{T,typeof(s)}(values, s, setup)`. `get_data`, `get_setup`, `get_sr` and
# `get_nframes` are defined once for `AbstractSpectral`, at the end of this file; they
# need the field names above and a setup with a field `sr`.
#
# The arguments are syntax, not values: `name` and `setup` arrive as symbols and `doc` as
# a literal string (no `$` interpolation). The setup type must already be defined.
# - `$x` inserts an argument into the generated code (`quote ... end`)
# - `esc(x)` keeps a name as written. Without it Julia renames what the macro defines, to
#   avoid clashes with the caller's names: an unescaped `get_parent` would define a hidden
#   function instead of adding a method. `Base.eltype` and `Base.show` are qualified, so
#   they need no `esc`
# - `Core.@doc` attaches the docstring, which is not automatic inside a `quote`
macro descriptor(name::Symbol, setup::Symbol, doc::String)
    quote
        Core.@doc $doc struct $(esc(name)){
            T<:AbstractFloat,S<:AbstractSpectrogram{T}
        } <: AbstractSpectral{T}
            spec::Vector{T}
            parent::S
            setup::$(esc(setup)){T}
        end
        Base.eltype(::$(esc(name)){T,S}) where {T,S} = T
        $(esc(:get_parent))(s::$(esc(name))) = s.parent

        function Base.show(io::IO, s::$(esc(name)){T,S}) where {T,S}
            print(io, $(string(name)),
                "{", nameof(S), ",", T, "}(", length(s.spec), " frames)"
            )
        end
    end
end

# ---------------------------------------------------------------------------------------- #
#                                        descriptors                                       #
# ---------------------------------------------------------------------------------------- #
@descriptor Centroid SpectralSetup """
    Centroid(spec::{AbstractSpectrogram{T}}) -> Centroid

Spectral centroid `Σ f·S / Σ S` of every frame, in Hz (MATLAB `spectralCentroid`).
"""
Centroid(s::AbstractSpectrogram{T}) where {T<:AbstractFloat} =
    Centroid{T,typeof(s)}(_centroid(_bins_frames(s), get_freq(s)), s, SpectralSetup{T}(get_sr(s)))

@descriptor Crest SpectralSetup """
    Crest(spec::AbstractSpectrogram{T}) -> Crest

Spectral crest `max(S) / mean(S)` of every frame (MATLAB `spectralCrest`).
"""
Crest(s::AbstractSpectrogram{T}) where {T<:AbstractFloat} =
    Crest{T,typeof(s)}(_crest(_bins_frames(s)), s, SpectralSetup{T}(get_sr(s)))

@descriptor Decrease SpectralSetup """
    Decrease(spec::AbstractSpectrogram{T}) -> Decrease

Spectral decrease `Σ_{k≥2} (S_k - S_1)/(k-1) / Σ_{k≥2} S_k` (MATLAB `spectralDecrease`).
"""
Decrease(s::AbstractSpectrogram{T}) where {T<:AbstractFloat} =
    Decrease{T,typeof(s)}(_decrease(_bins_frames(s)), s, SpectralSetup{T}(get_sr(s)))

@descriptor Entropy SpectralEntropySetup """
    Entropy(spec::AbstractSpectrogram{T}; normalize=true) -> Entropy

Normalised spectral entropy `-Σ p log2 p / log2(nbins)` with `p = S/ΣS`
(MATLAB `spectralEntropy`). `normalize=false` drops the division by
`log2(nbins)` (audioFlux `entropy(is_norm=False)`). Empty frames give 0.
"""
Entropy(s::AbstractSpectrogram{T}; normalize::Bool=true) where {T<:AbstractFloat} =
    Entropy{T,typeof(s)}(_entropy(_bins_frames(s); normalize), s, SpectralEntropySetup{T}(get_sr(s), normalize))

@descriptor Flatness SpectralSetup """
    Flatness(spec::AbstractSpectrogram{T}) -> Flatness

Spectral flatness, geometric over arithmetic mean of the bins (MATLAB `spectralFlatness`).
"""
Flatness(s::AbstractSpectrogram{T}) where {T<:AbstractFloat} =
    Flatness{T,typeof(s)}(_flatness(_bins_frames(s)), s, SpectralSetup{T}(get_sr(s)))

@descriptor Flux SpectralFluxSetup """
    Flux(spec::AbstractSpectrogram{T}; p=2, step=1, positive=false, root=true, mean=false) -> Flux

Spectral flux, the `p`-norm of the difference between frame `t` and frame
`t - step` (MATLAB `spectralFlux` with `NormType=p`); the first `step`
frames are 0. The other keywords give audioFlux's variants
(`flux(step, p, is_positive, is_exp, tp)`): `positive=true` keeps only the
increases (half-wave rectification), `root=false` returns `Σ d^p` without
the `1/p` power (audioFlux's default), `mean=true` divides the sum by the
number of bins.
"""
Flux(s::AbstractSpectrogram{T}; p::Real=2, step::Int=1, positive::Bool=false,
             root::Bool=true, mean::Bool=false) where {T<:AbstractFloat} = begin
    step ≥ 1 || throw(ArgumentError("step must be ≥ 1"))
    p > 0 || throw(ArgumentError("p must be positive"))
    Flux{T,typeof(s)}(_flux(_bins_frames(s), p; step, positive, root, mean), s,
                                      SpectralFluxSetup{T}(get_sr(s), Float64(p), step, positive, root, mean))
end

@descriptor Kurtosis SpectralSetup """
    Kurtosis(spec::AbstractSpectrogram{T}) -> Kurtosis

Spectral kurtosis, fourth standardised moment of the spectrum around its
centroid (MATLAB `spectralKurtosis`).
"""
Kurtosis(s::AbstractSpectrogram{T}) where {T<:AbstractFloat} =
    Kurtosis{T,typeof(s)}(_kurtosis(_bins_frames(s), get_freq(s)), s, SpectralSetup{T}(get_sr(s)))

@descriptor Loudness LoudnessSetup """
#     Loudness(spec::Union{Stft,LinSpec}; frequency_resolution=0.1) -> Loudness

# Loudness of every frame in sones, by Praat's excitation pattern (see
# [`excitation_praat`](@ref)): the frame's power spectrum in Pa/Hz, summed into bands of
# `frequency_resolution` bark on Praat's bark scale, convolved with the masking filter,
# converted to phon per band and to `dbark Σ 2^((phon - 40) / 10)` sones. This is the
# loudness of Praat's cochleagram frames without forward masking; the frames carry the
# front end's window (Praat's cochleagram uses a 30 ms Hann window). The input must be a
# power spectrum of a signal in Pa; with a [`LinSpec`](@ref) the bins outside its
# frequency range carry no energy.
# """

@descriptor Rolloff SpectralRolloffSetup """
    Rolloff(spec::AbstractSpectrogram{T}; threshold=0.95) -> Rolloff

Roll-off frequency: the bin below which `threshold` of the frame energy lies
(MATLAB `spectralRolloffPoint`), in Hz.
"""
Rolloff(s::AbstractSpectrogram{T}; threshold::Real=0.95) where {T<:AbstractFloat} =
    Rolloff{T,typeof(s)}(_rolloff(_bins_frames(s), get_freq(s), threshold), s,
                                         SpectralRolloffSetup{T}(get_sr(s), Float64(threshold)))

@descriptor Skewness SpectralSetup """
    Skewness(spec::AbstractSpectrogram{T}) -> Skewness

Spectral skewness, third standardised moment around the centroid (MATLAB `spectralSkewness`).
"""
Skewness(s::AbstractSpectrogram{T}) where {T<:AbstractFloat} =
    Skewness{T,typeof(s)}(_skewness(_bins_frames(s), get_freq(s)), s, SpectralSetup{T}(get_sr(s)))

@descriptor Slope SpectralSetup """
    Slope(spec::AbstractSpectrogram{T}) -> Slope

Spectral slope, the linear regression slope of the spectrum against
frequency (MATLAB `spectralSlope`).
"""
Slope(s::AbstractSpectrogram{T}) where {T<:AbstractFloat} =
    Slope{T,typeof(s)}(_slope(_bins_frames(s), get_freq(s)), s, SpectralSetup{T}(get_sr(s)))

@descriptor Spread SpectralSetup """
    Spread(spec::AbstractSpectrogram{T}) -> Spread

Spectral spread, standard deviation of the spectrum around its centroid in
Hz (MATLAB `spectralSpread`).
"""
function Spread(s::AbstractSpectrogram{T}) where {T<:AbstractFloat}
    S, f = _bins_frames(s), get_freq(s)
    Spread{T,typeof(s)}(_spread(S, f, _centroid(S, f)), s, SpectralSetup{T}(get_sr(s)))
end

@descriptor BandwidthSpec SpectralBandwidthSetup """
    BandwidthSpec(spec::AbstractSpectrogram{T}; p=2, normalize=true) -> BandwidthSpec

librosa's `spectral_bandwidth`: `(Σ p̃(k) |f(k) - centroid|^p)^(1/p)` with the
spectrum normalised to unit sum. For `p=2` it equals [`Spread`](@ref).
`normalize=false` weights by the spectrum itself (audioFlux `band_width`).
"""
BandwidthSpec(s::AbstractSpectrogram{T}; p::Real=2, normalize::Bool=true) where {T<:AbstractFloat} =
    BandwidthSpec{T,typeof(s)}(_bandwidth(_bins_frames(s), get_freq(s), p; normalize), s,
                                           SpectralBandwidthSetup{T}(get_sr(s), Float64(p), normalize))

# ---------------------------------------------------------------------------- #
#                                    methods                                   #
# ---------------------------------------------------------------------------- #
"""
    get_data(s::AbstractSpectral) -> Vector

One value per frame.
"""
@inline get_data(s::AbstractSpectral)  = s.spec
@inline get_setup(s::AbstractSpectral) = s.setup
@inline get_sr(s::AbstractSpectral)    = s.setup.sr
@inline get_nframes(s::AbstractSpectral) = length(s.spec)
