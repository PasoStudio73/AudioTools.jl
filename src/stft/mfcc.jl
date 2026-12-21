# ---------------------------------------------------------------------------------------- #
#                                        mfcc setup                                        #
# ---------------------------------------------------------------------------------------- #
"""
    MfccSetup{T,R,D} <: AbstractSetup

Parameters a cepstrum ([`Mfcc`](@ref) or [`Gtcc`](@ref)) was computed with,
stored in its `setup` field. Every field and type parameter mirrors the
keyword of the same name in [`Mfcc`](@ref Mfcc(::AbstractSpectrogram)).
The two type-valued keywords are type parameters, so code that dispatches on
the setup is compiled for the exact rectifier and DCT.

# Type parameters
- `T<:AbstractFloat`: element type of the coefficients
- `R<:AbstractRectifier`: rectification applied to the bands
  ([`Mlog`](@ref), [`Nlog`](@ref), [`CubicRoot`](@ref) or [`Db`](@ref))
- `D<:AbstractDct`: DCT matrix ([`OrthoDct`](@ref), [`HtkDct`](@ref) or [`PlainDct`](@ref))

# Fields
- `sr::Int`: sample rate of the source audio, in Hz
- `ncoeffs::Int`: number of DCT coefficients kept
- `dither::T`: dither setting, only used to pick the default `floor`
  (`0`: `floatmin(T)`, otherwise `1e-8`)
- `floor::T`: lower bound applied to the bands before rectification
- `lifter::Int`: cepstral lifter length, `0` for no liftering
- `lifter_offset::Int`: offset added to the coefficient index before liftering
- `first::Int`: 0-based index of the first DCT coefficient kept
- `top_db::T`: dynamic-range clip of the rectified bands, `-Inf` when disabled

    MfccSetup{T}(sr; ncoeffs, kwargs...)

Keyword constructor; the keywords and their defaults are those of
[`Mfcc`](@ref Mfcc(::AbstractSpectrogram)), except that `ncoeffs` is required
(its default depends on the number of bands, which the setup does not know).
"""
struct MfccSetup{
    T<:AbstractFloat,
    R<:AbstractRectifier,
    D<:AbstractDct
} <: AbstractSetup{T}
    sr::Int
    ncoeffs::Int
    dither::T
    floor::T
    lifter::Int
    lifter_offset::Int
    first::Int
    top_db::T

    # keyword constructor, called by `cepstrum` with the user's keywords;
    # `rect` and `dct` become the type parameters R and D; every Real is converted to T
    function MfccSetup{T}(
        sr::Int;
        ncoeffs::Int,
        rect::Type{<:AbstractRectifier}=Mlog,
        dither::Real=zero(T),
        floor::Real=iszero(dither) ? floatmin(T) : T(1e-8),
        dct::Type{<:AbstractDct}=OrthoDct,
        lifter::Int=0,
        lifter_offset::Int=0,
        first::Int=0,
        top_db::Real=(-Inf),
    ) where {T<:AbstractFloat}
    new{T,rect,dct}(
        sr,
        ncoeffs,
        dither,
        floor,
        lifter,
        lifter_offset,
        first,
        top_db
    )
    end
end

# ---------------------------------------------------------------------------------------- #
#                                    mfcc setup getters                                    #
# ---------------------------------------------------------------------------------------- #
# Internal: one getter per field and type parameter of `MfccSetup`; `cepstrum` reads
# its parameters through these. `get_rect` and `get_dct` return the R and D types.
# @inline get_resolution(::MfccSetup{T}) where {T} = T
@inline get_rect(::MfccSetup{T,R}) where {T,R} = R
@inline get_dct(::MfccSetup{T,R,D}) where {T,R,D} = D

@inline get_sr(s::MfccSetup) = s.sr
@inline get_ncoeffs(s::MfccSetup) = s.ncoeffs
@inline get_dither(s::MfccSetup) = s.dither
@inline get_floor(s::MfccSetup) = s.floor
@inline get_lifter(s::MfccSetup) = s.lifter
@inline get_lifter_offset(s::MfccSetup) = s.lifter_offset
@inline get_first(s::MfccSetup) = s.first
@inline get_top_db(s::MfccSetup) = s.top_db

# ---------------------------------------------------------------------------------------- #
#                                      mfcc structs                                        #
# ---------------------------------------------------------------------------------------- #
"""
    Mfcc{T,S} <: AbstractCepstrum{T}

Mel-frequency cepstral coefficients (MATLAB's `mfcc` / `cepstralCoefficients`),
the cepstrum of a band spectrogram. Build one with
[`Mfcc(bands; kwargs...)`](@ref Mfcc(::AbstractSpectrogram)).

# Type parameters
- `T<:AbstractFloat`: element type of the coefficients
- `S<:AbstractSpectrogram`: type of the band spectrogram the coefficients were
  computed from, usually a [`MelSpec`](@ref) or [`BarkSpec`](@ref)

# Fields
- `bands::Matrix{T}`: the coefficients, stored as `ncoeffs x frames`
- `parent::S`: the band spectrogram they were computed from
- `setup::MfccSetup`: the parameters used, see [`MfccSetup`](@ref)

See also [`Gtcc`](@ref), the same cepstrum computed from an [`ErbSpec`](@ref).
"""
struct Mfcc{T<:AbstractFloat, S<:AbstractSpectrogram} <: AbstractCepstrum{T}
    bands::Matrix{T}
    parent::S
    setup::MfccSetup{T}
end

"""
    Gtcc{T,S} <: AbstractCepstrum{T}

Gammatone cepstral coefficients (MATLAB's `gtcc`), the cepstrum of an
[`ErbSpec`](@ref). Same layout and fields as [`Mfcc`](@ref): `bands` is
`ncoeffs x frames`, `parent` is the `ErbSpec` and `setup` an
[`MfccSetup`](@ref). Build one with [`Gtcc(erb; kwargs...)`](@ref Gtcc(::ErbSpec)).
"""
struct Gtcc{T<:AbstractFloat, S<:AbstractSpectrogram} <: AbstractCepstrum{T}
    bands::Matrix{T}
    parent::S
    setup::MfccSetup{T}
end

"""
    Mfcc(bands::AbstractSpectrogram; kwargs...) -> Mfcc

Cepstral coefficients of a band spectrogram, usually a [`MelSpec`](@ref) or
[`BarkSpec`](@ref) (MATLAB's `mfcc` / `cepstralCoefficients`). Every axis on
which the published MFCC variants differ is a keyword, see the
[MFCC variants](@ref mfcc_variants) page for the recipes.

The bands are floored, rectified, optionally clipped to a dynamic range,
transformed with a DCT matrix, cut to `ncoeffs` coefficients starting at
index `first` and liftered. The energy term is computed separately, see
[`Energy`](@ref).

# Keyword Arguments
- `ncoeffs::Int=nbands ÷ 2`: number of DCT coefficients kept
- `rect=Mlog`: rectification, [`Mlog`](@ref) (log10), [`Nlog`](@ref) (ln),
  [`CubicRoot`](@ref) or [`Db`](@ref) (`10 log10`)
- `dither::Real=0`: only picks the default `floor`: `floatmin(T)` when
  `dither == 0`, `1e-8` otherwise (MATLAB's `dither`)
- `floor::Real`: explicit band floor (overrides `dither`); Kaldi uses `eps(Float32)`
- `dct=OrthoDct`: DCT matrix, [`OrthoDct`](@ref), [`HtkDct`](@ref) or [`PlainDct`](@ref)
- `lifter::Int=0`: cepstral lifter length `lift`; coefficient `i` is scaled by
  `1 + lift/2 sin(π i / lift)` (22 in HTK and Kaldi), `0` disables it
- `lifter_offset::Int=0`: added to `i` before liftering (`1` reproduces librosa)
- `first::Int=0`: index of the first coefficient kept (`1` drops C0, HTK default)
- `top_db::Real=-Inf`: clip the rectified bands to `maximum - top_db` (librosa's
  `power_to_db(top_db=80)`), meant for `rect=Db`; `-Inf` disables it

# Throws
`ArgumentError` if `ncoeffs < 1`, `first < 0`, `lifter < 0` or
`first + ncoeffs` exceeds the number of bands.

# Examples
```julia
mel  = MelSpec(stft; nbands=32)
mfcc = Mfcc(mel; ncoeffs=13, rect=Mlog)                                  # MATLAB, LogEnergy="Ignore"
mfcc = Mfcc(mel; ncoeffs=13, rect=Nlog, lifter=22)                       # Kaldi-like
mfcc = Mfcc(mel; ncoeffs=12, first=1, rect=Nlog, dct=HtkDct, lifter=22)  # HTK-like
energy = Energy(stft)                                                    # energy term
```
"""
function Mfcc(bands::AbstractSpectrogram{T}; kwargs...) where {T<:AbstractFloat}
    coeffs, setup = cepstrum(bands; kwargs...)
    Mfcc{T,typeof(bands)}(coeffs, bands, setup)
end

"""
    Gtcc(erb::ErbSpec; kwargs...) -> Gtcc

Gammatone cepstral coefficients (MATLAB's `gtcc`): the cepstrum of an
[`ErbSpec`](@ref), computed exactly like [`Mfcc`](@ref) and taking the same
keywords.

# Throws
`ArgumentError` if the input is not an `ErbSpec`, or for the same invalid
keywords as [`Mfcc`](@ref).
"""
function Gtcc(erb::ErbSpec{S,B,T}; kwargs...) where {S,B,T<:AbstractFloat}
    coeffs, setup = cepstrum(erb; kwargs...)
    Gtcc{T,typeof(erb)}(coeffs, erb, setup)
end

# any other spectrogram: point the user to `Mfcc` instead of a MethodError
function Gtcc(bands::AbstractSpectrogram; kwargs...)
    throw(ArgumentError(
        "Gtcc requires an ErbSpec (gammatone filterbank) input, got $(typeof(bands)). " *
        "Use Mfcc for MelSpec or BarkSpec inputs."
    ))
end

# ---------------------------------------------------------------------------------------- #
#                                          methods                                         #
# ---------------------------------------------------------------------------------------- #
Base.eltype(::Mfcc{T}) where T = T
Base.eltype(::Gtcc{T}) where T = T

# Internal getters.
# coefficients as `frames x ncoeffs` (MATLAB orientation): a lazy transpose, not a copy
@inline get_data(m::AbstractCepstrum)   = m.bands'

# stored `ncoeffs x frames` matrix, parameters, sample rate and source spectrogram
@inline get_spec(m::AbstractCepstrum) = m.bands
@inline get_setup(m::AbstractCepstrum) = m.setup
@inline get_sr(m::AbstractCepstrum) = get_sr(m.setup)
@inline get_parent(m::AbstractCepstrum) = m.parent

# coefficients per frame
@inline get_ncoeffs(m::AbstractCepstrum) = size(m.bands, 1)

# ---------------------------------------------------------------------------------------- #
#                                         base show                                        #
# ---------------------------------------------------------------------------------------- #
# compact one-line form, used inside containers and by `print`
function Base.show(io::IO, m::Mfcc{T,S}) where {T,S}
    nc, nfeats = size(m.bands)
    print(io, "Mfcc{$(nameof(S)),$T}($nfeats frames x $nc coeffs, rect=$(get_rect(m.setup)))")
end
function Base.show(io::IO, m::Gtcc{T,S}) where {T,S}
    nc, nfeats = size(m.bands)
    print(io, "Gtcc{$(nameof(S)),$T}($nfeats frames x $nc coeffs, rect=$(get_rect(m.setup)))")
end

# multi-line form shown at the REPL; the lifter line appears only when in use
function show_cepstrum(io::IO, name::String, m::AbstractCepstrum)
    nc, nfeats = size(m.bands)
    i = m.setup
    println(io, name)
    println(io, "  Frames:        $nfeats")
    println(io, "  Coefficients:  $nc (from index $(get_first(i)))")
    println(io, "  Sample rate:   $(get_sr(i)) Hz")
    println(io, "  Rectification: $(get_rect(i))")
    println(io, "  DCT:           $(get_dct(i))")
    iszero(get_lifter(i)) ||
        println(io, "  Lifter:        $(get_lifter(i)) (offset $(get_lifter_offset(i)))")
    print(io,   "  Dither:        $(get_dither(i))")
end
Base.show(io::IO, ::MIME"text/plain", m::Mfcc{S,T}) where {S,T} =
    show_cepstrum(io, "Mfcc{$(nameof(S)),$T}", m)
Base.show(io::IO, ::MIME"text/plain", m::Gtcc{S,T}) where {S,T} =
    show_cepstrum(io, "Gtcc{$(nameof(S)),$T}", m)

# ---------------------------------------------------------------------------------------- #
#                                         cepstrum                                         #
# ---------------------------------------------------------------------------------------- #
# Shared core of `Mfcc` and `Gtcc`. Takes a `nbands x frames` band spectrogram and
# returns `(coeffs, setup)`: the coefficient matrix and the `MfccSetup` describing it.
# The keywords are collected into the setup first (it holds every default except
# `ncoeffs`, which depends on the number of bands), then passed to the kernel below.
# Pipeline: floor → rectify → (top_db clip) → DCT → keep rows → lifter.
function cepstrum(
    bands::AbstractSpectrogram{T};
    ncoeffs::Int=size(get_spec(bands), 1) ÷ 2,
    kwargs...
) where {T<:AbstractFloat}
    setup = MfccSetup{T}(get_sr(bands); ncoeffs, kwargs...)
    # function barrier: when the keywords are runtime values (e.g. read from another
    # setup), `setup` is not inferred; dispatching here specializes the kernel on
    # R and D, so the per-element loop has no dynamic dispatch
    return cepstrum(bands, setup)
end

# kernel: compiled once per (T, R, D), reads the type-valued parameters
# straight from the setup's type

function cepstrum(
    bands::AbstractSpectrogram{T},
    setup::MfccSetup{T,R,D}
) where {T<:AbstractFloat,R<:AbstractRectifier,D<:AbstractDct}
    spec = get_spec(bands)
    nbands, nfeats = size(spec)
    check_args(nbands, setup)

    first, ncoeffs = get_first(setup), get_ncoeffs(setup)

    # 1. floor the bands so the rectification never sees 0, then rectify
    # (`rectifier` dispatches on the rectifier type R, see rectifier.jl)
    floor = get_floor(setup)
    rectified = Matrix{T}(undef, nbands, nfeats)
    @inbounds for i in eachindex(spec)
        rectified[i] = rectifier(R, max(spec[i], floor))
    end

    # 2. optional dynamic-range clip: nothing below (global max - top_db) survives
    top_db = get_top_db(setup)
    if isfinite(top_db)
        lo = maximum(rectified) - top_db
        @inbounds for i in eachindex(rectified)
            rectified[i] = max(rectified[i], lo)
        end
    end

    # 3. DCT over the band axis (matrix built by `dct`, dispatched on the DCT type D,
    # see dct.jl), keeping only rows first+1 .. first+ncoeffs
    # (i.e. 0-based coefficients first .. first+ncoeffs-1)
    dct_mat = dct(D, T, nbands)
    coeffs = (@view dct_mat[first+1:first+ncoeffs, :]) * rectified

    # 4. sinusoidal cepstral lifter: coefficient k is scaled by
    # 1 + lift/2 * sin(π (k + lifter_offset) / lift), k being its 0-based index
    lift = get_lifter(setup)
    if lift > 0
        ks = (first:first+ncoeffs-1) .+ get_lifter_offset(setup)
        weights = @. one(T) + lift / 2 * sin(T(π) * ks / lift)
        coeffs .*= weights
    end

    return coeffs, setup
end

# ---------------------------------------------------------------------------------------- #
#                                    cepstrum check_args                                   #
# ---------------------------------------------------------------------------------------- #
# validate the setup against the number of bands `nbands` of the input spectrogram
check_args(nbands::Int, setup::MfccSetup) =
    check_args(nbands, get_ncoeffs(setup), get_first(setup), get_lifter(setup))

function check_args(nbands::Int, ncoeffs::Int, first::Int, lifter::Int)
    ncoeffs ≥ 1 || throw(ArgumentError("ncoeffs must be ≥ 1, got $ncoeffs"))
    first ≥ 0 || throw(ArgumentError("first must be ≥ 0, got $first"))
    first + ncoeffs ≤ nbands || throw(ArgumentError(
        "first + ncoeffs = $(first + ncoeffs) exceeds the number of bands ($nbands)"))
    lifter ≥ 0 || throw(ArgumentError("lifter must be ≥ 0, got $lifter"))
end

