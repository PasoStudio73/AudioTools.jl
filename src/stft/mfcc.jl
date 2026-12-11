# ---------------------------------------------------------------------------------------- #
#                                        mfcc setup                                        #
# ---------------------------------------------------------------------------------------- #
"""
    MfccSetup{T} <: AbstractSetup

Parameters a cepstrum ([`Mfcc`](@ref) or [`Gtcc`](@ref)) was computed with,
returned by [`get_setup`](@ref). Every field mirrors the keyword of the same
name in [`Mfcc`](@ref Mfcc(::AbstractSpectrogram)).

# Fields
- `sr::Int`: sample rate of the source audio, in Hz
- `ncoeffs::Int`: number of DCT coefficients kept (energy term excluded)
- `rect::Base.Callable`: rectification applied to the bands (`mlog`, `nlog`, ...)
- `dither::T`: dither setting, only used to pick the default `floor`
  (`0`: `floatmin(T)`, otherwise `1e-8`)
- `floor::T`: lower bound applied to the bands before rectification
- `dct::Base.Callable`: DCT matrix builder (`dct_ortho`, `dct_htk`, `dct_plain`)
- `lifter::Int`: cepstral lifter length, `0` for no liftering
- `lifter_offset::Int`: offset added to the coefficient index before liftering
- `first::Int`: 0-based index of the first DCT coefficient kept
- `energy::Type{<:AbstractEnergySource}`: where the energy term comes from
  (`RawEnergy` or `SpecEnergy`)
- `energy_mode::Type{<:AbstractEnergyMethod}`: how the energy term is combined
  with the coefficients (`NoEnergy`, `Replace`, `Append` or `Prepend`)
- `energy_floor::T`: requested floor for the energy before its log
- `top_db::T`: dynamic-range clip of the rectified bands, `-Inf` when disabled

Read the fields with the getters [`get_sr`](@ref), [`get_ncoeffs`](@ref),
`get_rect`, `get_dither`, `get_floor`, `get_dct`, `get_lifter`,
`get_lifter_offset`, `get_first`, `get_energy_source`,
[`get_energy_mode`](@ref), `get_energy_floor` and `get_top_db`.

    MfccSetup{T}(sr; ncoeffs, kwargs...)

Keyword constructor; the keywords and their defaults are those of
[`Mfcc`](@ref Mfcc(::AbstractSpectrogram)), except that `ncoeffs` is required
(its default depends on the number of bands, which the setup does not know).
"""
struct MfccSetup{T<:AbstractFloat} <: AbstractSetup
    sr::Int
    ncoeffs::Int
    rect::Base.Callable
    dither::T
    floor::T
    dct::Base.Callable
    lifter::Int
    lifter_offset::Int
    first::Int
    energy_source::Type{<:AbstractEnergySource}
    energy_mode::Type{<:AbstractEnergyMethod}
    energy_floor::T
    top_db::T

    # keyword constructor, called by `cepstrum` with the user's keywords;
    # every Real is converted to T by `new{T}`
    function MfccSetup{T}(
        sr::Int;
        ncoeffs::Int,
        rect::Base.Callable=mlog,
        dither::Real=zero(T),
        floor::Real=iszero(dither) ? floatmin(T) : T(1e-8),
        dct::Base.Callable=dct_ortho,
        lifter::Int=0,
        lifter_offset::Int=0,
        first::Int=0,
        energy_source::Type{<:AbstractEnergySource}=RawEnergy,
        energy_mode::Type{<:AbstractEnergyMethod}=Append,
        energy_floor::Real=eps(T),
        top_db::Real=(-Inf),
    ) where {T<:AbstractFloat}
    new{T}(
        sr,
        ncoeffs,
        rect,
        dither,
        floor,
        dct,
        lifter,
        lifter_offset,
        first,
        energy_source,
        energy_mode,
        energy_floor,
        top_db
    )
    end
end

# ---------------------------------------------------------------------------------------- #
#                                    mfcc setup getters                                    #
# ---------------------------------------------------------------------------------------- #
# One getter per field of `MfccSetup`; `cepstrum` reads its parameters through these.
# `get_ncoeffs(::MfccSetup)` is the number of DCT coefficients, energy row excluded,
# unlike `get_ncoeffs(::AbstractCepstrum)`, which counts the rows actually stored.
@inline get_sr(s::MfccSetup)            = s.sr
@inline get_ncoeffs(s::MfccSetup)       = s.ncoeffs
@inline get_rect(s::MfccSetup)          = s.rect
@inline get_dither(s::MfccSetup)        = s.dither
@inline get_floor(s::MfccSetup)         = s.floor
@inline get_dct(s::MfccSetup)           = s.dct
@inline get_lifter(s::MfccSetup)        = s.lifter
@inline get_lifter_offset(s::MfccSetup) = s.lifter_offset
@inline get_first(s::MfccSetup)         = s.first
@inline get_energy_source(s::MfccSetup) = s.energy_source
@inline get_energy_mode(s::MfccSetup)   = s.energy_mode
@inline get_energy_floor(s::MfccSetup)  = s.energy_floor
@inline get_top_db(s::MfccSetup)        = s.top_db

# ---------------------------------------------------------------------------------------- #
#                                      mfcc structs                                        #
# ---------------------------------------------------------------------------------------- #
"""
    Mfcc{F,T} <: AbstractCepstrum{T}

Mel-frequency cepstral coefficients (MATLAB's `mfcc` / `cepstralCoefficients`).
`F` is the type of the band spectrogram they were computed from, usually a
[`MelSpec`](@ref) or [`BarkSpec`](@ref).

# Fields
- `bands::Matrix{T}`: the coefficients, stored as `ncoeffs × frames`; with an
  energy mode of `Append` or `Prepend` there is one extra row
- `parent::F`: the band spectrogram they were computed from
- `setup::MfccSetup`: the parameters used, see [`MfccSetup`](@ref)

Use [`get_data`](@ref) for the `frames × ncoeffs` (MATLAB) orientation and
[`get_spec`](@ref) for the stored one. Build one with
[`Mfcc(bands; kwargs...)`](@ref Mfcc(::AbstractSpectrogram)).
"""
struct Mfcc{F,T<:AbstractFloat} <: AbstractCepstrum{T}
    bands::Matrix{T}
    parent::F
    setup::MfccSetup
end

"""
    Gtcc{F,T} <: AbstractCepstrum{T}

Gammatone cepstral coefficients (MATLAB's `gtcc`), the cepstrum of an
[`ErbSpec`](@ref). Same layout and fields as [`Mfcc`](@ref): `bands` is
`ncoeffs × frames`, `parent` is the `ErbSpec` and `setup` an
[`MfccSetup`](@ref). Build one with [`Gtcc(erb; kwargs...)`](@ref Gtcc(::ErbSpec)).
"""
struct Gtcc{F,T<:AbstractFloat} <: AbstractCepstrum{T}
    bands::Matrix{T}
    parent::F
    setup::MfccSetup
end

# ---------------------------------------------------------------------------------------- #
#                                          methods                                         #
# ---------------------------------------------------------------------------------------- #
Base.eltype(::Mfcc{F,T}) where {F,T} = T
Base.eltype(::Gtcc{F,T}) where {F,T} = T

"""
    get_data(m::AbstractCepstrum) -> AbstractMatrix

Coefficients as `frames × ncoeffs` (MATLAB orientation). This is a lazy
transpose of the stored matrix, not a copy.
"""
@inline get_data(m::AbstractCepstrum)   = m.bands'

# stored `ncoeffs × frames` matrix, parameters, sample rate and source spectrogram
@inline get_spec(m::AbstractCepstrum)   = m.bands
@inline get_setup(m::AbstractCepstrum)  = m.setup
@inline get_sr(m::AbstractCepstrum)     = get_sr(m.setup)
@inline get_parent(m::AbstractCepstrum) = m.parent

"""
    get_ncoeffs(m::AbstractCepstrum) -> Int

Number of coefficients per frame, including the energy term when it was
appended or prepended. Use the setup for the DCT coefficients
alone (`get_ncoeffs(get_setup(m))`).
"""
@inline get_ncoeffs(m::AbstractCepstrum) = size(m.bands, 1)

# ---------------------------------------------------------------------------------------- #
#                                         base show                                        #
# ---------------------------------------------------------------------------------------- #
# compact one-line form, used inside containers and by `print`
function Base.show(io::IO, m::Mfcc{F,T}) where {F,T}
    nc, nfeats = size(m.bands)
    print(io, "Mfcc{$(nameof(F)),$T}($nfeats frames x $nc coeffs, rect=$(m.setup.rect))")
end
function Base.show(io::IO, m::Gtcc{F,T}) where {F,T}
    nc, nfeats = size(m.bands)
    print(io, "Gtcc{$(nameof(F)),$T}($nfeats frames x $nc coeffs, rect=$(m.setup.rect))")
end

# multi-line form shown at the REPL; lifter and energy lines appear only when in use
function _show_cepstrum(io::IO, name::String, m::AbstractCepstrum)
    nc, nfeats = size(m.bands)
    i = m.setup
    println(io, name)
    println(io, "  Dimensions:")
    println(io, "    Frames:        $nfeats")
    println(io, "    Coefficients:  $nc (from index $(get_first(i)))")
    println(io, "  Configuration:")
    println(io, "    Sample rate:   $(get_sr(i)) Hz")
    println(io, "    Rectification: $(get_rect(i))")
    println(io, "    DCT:           $(get_dct(i))")
    iszero(get_lifter(i)) ||
        println(io, "    Lifter:        $(get_lifter(i)) (offset $(get_lifter_offset(i)))")
    get_energy_mode(i) == NoEnergy ||
        println(io, "    Energy:        $(get_energy_source(i)) ($(get_energy_mode(i)))")
    print(io,   "    Dither:        $(get_dither(i))")
end
Base.show(io::IO, ::MIME"text/plain", m::Mfcc{F,T}) where {F,T} =
    _show_cepstrum(io, "Mfcc{$(nameof(F)),$T}", m)
Base.show(io::IO, ::MIME"text/plain", m::Gtcc{F,T}) where {F,T} =
    _show_cepstrum(io, "Gtcc{$(nameof(F)),$T}", m)

# ---------------------------------------------------------------------------------------- #
#                                      rectifications                                      #
# ---------------------------------------------------------------------------------------- #
# Each rectification has two methods:
#   rect(x)    scalar form, applied element-wise to the bands by `cepstrum`
#   rect(x, y) scaled, broadcast form `x .* rect.(y)` for an array `y`
"""
    mlog(x)
    mlog(x, y)

Base-10 logarithm rectification, MATLAB's `Rectification="log"`.
The two-argument form returns `x * log10.(y)`.
"""
mlog(x) = log10(x)
mlog(x, y) = x * log10.(y)

"""
    nlog(x)
    nlog(x, y)

Natural logarithm rectification (HTK, Kaldi, ETSI, python_speech_features).
The two-argument form returns `x * log.(y)`.
"""
nlog(x) = log(x)
nlog(x, y) = x * log.(y)

"""
    cubic_root(x)
    cubic_root(x, y)

Cubic-root rectification, MATLAB's `Rectification="cubic-root"`.
The two-argument form returns `x * cbrt.(y)`.
"""
cubic_root(x) = cbrt(x)
cubic_root(x, y) = x * cbrt.(y)

"""
    db(x)
    db(x, y)

Decibel rectification `10 log10(x)` (librosa's `power_to_db`). Combine with
the `top_db` keyword of [`Mfcc`](@ref) to clip the dynamic range like librosa.
The two-argument form returns `x * 10 log10.(y)`.
"""
db(x) = 10 * log10(x)
db(x, y) = x * (10 .* log10.(y))

# ---------------------------------------------------------------------------------------- #
#                                       DCT matrices                                       #
# ---------------------------------------------------------------------------------------- #
# Every builder returns an `N × N` DCT-II matrix `D` (row `k+1` = coefficient `k`,
# column `n+1` = band `n`, both 0-based in the formulas), so that `D * bands`
# transforms each frame (column) of a `nbands × frames` matrix at once.
# The 1-based loop index `n` gives `(n - 0.5) == (n₀ + 0.5)` for the 0-based `n₀`.
"""
    dct_ortho(T, N) -> Matrix{T}

Orthonormal `N × N` DCT-II matrix `D[k, n] = s_k cos(π k (n + 0.5) / N)`, with
`s_0 = sqrt(1/N)` and `s_k = sqrt(2/N)` for `k ≥ 1` (0-based indices). Used by
MATLAB, Kaldi, librosa (`norm="ortho"`) and python_speech_features.
"""
function dct_ortho(::Type{T}, N::Int) where {T<:AbstractFloat}
    dct_mat = Matrix{T}(undef, N, N)
    s0, s1 = sqrt(1 / N), sqrt(2 / N)
    @inbounds for n in 1:N
        # k = 0: cos(0) == 1, so the row is the constant s0
        dct_mat[1, n] = T(s0)
        for k in 2:N
            dct_mat[k, n] = T(s1 * cos(π * (k - 1) * (n - 0.5) / N))
        end
    end
    return dct_mat
end

"""
    dct_htk(T, N) -> Matrix{T}

HTK's `N × N` DCT-II matrix: like [`dct_ortho`](@ref), but every row,
including row 0, is scaled by `sqrt(2/N)`.
"""
function dct_htk(::Type{T}, N::Int) where {T<:AbstractFloat}
    dct_mat = dct_ortho(T, N)
    # only row 0 differs from the orthonormal matrix
    dct_mat[1, :] .= T(sqrt(2 / N))
    return dct_mat
end

"""
    dct_plain(T, N) -> Matrix{T}

Unscaled `N × N` DCT-II matrix `D[k, n] = cos(π k (n + 0.5) / N)` (0-based
indices), as in ETSI ES 201 108.
"""
function dct_plain(::Type{T}, N::Int) where {T<:AbstractFloat}
    dct_mat = Matrix{T}(undef, N, N)
    @inbounds for n in 1:N, k in 1:N
        dct_mat[k, n] = T(cos(π * (k - 1) * (n - 0.5) / N))
    end
    return dct_mat
end

# ---------------------------------------------------------------------------------------- #
#                                         cepstrum                                         #
# ---------------------------------------------------------------------------------------- #
# Shared core of `Mfcc` and `Gtcc`. Takes a `nbands × frames` band spectrogram and
# returns `(coeffs, setup)`: the coefficient matrix and the `MfccSetup` describing it.
# The keywords are collected into the setup first (it holds every default except
# `ncoeffs`, which depends on the number of bands), then read back through its getters.
# Pipeline: floor → rectify → (top_db clip) → DCT → keep rows → lifter → energy.
function cepstrum(
    bands::AbstractSpectrogram{T};
    ncoeffs::Int=size(get_spec(bands), 1) ÷ 2,
    kwargs...
) where {T<:AbstractFloat}
    setup = MfccSetup{T}(get_sr(bands); ncoeffs, kwargs...)

    spec = get_spec(bands)
    nbands, nfeats = size(spec)
    check_args(nbands, setup)

    first, ncoeffs = get_first(setup), get_ncoeffs(setup)

    # 1. floor the bands so the rectification never sees 0, then rectify
    rect, floor = get_rect(setup), get_floor(setup)
    rectified = Matrix{T}(undef, nbands, nfeats)
    @inbounds for i in eachindex(spec)
        rectified[i] = rect(max(spec[i], floor))
    end

    # 2. optional dynamic-range clip: nothing below (global max - top_db) survives
    top_db = get_top_db(setup)
    if isfinite(top_db)
        lo = maximum(rectified) - top_db
        @inbounds for i in eachindex(rectified)
            rectified[i] = max(rectified[i], lo)
        end
    end

    # 3. DCT over the band axis, keeping only rows first+1 .. first+ncoeffs
    # (i.e. 0-based coefficients first .. first+ncoeffs-1)
    dct_mat = get_dct(setup)(T, nbands)
    coeffs = (@view dct_mat[first+1:first+ncoeffs, :]) * rectified

    # 4. sinusoidal cepstral lifter: coefficient k is scaled by
    # 1 + lift/2 * sin(π (k + lifter_offset) / lift), k being its 0-based index
    if get_lifter(setup) > 0
        lift = T(get_lifter(setup))      # in T, so the weights stay in T
        ks = (first:first+ncoeffs-1) .+ get_lifter_offset(setup)
        weights = @. one(T) + lift / 2 * sin(T(π) * ks / lift)
        coeffs .*= weights
    end

    # 5. combine with the natural-log energy term, dispatched on the energy mode
    # (see `place_energy` in energy.jl); Append/Prepend add one row
    coeffs = place_energy(get_energy_mode(setup), get_energy_source(setup), bands, coeffs)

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

"""
    Mfcc(bands::AbstractSpectrogram; kwargs...) -> Mfcc

Cepstral coefficients of a band spectrogram, usually a [`MelSpec`](@ref) or
[`BarkSpec`](@ref) (MATLAB's `mfcc` / `cepstralCoefficients`). Every axis on
which the published MFCC variants differ is a keyword, see the
[MFCC variants](@ref mfcc_variants) page for the recipes.

The bands are floored, rectified, optionally clipped to a dynamic range,
transformed with a DCT matrix, cut to `ncoeffs` coefficients starting at
index `first`, liftered and combined with a natural-log energy term.

# Keyword Arguments
- `ncoeffs::Int=nbands ÷ 2`: number of DCT coefficients kept
- `rect=mlog`: rectification, `mlog` (log10), `nlog` (ln), `cubic_root` or `db`
- `dither::Real=0`: only picks the default `floor`: `floatmin(T)` when
  `dither == 0`, `1e-8` otherwise (MATLAB's `dither`)
- `floor::Real`: explicit band floor (overrides `dither`); Kaldi uses `eps(Float32)`
- `dct=dct_ortho`: DCT matrix, `dct_ortho`, `dct_htk` or `dct_plain`
- `lifter::Int=0`: cepstral lifter length `lift`; coefficient `i` is scaled by
  `1 + lift/2 sin(π i / lift)` (22 in HTK and Kaldi), `0` disables it
- `lifter_offset::Int=0`: added to `i` before liftering (`1` reproduces librosa)
- `first::Int=0`: index of the first coefficient kept (`1` drops C0, HTK default)
- `energy=RawEnergy`: source of the energy term, `RawEnergy` (frame energy of
  the raw signal) or `SpecEnergy` (sum of the front-end spectrum bins)
- `energy_mode=Append`: how the log energy is combined with the coefficients:
  `NoEnergy` adds nothing, `Replace` overwrites the first coefficient (Kaldi,
  python_speech_features), `Append` adds it as a last row (HTK `_E`) and
  `Prepend` as a first row (audioFlux `CepstralEnergyType.APPEND`)
- `energy_floor::Real=eps(T)`: floor for the energy before its log. Stored in
  the setup, but the energy is currently always floored at `eps(T)`
- `top_db::Real=-Inf`: clip the rectified bands to `maximum - top_db` (librosa's
  `power_to_db(top_db=80)`), meant for `rect=db`; `-Inf` disables it

# Throws
`ArgumentError` if `ncoeffs < 1`, `first < 0`, `lifter < 0` or
`first + ncoeffs` exceeds the number of bands.

# Examples
```julia
mel  = MelSpec(stft; nbands=32)
mfcc = Mfcc(mel; ncoeffs=13, rect=mlog, energy_mode=NoEnergy)               # MATLAB
mfcc = Mfcc(mel; ncoeffs=13, rect=nlog, lifter=22, energy_mode=Replace)     # Kaldi-like
mfcc = Mfcc(mel; ncoeffs=12, first=1, rect=nlog, dct=dct_htk, lifter=22)    # HTK-like
```
"""
function Mfcc(bands::AbstractSpectrogram{T}; kwargs...) where {T<:AbstractFloat}
    coeffs, setup = cepstrum(bands; kwargs...)
    Mfcc{typeof(bands),eltype(bands)}(coeffs, bands, setup)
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
function Gtcc(erb::ErbSpec; kwargs...)
    coeffs, setup = cepstrum(erb; kwargs...)
    Gtcc{typeof(erb),eltype(erb)}(coeffs, erb, setup)
end

# any other spectrogram: point the user to `Mfcc` instead of a MethodError
function Gtcc(bands::AbstractSpectrogram; kwargs...)
    throw(ArgumentError(
        "Gtcc requires an ErbSpec (gammatone filterbank) input, got $(typeof(bands)). " *
        "Use Mfcc for MelSpec or BarkSpec inputs."
    ))
end
