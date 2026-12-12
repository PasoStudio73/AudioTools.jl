# ---------------------------------------------------------------------------------------- #
#                                      dct methods                                         #
# ---------------------------------------------------------------------------------------- #
"""
    OrthoDct <: AbstractDct

Orthonormal DCT-II, `D[k, n] = s_k cos(π k (n + 0.5) / nbands)` with
`s_0 = sqrt(1/nbands)` and `s_k = sqrt(2/nbands)` for `k ≥ 1` (0-based indices).
Used by MATLAB, Kaldi, librosa (`norm="ortho"`) and `python_speech_features`.

See also [`HtkDct`](@ref), [`PlainDct`](@ref).
"""
struct OrthoDct <: AbstractDct end

"""
    HtkDct <: AbstractDct

HTK's DCT-II: like [`OrthoDct`](@ref), but every row, including row 0, is scaled by
`sqrt(2/nbands)`.

See also [`OrthoDct`](@ref), [`PlainDct`](@ref).
"""
struct HtkDct <: AbstractDct end

"""
    PlainDct <: AbstractDct

Unscaled DCT-II, `D[k, n] = cos(π k (n + 0.5) / nbands)` (0-based indices), as in
ETSI ES 201 108.

See also [`OrthoDct`](@ref), [`HtkDct`](@ref).
"""
struct PlainDct <: AbstractDct end

@inline dct(::Type{OrthoDct}, type::Type{T}, nbands::Int) where {T<:AbstractFloat} =
    dct_ortho(type, nbands)
@inline dct(::Type{HtkDct}, type::Type{T}, nbands::Int) where {T<:AbstractFloat} =
    dct_htk(type, nbands)
@inline dct(::Type{PlainDct}, type::Type{T}, nbands::Int) where {T<:AbstractFloat} =
    dct_plain(type, nbands)

# ---------------------------------------------------------------------------------------- #
#                                       dct matrices                                       #
# ---------------------------------------------------------------------------------------- #
# Every builder returns an `nbands x nbands` DCT-II matrix `D` (row `k+1` = coefficient `k`,
# column `n+1` = band `n`, both 0-based in the formulas), so that `D * bands`
# transforms each frame (column) of a `nbands x frames` matrix at once.
# The 1-based loop index `n` gives `(n - 0.5) == (n₀ + 0.5)` for the 0-based `n₀`.

# orthonormal DCT-II: D[k, n] = s_k cos(π k (n + 0.5) / nbands),
# s_0 = sqrt(1/nbands), s_k = sqrt(2/nbands) for k ≥ 1 (MATLAB, Kaldi, librosa, psf)
function dct_ortho(::Type{T}, nbands::Int) where {T<:AbstractFloat}
    dct_mat = Matrix{T}(undef, nbands, nbands)
    s0, s1 = sqrt(1 / nbands), sqrt(2 / nbands)
    @inbounds for n in 1:nbands
        # k = 0: cos(0) == 1, so the row is the constant s0
        dct_mat[1, n] = T(s0)
        for k in 2:nbands
            dct_mat[k, n] = T(s1 * cos(π * (k - 1) * (n - 0.5) / nbands))
        end
    end
    return dct_mat
end

# HTK's DCT-II: like `dct_ortho`, but every row, including row 0, scaled by sqrt(2/nbands)
function dct_htk(::Type{T}, nbands::Int) where {T<:AbstractFloat}
    dct_mat = dct_ortho(T, nbands)
    # only row 0 differs from the orthonormal matrix
    dct_mat[1, :] .= T(sqrt(2 / nbands))
    return dct_mat
end

# unscaled DCT-II: D[k, n] = cos(π k (n + 0.5) / nbands), as in ETSI ES 201 108
function dct_plain(::Type{T}, nbands::Int) where {T<:AbstractFloat}
    dct_mat = Matrix{T}(undef, nbands, nbands)
    @inbounds for n in 1:nbands, k in 1:nbands
        dct_mat[k, n] = T(cos(π * (k - 1) * (n - 0.5) / nbands))
    end
    return dct_mat
end
