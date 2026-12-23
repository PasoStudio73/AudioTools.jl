# ---------------------------------------------------------------------------------------- #
#                                  linear prediction (Lpc)                                 #
# ---------------------------------------------------------------------------------------- #
# Linear-prediction coefficients of every frame of a `Frames` (or of the frames of an
# `Stft`), by Praat's frame methods (src/statistics/lpc_praat.jl): the frames, their
# pre-emphasis and window are AudioTools', the per-frame fit is Praat's.

struct LpcSetup{T<:AbstractFloat} <: AbstractSetup{T}
    sr::Int
    order::Int
    method::Symbol
end

"""
    Lpc{T,F} <: AbstractAudioSpectrum

Linear-prediction coefficients of every frame of a front end `F` (`Frames`). Build one
with [`Lpc(frames; kwargs...)`](@ref Lpc(::Frames)).
"""
struct Lpc{T<:AbstractFloat,F} <: AbstractAudioSpectrum{T}
    coeffs::Matrix{T}     # order × frames
    gain::Vector{T}
    parent::F
    setup::LpcSetup{T}
end

Base.eltype(::Lpc{T}) where {T} = T

# coefficients as frames × order (MATLAB orientation, like Mfcc), stored order × frames
@inline get_data(l::Lpc) = l.coeffs'
@inline get_spec(l::Lpc) = l.coeffs
@inline get_gain(l::Lpc) = l.gain
@inline get_setup(l::Lpc) = l.setup
@inline get_sr(l::Lpc) = l.setup.sr
@inline get_parent(l::Lpc) = l.parent
@inline get_nframes(l::Lpc) = size(l.coeffs, 2)

function Base.show(io::IO, l::Lpc{T,F}) where {T,F}
    print(io, "Lpc{$(nameof(F)),$T}($(get_nframes(l)) frames, order $(l.setup.order), " *
        "$(l.setup.method))")
end

"""
    Lpc(frames::Frames; order=12, method=:autocorrelation, tol1=1e-6, tol2=1e-6) -> Lpc
    Lpc(stft::Stft; kwargs...) -> Lpc

Linear-prediction coefficients of every frame: each frame (after the DC removal and
pre-emphasis of `frames`) is multiplied by the analysis window of `frames` and fitted
with an all-pole model of `order` by one of Praat's methods (see [`lpc_praat`](@ref)):
`:autocorrelation` (Levinson-Durbin), `:covariance`, `:burg` or `:marple` (stopped early
by `tol1` and `tol2`). The coefficients `a₁ … a_order` are those of the inverse filter
`A(z) = 1 + Σₖ aₖ z⁻ᵏ`; when the recursion stops early the missing ones are 0, and a
silent frame has all of them 0. [`get_data`](@ref) gives them as `frames × order`.

With an `Stft`, its own frames are used. Praat's `Sound: To LPC` frames the sound
itself (Gaussian window, `2 window_length`), see [`lpc_praat`](@ref).
"""
function Lpc(frames::Frames{T}; order::Int=12, method::Symbol=:autocorrelation,
    tol1::Real=1e-6, tol2::Real=1e-6) where {T<:AbstractFloat}
    _pr_check_lpc_method(method)
    n = get_winsize(frames)
    1 ≤ order < n || throw(ArgumentError("order must be in 1:$(n - 1) for frames of " *
        "$n samples, got $order"))
    isfinite(tol1) && isfinite(tol2) || throw(ArgumentError("tol1 and tol2 must be finite"))
    nframes = get_nframes(frames)
    win = get_window(frames)
    buf = Vector{T}(undef, n)
    x = Vector{Float64}(undef, n)
    out = zeros(order)
    ws = _pr_lpc_workspace(method, n, order)
    coeffs = zeros(T, order, nframes)
    gain = Vector{T}(undef, nframes)
    for i in 1:nframes
        frame!(buf, frames, i)
        @inbounds for j in 1:n
            x[j] = Float64(buf[j] * win[j])
        end
        k, g = _pr_lpc_frame!(out, x, order, ws, Float64(tol1), Float64(tol2))
        @inbounds for j in 1:k
            coeffs[j, i] = out[j]
        end
        gain[i] = g
    end
    return Lpc{T,typeof(frames)}(coeffs, gain, frames, LpcSetup{T}(get_sr(frames), order,
        method))
end

Lpc(s::Stft; kwargs...) = Lpc(get_frames(s); kwargs...)

"""
    lpcc(l::Lpc; ncoeffs=order) -> Matrix

LPC cepstral coefficients of every frame, `frames × ncoeffs`: the cepstrum
`c₁ … c_ncoeffs` of the all-pole model `1 / A(z)`, by the recursion

    cₙ = -aₙ - Σₖ₌₁ⁿ⁻¹ (k / n) cₖ aₙ₋ₖ        (aₙ = 0 for n > order)

(Markel & Gray 1976). `ncoeffs` may exceed the order (1.5 × order is common). `c₀`, the
log gain, is left out: it only follows the frame level. A silent frame gives zeros.
"""
function lpcc(l::Lpc{T}; ncoeffs::Int=l.setup.order) where {T<:AbstractFloat}
    ncoeffs ≥ 1 || throw(ArgumentError("ncoeffs must be at least 1, got $ncoeffs"))
    p, nframes = size(l.coeffs)
    out = Matrix{T}(undef, nframes, ncoeffs)
    a = Vector{Float64}(undef, p)
    c = Vector{Float64}(undef, ncoeffs)
    for t in 1:nframes
        @inbounds for k in 1:p
            a[k] = l.coeffs[k, t]
        end
        @inbounds for n in 1:ncoeffs
            acc = n ≤ p ? -a[n] : 0.0
            for k in max(1, n - p):n-1
                acc -= (k / n) * c[k] * a[n-k]
            end
            c[n] = acc
            out[t, n] = acc
        end
    end
    return out
end
