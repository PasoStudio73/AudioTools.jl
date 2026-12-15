# ---------------------------------------------------------------------------------------- #
#                                         formants                                         #
# ---------------------------------------------------------------------------------------- #
# Burg linear prediction coefficients [1, a1, ..., a_order] of x (in place on scratch
# f, b); stops early when the residual energy vanishes
function _burg!(a::Vector{T}, ar::Vector{T}, f::Vector{T}, b::Vector{T}, order::Int) where T
    n = length(f)
    fill!(a, zero(T)); a[1] = one(T)
    den = 2 * sum(abs2, f)
    @inbounds for i in 1:order
        num = zero(T)
        for j in i+1:n
            num += f[j] * b[j-1]
        end
        den -= f[i]^2 + b[n]^2
        den > 0 || break
        k = -2num / den
        copyto!(ar, a)
        for j in 1:i
            a[j+1] = ar[j+1] + k * ar[i-j+1]
        end
        for j in n:-1:i+1
            fj = f[j]
            f[j] = fj + k * b[j-1]
            b[j] = b[j-1] + k * fj
        end
        den = (1 - k^2) * den
    end
    return a
end

"""
    formants(data::Vector{T}, p::PitchTrack{T}; nformants=3, window=0.025,
             order=2 + sr ÷ 1000, preemph=50.0, fmin=90.0, max_bw=400.0,
             voiced_only=true) -> Matrix{T}

The first `nformants` formant frequencies in Hz of every frame of `p`, as a
`nformants × nframes` matrix; formants that are not found, and unvoiced frames when
`voiced_only`, are `NaN`.

Each frame (`window` seconds, Hamming-windowed, pre-emphasized from `preemph` Hz
as in Praat) is fitted with a Burg LPC model of order `order`; the roots of the
LPC polynomial with positive frequency between `fmin` and `sr / 2 - 50` Hz and
bandwidth below `max_bw` Hz are the formants, in increasing frequency.

The usual order is about two coefficients per expected formant below `sr / 2`,
plus two: `2 + sr ÷ 1000` (18 at 16 kHz) is the common rule of thumb.
"""
function formants(
    data::Vector{T},
    p::PitchTrack{T};
    nformants::Int=3,
    window::Real=0.025,
    order::Int=2 + p.setup.sr ÷ 1000,
    preemph::Real=50.0,
    fmin::Real=90.0,
    max_bw::Real=400.0,
    voiced_only::Bool=true
) where {T<:AbstractFloat}
    # p.setup is abstractly typed: read the scalars once, with concrete types, so the
    # frame loop below (a separate function) is fully type stable
    setup = p.setup
    sr::Int, step::Int = setup.sr, setup.winstep
    nframes = length(p)
    N = round(Int, window * sr)
    nformants ≥ 1 || throw(ArgumentError("nformants must be ≥ 1, got $nformants"))
    order ≥ 2 || throw(ArgumentError("order must be ≥ 2, got $order"))
    N > order + 1 || throw(ArgumentError("window of $N samples too short for order $order"))

    out = fill(T(NaN), nformants, nframes)
    nframes == 0 && return out

    α = T(exp(-2π * preemph / sr))
    w = T[0.54 - 0.46 * cos(2π * i / (N - 1)) for i in 0:N-1]
    _formants!(out, data, p.voiced, w, α, sr, step, order,
        Float64(fmin), sr / 2 - 50.0, Float64(max_bw), voiced_only)
    return out
end

function _formants!(
    out::Matrix{T},
    data::Vector{T},
    voiced::BitVector,
    w::Vector{T},
    α::T,
    sr::Int,
    step::Int,
    order::Int,
    flo::Float64,
    fhi::Float64,
    max_bw::Float64,
    voiced_only::Bool
) where {T<:AbstractFloat}
    N = length(w)
    half = N ÷ 2
    nformants = size(out, 1)
    f = Vector{T}(undef, N); b = similar(f)
    a = Vector{T}(undef, order + 1); ar = similar(a)
    C = zeros(Float64, order, order)
    Z = Matrix{Float64}(undef, order, order) # unused by hseqr! with compz = 'N'
    freqs = Float64[]

    for k in axes(out, 2)
        (voiced_only && !voiced[k]) && continue
        lo = 1 + (k - 1) * step - half
        @inbounds for i in 0:N-1
            f[i+1] = (_sample(data, lo + i) - α * _sample(data, lo + i - 1)) * w[i+1]
        end
        sum(abs2, f) > floatmin(T) || continue
        copyto!(b, f)
        _burg!(a, ar, f, b, order)

        # companion matrix of z^p + a1 z^(p-1) + … + ap: its eigenvalues are the poles.
        # It is already upper Hessenberg, so LAPACK's Hessenberg QR (hseqr) finds them
        # directly, skipping the reduction a general eigvals! would do first.
        fill!(C, 0.0)
        @inbounds for j in 1:order
            C[1, j] = -a[j+1]
        end
        @inbounds for i in 1:order-1
            C[i+1, i] = 1.0
        end

        empty!(freqs)
        for z in LAPACK.hseqr!('E', 'N', 1, order, C, Z)[3]
            imag(z) > 0 || continue
            fz = angle(z) * sr / 2π
            bw = -log(abs(z)) * sr / π
            flo < fz < fhi && bw < max_bw && push!(freqs, fz)
        end
        sort!(freqs)
        @inbounds for j in 1:min(nformants, length(freqs))
            out[j, k] = T(freqs[j])
        end
    end
    return out
end