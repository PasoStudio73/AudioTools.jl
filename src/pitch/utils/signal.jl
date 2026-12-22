# ---------------------------------------------------------------------------------------- #
#                                         windows                                          #
# ---------------------------------------------------------------------------------------- #

# Praat's Gaussian analysis window of `n` samples, `(exp(-48 (i - imid)² / (n + 1)²) - e⁻¹²)
# / (1 - e⁻¹²)`: the edge value is subtracted and the peak is 1.
function gaussian_window(::Type{T}, n::Int) where {T<:AbstractFloat}
    window = Vector{T}(undef, n)
    imid = 0.5 * (n + 1)
    edge = exp(-12.0)
    @inbounds for i in 1:n
        window[i] = T((exp(-48.0 * (i - imid)^2 / (n + 1)^2) - edge) / (1.0 - edge))
    end
    return window
end

# Praat's Hanning window `0.5 - 0.5 cos(2π i / (n + 1))`, `i = 1:n`.
function hanning_window(::Type{T}, n::Int) where {T<:AbstractFloat}
    window = Vector{T}(undef, n)
    @inbounds for i in 1:n
        window[i] = T(0.5 - 0.5 * cos(2π * i / (n + 1)))
    end
    return window
end

# ---------------------------------------------------------------------------------------- #
#                                   spectrum of a sound                                    #
# ---------------------------------------------------------------------------------------- #

# sound_to_spectrum(x, dx, fast) -> (re, im, df): Praat's `Sound_to_Spectrum`, the complex
# spectrum in Pa/Hz (the DFT times the sampling period `dx`) of the samples `x`,
# zero-padded to a power of two when `fast`. `re` and `im` have `nfft ÷ 2 + 1` bins (bin 1
# is 0 Hz); the imaginary parts of the DC and Nyquist bins are zero. `df` is the bin width.
function sound_to_spectrum(x::AbstractVector{T}, dx::Float64,
                           fast::Bool) where {T<:AbstractFloat}
    nx = length(x)
    nfft = fast ? nextpow2(nx) : nx
    data = zeros(T, nfft)
    copyto!(data, 1, x, firstindex(x), nx)
    spectrum = rfft(data)
    nbins = nfft ÷ 2 + 1
    re = Vector{T}(undef, nbins)
    im = Vector{T}(undef, nbins)
    scale = T(dx)
    @inbounds for k in 1:nbins
        re[k] = real(spectrum[k]) * scale
        im[k] = imag(spectrum[k]) * scale
    end
    iseven(nfft) && (im[nbins] = zero(T))
    im[1] = zero(T)
    return re, im, 1.0 / (dx * nfft)
end

# ---------------------------------------------------------------------------------------- #
#                                        resampling                                        #
# ---------------------------------------------------------------------------------------- #
# Translations of Praat's `Sound_upsample` and `Sound_resample` (fon/Sound.cpp), for the
# analyses that compute in Float64. Praat's real FFT packs the spectrum as
# `[Re₀, Re₁, Im₁, Re₂, Im₂, …, Re_{N/2}]`: packed index `2b + 1` holds the real part of bin
# `b` and `2b + 2` its imaginary part. The tapers below are defined on those packed
# indices, so the real and imaginary parts of one bin can get different factors.

# Number of zero samples Praat pads on both sides before filtering in the frequency domain.
const RESAMPLE_ANTI_TURN_AROUND = 1000

# sound_upsample(x, axis) -> (y, new_axis): upsample by two with an FFT low-pass taper
# over the top 5 % of the packed spectrum.
# function sound_upsample(x::AbstractVector{Float64}, a::BufferAxis)
#     anti = RESAMPLE_ANTI_TURN_AROUND
#     nfft = nextpow2(a.nx + 2anti)
#     new_dx = a.dx / 2
#     new_axis = BufferAxis(2a.nx, new_dx, a.x1 - 0.5 * (a.dx - new_dx), a.xmin, a.xmax)
#     data = zeros(nfft)
#     data[anti+1:anti+a.nx] .= x
#     spectrum = rfft(data)
#     # linear taper of the packed indices above 95 % of nfft
#     imin = floor(Int, nfft * 0.95)
#     for b in 1:(nfft ÷ 2 - 1)
#         ire = 2b + 1
#         iim = 2b + 2
#         fre = ire > imin ? (nfft - ire) / (nfft - imin) : 1.0
#         fim = iim > imin ? (nfft - iim) / (nfft - imin) : 1.0
#         spectrum[b+1] = complex(real(spectrum[b+1]) * fre, imag(spectrum[b+1]) * fim)
#     end
#     # spectrum of a 2nfft-point signal; the Nyquist bin of the short transform is dropped
#     long_spectrum = zeros(ComplexF64, nfft + 1)
#     long_spectrum[1:nfft÷2] .= @view spectrum[1:nfft÷2]
#     long_signal = irfft(long_spectrum, 2nfft)
#     long_signal .*= 2nfft / nfft
#     return long_signal[2anti+1:2anti+new_axis.nx], new_axis
# end

# # sound_resample(x, axis, fs_new, precision) -> (y, new_axis): anti-alias filtering in the
# # frequency domain (when downsampling), then windowed-sinc interpolation of depth
# # `precision` (linear interpolation when `precision ≤ 1`).
# function sound_resample(x::AbstractVector{Float64}, a::BufferAxis, fs_new::Float64,
#                         precision::Int)
#     upfactor = fs_new * a.dx
#     abs(upfactor - 2.0) < 1e-6 && return sound_upsample(x, a)
#     abs(upfactor - 1.0) < 1e-6 && return copy(x), a
#     n_new = round_tie_up((a.xmax - a.xmin) * fs_new)
#     n_new < 1 && throw(ArgumentError("the resampled sound would have no samples"))
#     source = upfactor < 1.0 ? _antialias(x, a, upfactor) : x
#     new_dx = 1 / fs_new
#     new_axis = BufferAxis(n_new, new_dx, 0.5 * (a.xmin + a.xmax - (n_new - 1) * new_dx),
#                            a.xmin, a.xmax)
#     y = Vector{Float64}(undef, n_new)
#     if precision ≤ 1
#         @inbounds for i in 1:n_new
#             index = x_to_index(a, index_to_x(new_axis, i))
#             left = floor(Int, index)
#             frac = index - left
#             y[i] = (left < 1 || left ≥ a.nx) ? 0.0 :
#                    (1 - frac) * source[left] + frac * source[left+1]
#         end
#     else
#         @inbounds for i in 1:n_new
#             y[i] = interpolate_sinc(source, x_to_index(a, index_to_x(new_axis, i)),
#                                     precision)
#         end
#     end
#     return y, new_axis
# end

# Low-pass filter for downsampling by `upfactor < 1`: zero the packed spectrum from index
# `floor(upfactor nfft)` up, and the Nyquist bin.
# function _antialias(x::AbstractVector{Float64}, a::BufferAxis, upfactor::Float64)
#     anti = RESAMPLE_ANTI_TURN_AROUND
#     nfft = nextpow2(a.nx + 2anti)
#     data = zeros(nfft)
#     data[anti+1:anti+a.nx] .= x
#     spectrum = rfft(data)
#     k0 = floor(Int, upfactor * nfft)
#     for b in 1:(nfft ÷ 2 - 1)
#         re = 2b + 1 ≥ k0 ? 0.0 : real(spectrum[b+1])
#         im = 2b + 2 ≥ k0 ? 0.0 : imag(spectrum[b+1])
#         spectrum[b+1] = complex(re, im)
#     end
#     spectrum[nfft÷2+1] = 0.0
#     filtered = irfft(spectrum, nfft)
#     return filtered[anti+1:anti+a.nx]
# end

# pre_emphasize!(x, dx, frequency): Praat's `Sound_preEmphasize_inplace`, first-order
# pre-emphasis `x[i] -= exp(-2π frequency dx) x[i-1]`, run backwards so that every step
# reads an unmodified sample.
function pre_emphasize!(x::AbstractVector{Float64}, dx::Float64, frequency::Float64)
    a = exp(-2π * frequency * dx)
    a == 0 && return x
    @inbounds for i in length(x):-1:2
        x[i] -= a * x[i-1]
    end
    return x
end
