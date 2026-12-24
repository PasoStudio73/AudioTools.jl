# ---------------------------------------------------------------------------------------- #
#                                       praat ltas                                         #
# ---------------------------------------------------------------------------------------- #
# Praat's long-term average spectrum, `Sound: To Ltas...` (Ltas.cpp, via
# Spectrum_to_Ltas), ported from JuliaPraat (ltas.jl, spectrum.jl, utils/sampled.jl), and
# the Ltas queries `Get mean...`, `Get slope...` and `Get maximum...` (Ltas.cpp,
# Sampled.cpp, Vector.cpp).
#
# Needs the axis helpers of praat_pulses.jl.

# Praat's Sampled_getSum over [xmin, xmax] of the values `value(i)` of axis `a`, the
# partially covered samples at both ends counting proportionally: (total, range), range
# in samples. `xmin ≥ xmax` selects the whole axis; NaN values are skipped.
function _pr_sampled_sum(value::F, a::_PrAxis, xmin::Float64, xmax::Float64) where {F}
    if xmin ≥ xmax
        xmin, xmax = a.xmin, a.xmax
    end
    xmin = max(xmin, a.xmin)
    xmax = min(xmax, a.xmax)
    total = range = 0.0
    xmax ≤ xmin && return total, range
    rimin = _pr_x_to_index(a, xmin)
    rimax = _pr_x_to_index(a, xmax)
    (rimax ≥ 0.5 && rimin < a.nx + 0.5) || return total, range
    imin = rimin < 0.5 ? 0 : floor(Int, rimin + 0.5)
    imax = rimax ≥ a.nx + 0.5 ? a.nx + 1 : floor(Int, rimax + 0.5)
    # samples fully inside the window
    for i in imin+1:imax-1
        v = value(i)
        if !isnan(v)
            range += 1.0
            total += v
        end
    end
    # the partially covered samples at both ends
    if imin == imax
        v = value(imin)
        if !isnan(v)
            phase = rimax - rimin
            range += phase
            total += phase * v
        end
    else
        if imin ≥ 1
            v = value(imin)
            if !isnan(v)
                phase = imin - rimin + 0.5
                range += phase
                total += phase * v
            end
        end
        if imax ≤ a.nx
            v = value(imax)
            if !isnan(v)
                phase = rimax - imax + 0.5
                range += phase
                total += phase * v
            end
        end
    end
    return total, range
end

# Praat's Sound_to_Ltas: (fmax, bandwidth, frequency, ltas) of `x` at `sr` Hz, the band
# values in dB/Hz re 2·10⁻⁵ Pa (about -300 for a silent band).
function _pr_ltas(x::Vector{Float64}, sr::Float64, bandwidth::Float64)
    nx = length(x)
    dx = 1.0 / sr
    # Praat's Sound_to_Spectrum (fast): the DFT of the zero-padded sound times dx
    nfft = nextpow(2, nx)
    data = zeros(nfft)
    copyto!(data, x)
    spectrum = _pr_rfft(data)
    nbins = nfft ÷ 2 + 1
    df = 1.0 / (dx * nfft)
    bandwidth > df || throw(ArgumentError("bandwidth ($bandwidth Hz) must be greater " *
        "than the spectral bin width ($df Hz)"))
    # one-sided energy density 2 (re² + im²) per bin; the imaginary parts of the DC and
    # Nyquist bins are zero
    density = Vector{Float64}(undef, nbins)
    @inbounds for k in 1:nbins
        re = real(spectrum[k]) * dx
        im = (k == 1 || (iseven(nfft) && k == nbins)) ? 0.0 : imag(spectrum[k]) * dx
        density[k] = 2.0 * (re * re + im * im)
    end
    fmax = 0.5 * sr
    axis = _PrAxis(nbins, df, 0.0, 0.0, fmax)
    nbands = ceil(Int, fmax / bandwidth)
    # the spectrum's energy is spread over the zero-padded duration; this undoes that
    correction = -10.0 * log10(df * nx / sr)
    ltas = Vector{Float64}(undef, nbands)
    for iband in 1:nbands
        fmin = (iband - 1) * bandwidth
        total, range = _pr_sampled_sum(i -> density[i], axis, fmin, fmin + bandwidth)
        mean_power_density = (range ≤ 0 ? NaN : total / range) * df
        ltas[iband] = correction + (mean_power_density == 0 ? -300.0 :
                                    10.0 * log10(mean_power_density / 4.0e-10))
    end
    frequency = [(k - 0.5) * bandwidth for k in 1:nbands]
    return fmax, bandwidth, frequency, ltas
end

"""
    ltas_praat(data, sr::Int; bandwidth=100.0) -> (fmax, bandwidth, frequency, ltas)

Praat's long-term average spectrum of `data` (in Pa) at `sr` Hz (`Sound: To Ltas...`):
the spectrum of the whole sound (zero-padded to a power of two) averaged in bands of
`bandwidth` Hz from 0 to the Nyquist frequency `fmax`, as a power spectral density in
dB/Hz re 2·10⁻⁵ Pa that does not depend on the duration of the sound.

Returns a named tuple with `fmax` (Hz), `bandwidth` (Hz), `frequency` (the band
centres, Hz; band `k` spans `[(k - 1) bandwidth, k bandwidth]`) and `ltas` (dB/Hz per
band; a silent band is `-300` plus the duration correction, about `-300`). Throws an
`ArgumentError` when `bandwidth` does not exceed the spectral bin width,
`sr / nextpow(2, length(data))`.

Query it with [`ltas_mean_praat`](@ref), [`ltas_slope_praat`](@ref) and
[`ltas_max_praat`](@ref).

# References
- P. Boersma and D. Weenink, *Praat: doing phonetics by computer*,
  `Sound: To Ltas...`.
"""
function ltas_praat(data::AbstractVector{<:Real}, sr::Int; bandwidth::Real=100.0)
    sr > 0 || throw(ArgumentError("sampling rate sr must be positive, got $sr"))
    isempty(data) && throw(ArgumentError("data must not be empty"))
    bandwidth > 0 || throw(ArgumentError("bandwidth must be positive, got $bandwidth"))
    fmax, bw, frequency, ltas = _pr_ltas(convert(Vector{Float64}, data), Float64(sr),
        Float64(bandwidth))
    return (; fmax, bandwidth=bw, frequency, ltas)
end

ltas_praat(audio::AudioFile; kwargs...) =
    ltas_praat(get_data(audio), get_sr(audio); kwargs...)

# the axis of the bands of an LTAS
_pr_ltas_axis(l) = _PrAxis(length(l.ltas), l.bandwidth, 0.5 * l.bandwidth, 0.0, l.fmax)

_pr_check_averaging(averaging::Symbol) = averaging in (:energy, :sones, :db) ||
    throw(ArgumentError("averaging must be :energy, :sones or :db, got :$averaging"))

# Ltas units: dB -> the averaging unit, and back
@inline _pr_to_unit(d::Float64, averaging::Symbol) =
    averaging === :energy ? 10.0^(0.1 * d) : averaging === :sones ? 2.0^(0.1 * d) : d
@inline _pr_from_unit(v::Float64, averaging::Symbol) =
    averaging === :energy ? 10.0 * log10(v) : averaging === :sones ? 10.0 * log2(v) : v

# Praat's Sampled_getMean of an LTAS in the averaging unit (NaN for an empty range).
function _pr_ltas_mean_unit(l, fmin::Real, fmax::Real, averaging::Symbol)
    v = l.ltas
    total, range = _pr_sampled_sum(i -> _pr_to_unit(Float64(v[i]), averaging),
        _pr_ltas_axis(l), Float64(fmin), Float64(fmax))
    return range ≤ 0 ? NaN : total / range
end

"""
    ltas_mean_praat(l, fmin=0.0, fmax=0.0; averaging=:energy) -> Float64

Mean of the LTAS `l` (from [`ltas_praat`](@ref)) between `fmin` and `fmax` Hz in dB/Hz
(Praat's `Ltas: Get mean...`), bands partially in the range counting proportionally;
`fmin ≥ fmax` selects the whole spectrum. `averaging = :energy` averages `10^(dB/10)`,
`:sones` averages `2^(dB/10)` and `:db` the dB values themselves. `NaN` when the range
holds no band.
"""
function ltas_mean_praat(l, fmin::Real=0.0, fmax::Real=0.0; averaging::Symbol=:energy)
    _pr_check_averaging(averaging)
    m = _pr_ltas_mean_unit(l, fmin, fmax, averaging)
    return isnan(m) ? NaN : _pr_from_unit(m, averaging)
end

"""
    ltas_slope_praat(l, low_fmin=0.0, low_fmax=1000.0, high_fmin=1000.0,
                     high_fmax=4000.0; averaging=:energy) -> Float64

Spectral slope of the LTAS `l` in dB (Praat's `Ltas: Get slope...`): the mean of the high
band `[high_fmin, high_fmax]` minus the mean of the low band `[low_fmin, low_fmax]`, the
means as in [`ltas_mean_praat`](@ref) (with `:energy`, `10 log10(high / low)` of the mean
energies). Negative when the energy falls with frequency, as in most voices. `NaN` when
either band holds no band of `l`.
"""
function ltas_slope_praat(l, low_fmin::Real=0.0, low_fmax::Real=1000.0,
    high_fmin::Real=1000.0, high_fmax::Real=4000.0; averaging::Symbol=:energy)
    _pr_check_averaging(averaging)
    low = _pr_ltas_mean_unit(l, low_fmin, low_fmax, averaging)
    high = _pr_ltas_mean_unit(l, high_fmin, high_fmax, averaging)
    (isnan(low) || isnan(high)) && return NaN
    averaging === :db && return high - low
    return _pr_from_unit(high / low, averaging)
end

"""
    ltas_max_praat(l, fmin=0.0, fmax=0.0) -> Float64

Largest band value of the LTAS `l` in dB/Hz among the bands whose centres lie between
`fmin` and `fmax` Hz (Praat's `Ltas: Get maximum...` without interpolation); `fmin ≥ fmax`
selects the whole spectrum. `NaN` when no band centre lies in the range.
"""
function ltas_max_praat(l, fmin::Real=0.0, fmax::Real=0.0)
    a = _pr_ltas_axis(l)
    if fmin ≥ fmax
        fmin, fmax = a.xmin, a.xmax
    end
    imin, imax, n = _pr_window_samples(a, Float64(fmin), Float64(fmax))
    n < 1 && return NaN
    return Float64(maximum(view(l.ltas, imin:imax)))
end

"""
    ltas_regression_slope_praat(l, fmin, fmax) -> Float64

Least-squares slope, in dB/kHz, of the LTAS `l` (from [`ltas_praat`](@ref)) against
frequency, over the bands whose centres lie between `fmin` and `fmax` Hz. These are the
regression slopes of eGeMAPS (0-500 and 500-1500 Hz), here taken from the band values
in dB. `NaN` when fewer than two band centres lie in the range.
"""
function ltas_regression_slope_praat(l, fmin::Real, fmax::Real)
    a = _pr_ltas_axis(l)
    imin, imax, n = _pr_window_samples(a, Float64(fmin), Float64(fmax))
    n < 2 && return NaN
    f = Float64[l.frequency[i] / 1000 for i in imin:imax]
    y = Float64[l.ltas[i] for i in imin:imax]
    fm, ym = sum(f) / n, sum(y) / n
    return sum((f .- fm) .* (y .- ym)) / sum(abs2, f .- fm)
end
