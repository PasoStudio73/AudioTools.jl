# ---------------------------------------------------------------------------------------- #
#                                         results                                          #
# ---------------------------------------------------------------------------------------- #
"""
    PitchCandidate{T}(frequency, strength)

One pitch candidate of an analysis frame: `frequency` in Hz (`0` for the unvoiced
candidate) and `strength`, its periodicity (0–1). Read its fields directly.

See also [`Pitch`](@ref), [`get_candidates`](@ref).
"""
struct PitchCandidate{T<:AbstractFloat}
    frequency::T
    strength::T
end

# ---------------------------------------------------------------------------------------- #
#                                       pitch buffer                                       #
# ---------------------------------------------------------------------------------------- #
struct PitchBuffer{
    T<:AbstractFloat,
    M<:AbstractPitchMethod,
    S<:AbstractSetup{T}
} <: AbstractBuffer{T}
    sr::Int
    nx::Int
    nsamp_window::Int
    nsamp_period::Int
    nframes::Int
    framing::T
    dt_window::T
    brent_ixmax::Int
    global_peak::T
    maximum_lag::Int
    frame::Vector{T}
    window::Vector{T}
    window_r::Vector{T}
    spectrum::Vector{Complex{T}}
    ac::Vector{T}
    forward::rFFTWPlan{T}
    backward::rFFTWPlan{Complex{T}}
    y::Vector{T}
    imax::Vector{Int}
    dt::T
    t1::T
    times::Vector{T}
    # candidates of every frame; each frame's candidate list is part of the output
    frequency::Vector{T}
    strength::Vector{T}
    intensity::Vector{T}
    candidates::Vector{Vector{PitchCandidate{T}}}

    function PitchBuffer(
        setup::S,
        data::Vector{T}
    ) where {T<:AbstractFloat,S<:AbstractSetup{T}}
        n, sr = length(data), setup.sr
        method = get_method(setup)
        pitch_low = get_low(setup.pitchrange)
        periods = setup.periods_per_window * window_factor(method)
        dt_window = periods / pitch_low
        nsamp_window = (floor(Int, dt_window * sr) & -2) - 2
        nsamp_period = floor(Int, sr / setup.pitchrange[1])

        # the automatic time step uses the nominal window, before the Gaussian doubling
        time_step = setup.time_step
        dt = time_step > 0 ? time_step : setup.periods_per_window / pitch_low / T(4.0)
        framing = framing_duration(method, pitch_low, dt_window)
        nframes, t1 = short_term_analysis(n, sr, framing, dt)
        times = frame_times(nframes, dt, t1)

        # largest deviation from the mean, the reference of the silence decision
        mean_data = sum(data) / n
        brent_ixmax = floor(Int, nsamp_window * interpolation_depth(method))
        global_peak = maximum(d -> abs(d - mean_data), data)
        maximum_lag = min(floor(Int, nsamp_window / periods) + 2, nsamp_window)

        set = buffer_setup(T, method, nsamp_window)

        new{T,method,S}(
            sr,
            n,
            nsamp_window,
            nsamp_period,
            nframes,
            framing,
            dt_window,
            brent_ixmax,
            global_peak,
            maximum_lag,
            set...,
            zeros(T, 2 * brent_ixmax + 1),
            zeros(Int, setup.max_candidates),
            dt,
            t1,
            times,
            Vector{T}(undef, nframes),
            Vector{T}(undef, nframes),
            Vector{T}(undef, nframes),
            Vector{Vector{PitchCandidate{T}}}(undef, nframes)
        )
    end
end

# ---------------------------------------------------------------------------------------- #
#                                       pitch buffer                                       #
# ---------------------------------------------------------------------------------------- #
function buffer_setup(
    ::Type{T},
    method::Union{Type{AcHanning},Type{AcGaussian}},
    nsamp_window::Int
) where {T<:AbstractFloat}
    # the FFT must hold the window plus the interpolated part of the correlation
    nsamp_fft = nextpow(2, nsamp_window * (1 + interpolation_depth(method)))
    
    frame = zeros(T, nsamp_fft)
    window = analysis_window(T, method, nsamp_window)
    spectrum = zeros(Complex{T}, nsamp_fft ÷ 2 + 1)
    forward = plan_rfft(frame)
    backward = plan_brfft(spectrum, nsamp_fft)

    # normalized autocorrelation of the window, which the frame's is divided by
    frame[1:nsamp_window] .= window
    mul!(spectrum, forward, frame)

    @inbounds for i in eachindex(spectrum)
        spectrum[i] = abs2(spectrum[i])
    end

    window_r = backward * spectrum
    w1 = window_r[1]

    @inbounds for i in 2:nsamp_window
        window_r[i] /= w1
    end

    window_r[1] = one(T)

    return (frame, window, window_r, spectrum, zeros(T, nsamp_fft), forward, backward)
end

# the cross-correlation methods only need the frame: no window, spectrum or FFT plans
function buffer_setup(
    ::Type{T},
    ::Union{Type{CcNormal},Type{CcAccurate}},
    nsamp_window::Int
) where {T<:AbstractFloat}
    return (
        zeros(T, nsamp_window),
        T[],
        T[],
        Complex{T}[],
        T[],
        plan_rfft([zero(T)]),
        plan_brfft([zero(Complex{T})],1)
    )
end

# ---------------------------------------------------------------------------------------- #
#                                          utils                                           #
# ---------------------------------------------------------------------------------------- #
@inline analysis_window(::Type{T}, ::Type{AcHanning}, n::Int) where T =
    make_window(T, Hanning, n, false)
@inline analysis_window(::Type{T}, ::Type{AcGaussian}, n::Int) where T =
    gaussian_window(T, n)

# short_term_analysis(axis, window_duration, time_step) -> (nframes, t1): Praat's
# `Sampled_shortTermAnalysis`, as many frames as fit, centred in the total duration.
# Callers check beforehand that the window fits in the sound (`check_duration`).
function short_term_analysis(
    n::Int,
    sr::Int,
    framing::T,
    time_step::T
) where {T<:AbstractFloat}
    duration = n / sr
    nframes = floor(Int, (duration - framing) / time_step) + 1
    mid = 0.5 * duration
    t1 = mid - 0.5 * (nframes * time_step) + 0.5 * time_step
    return nframes, t1
end

# Frame centre times `t1 + (i - 1) dt` for `i = 1:n`, computed in Float64 and stored in `T`.
@inline frame_times(n::Int, dt::T, t1::T) where {T<:AbstractFloat} =
    [t1 + (i - 1) * dt for i in 1:n]

# ---------------------------------------------------------------------------------------- #
#                                       fill buffer                                        #
# ---------------------------------------------------------------------------------------- #
# Copy the frame centred at `right_sample` into the buffer, minus the local mean; the
# autocorrelation methods also apply the window and zero-pad to the FFT length.
function fill_frame!(
    buffer::PitchBuffer{T,M},
    data::Vector{T},
    start_sample::Int,
    local_mean::T,
    nsamp_window::Int
) where {T<:AbstractFloat,M<:Union{AcHanning,AcGaussian}}
    frame = buffer.frame
    n = length(data)

    @inbounds for j in 1:nsamp_window
        i = start_sample + j - 1
        frame[j] = (1 ≤ i ≤ n ? data[i] - local_mean : zero(T)) * buffer.window[j]
    end
    @inbounds for j in nsamp_window+1:length(frame)
        frame[j] = zero(T)
    end

    return frame
end

function fill_frame!(buffer::PitchBuffer{T,M}, x::Vector{T}, start_sample::Int,
                     local_mean::Float64, nsamp_window::Int) where {T<:AbstractFloat,M<:Union{CcNormal,CcAccurate}}
    frame = buffer.frame
    nx = length(x)
    @inbounds for j in 1:nsamp_window
        i = start_sample + j - 1
        frame[j] = 1 ≤ i ≤ nx ? x[i] - local_mean : 0.0
    end
    return frame
end

#     periods_per_window::Float64
#     dt_window::Float64
#     nsamp_window::Int
#     halfnsamp_window::Int
#     framing::Float64
# end

# function PitchWindow(setup::PitchSetup)
#     method = get_method(setup)
#     pitch_low = get_low(setup.pitchrange)
#     periods = setup.periods_per_window * window_factor(method)
#     dt_window = periods / pitch_low
#     halfnsamp_window = floor(Int, dt_window * setup.sr) ÷ 2 - 1
#     framing = framing_duration(method, pitch_low, dt_window)
#     return PitchWindow(periods, dt_window, 2halfnsamp_window, halfnsamp_window, framing)
# end

# ---------------------------------------------------------------------------------------- #
#                                         methods                                          #
# ---------------------------------------------------------------------------------------- #
@inline index_to_x(a::PitchBuffer{T,S}, i) where {T,S} = (i - 0.5) / a.sr
@inline x_to_index(a::PitchBuffer{T,S}, x) where {T,S} = x * a.sr + 0.5
@inline x_to_low_index(a::PitchBuffer{T,S}, x) where {T,S} = floor(Int, x_to_index(a, x))
@inline x_to_high_index(a::PitchBuffer{T,S}, x) where {T,S} = ceil(Int, x_to_index(a, x))
@inline x_to_nearest_index(a::PitchBuffer{T,S}, x) where {T,S} =
    round_tie_up(x_to_index(a, x))

# Praat's `Melder_iround`: round half up.
@inline round_tie_up(x::Real) = floor(Int, x + 0.5)
# Praat's `Melder_iround_tieDown`: round half down.
@inline round_tie_down(x::Real) = ceil(Int, x - 0.5)

# window_samples(axis, xmin, xmax) -> (imin, imax, n): Praat's `Sampled_getWindowSamples`,
# the indices of the samples whose centres lie in `[xmin, xmax]`, clipped to the axis.
# @inline function window_samples(a::PitchBuffer{T,S}, xmax) where {T,S}
#     imin = max(1, x_to_high_index(a, 0.0))
#     imax = min(a.nx, x_to_low_index(a, xmax))
#     return imin, imax, imax - imin + 1
# end



# ---------------------------------------------------------------------------------------- #
#                                    queries of results                                    #
# ---------------------------------------------------------------------------------------- #

# sampled_value_at(values, axis, x, interpolate) -> T: Praat's `Sampled_getValueAtX`, the
# value at `x` of a sampled function whose undefined samples are NaN, linearly interpolated
# from the nearest sample towards its neighbour (or the nearest sample alone).
# function sampled_value_at(
#     values::AbstractVector{T},
#     a::PitchBuffer{T,S},
#     x::Real,
#     interpolate::Bool
# ) where {T,S}
#     (x < 0 || x > a.xmax) && return T(NaN)
#     n = a.nx
#     if !interpolate
#         i = x_to_nearest_index(a, x)
#         return 1 ≤ i ≤ n ? values[i] : T(NaN)
#     end
#     index_real = x_to_index(a, x)
#     left = floor(Int, index_real)
#     phase = index_real - left
#     if phase < 0.5
#         near, far = left, left + 1
#     else
#         near, far = left + 1, left
#         phase = 1.0 - phase
#     end
#     (near < 1 || near > n) && return T(NaN)
#     near_value = values[near]
#     isnan(near_value) && return T(NaN)
#     (far < 1 || far > n) && return near_value
#     far_value = values[far]
#     isnan(far_value) && return near_value
#     return near_value + T(phase) * (far_value - near_value)
# end

# dx = 1 / sr
# x1 = 0.5 / sr
# xmin = 0
# xmax = length(data) / sr
# sampled_sum(value, T, axis, xmin, xmax) -> (sum, range): Praat's
# `Sampled_getSumAndDefinitionRange` without interpolation. `value(i)` is sample `i`, taken
# as constant over its step; partially covered samples count by the covered fraction.
# `range` is the covered length in samples. NaN samples are skipped; `xmin ≥ xmax` selects
# the whole domain.
# function sampled_sum(value::F, ::Type{T}, a::PitchBuffer{T,S},
#                      xmax::Real) where {T,S,F}
#     if 0 ≥ xmax
#         xmax = a.xmax
#     end
#     xmin = max(xmin, 0)
#     xmax = min(xmax, a.xmax)
#     total = zero(T)
#     range = zero(T)
#     xmax ≤ xmin && return total, range
#     rimin = x_to_index(a, xmin)
#     rimax = x_to_index(a, xmax)
#     (rimax ≥ 0.5 && rimin < a.nx + 0.5) || return total, range
#     imin = rimin < 0.5 ? 0 : round_tie_up(rimin)
#     imax = rimax ≥ a.nx + 0.5 ? a.nx + 1 : round_tie_up(rimax)
#     # samples fully inside the window
#     for i in imin+1:imax-1
#         v = value(i)
#         if !isnan(v)
#             range += one(T)
#             total += v
#         end
#     end
#     # the partially covered samples at both ends
#     if imin == imax
#         v = value(imin)
#         if !isnan(v)
#             phase = T(rimax - rimin)
#             range += phase
#             total += phase * v
#         end
#     else
#         if imin ≥ 1
#             v = value(imin)
#             if !isnan(v)
#                 phase = T(imin - rimin + 0.5)
#                 range += phase
#                 total += phase * v
#             end
#         end
#         if imax ≤ a.nx
#             v = value(imax)
#             if !isnan(v)
#                 phase = T(rimax - imax + 0.5)
#                 range += phase
#                 total += phase * v
#             end
#         end
#     end
#     return total, range
# end

# matrix_value_at(z, x1, dx, y1, dy, x, y) -> T: Praat's `Matrix_getValueAtXY` for a
# matrix stored as `z[row (y), column (x)]`: bilinear interpolation, constant extrapolation
# within half a cell of the edge, NaN beyond.
# function matrix_value_at(z::AbstractMatrix{T}, x1::Real, dx::Real, y1::Real, dy::Real,
#                          x::Real, y::Real) where {T<:AbstractFloat}
#     ny, nx = size(z)
#     row_real = (y - y1) / dy + 1.0
#     col_real = (x - x1) / dx + 1.0
#     (row_real < 0.5 || row_real > ny + 0.5) && return T(NaN)
#     (col_real < 0.5 || col_real > nx + 0.5) && return T(NaN)
#     bottom = floor(Int, row_real)
#     left = floor(Int, col_real)
#     drow = T(row_real - bottom)
#     dcol = T(col_real - left)
#     top = min(bottom + 1, ny)
#     right = min(left + 1, nx)
#     bottom = max(bottom, 1)
#     left = max(left, 1)
#     return (1 - drow) * (1 - dcol) * z[bottom, left] + drow * (1 - dcol) * z[top, left] +
#            (1 - drow) * dcol * z[bottom, right] + drow * dcol * z[top, right]
# end
