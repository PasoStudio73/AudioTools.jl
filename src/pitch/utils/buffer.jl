# ---------------------------------------------------------------------------------------- #
#                                       pitch buffer                                       #
# ---------------------------------------------------------------------------------------- #
struct PitchBuffer{T<:AbstractFloat,S<:AbstractSetup{T}} <: AbstractBuffer{T}
    sr::Int
    nx::Int
    nsamp_window::Int
    nsamp_period::Int
    framing::T
    brent_ixmax::Int
    global_peak::T
    maximum_lag::Int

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

        # largest deviation from the mean, the reference of the silence decision
        mean_data = sum(data) / length(data)
        global_peak = zero(T)
        @inbounds for d in data
            global_peak = max(global_peak, abs(d - mean_data))
        end
        maximum_lag = min(floor(Int, nsamp_window / periods) + 2, nsamp_window)

        new{T,S}(
            sr,
            n,
            nsamp_window,
            nsamp_period,
            framing_duration(method, pitch_low, dt_window),
            floor(Int, nsamp_window * interpolation_depth(method)),
            global_peak,
            maximum_lag
        )  
    end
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

# short_term_analysis(axis, window_duration, time_step) -> (nframes, t1): Praat's
# `Sampled_shortTermAnalysis`, as many frames as fit, centred in the total duration.
# Callers check beforehand that the window fits in the sound (`check_duration`).
function short_term_analysis(a::PitchBuffer{T,S}, window_duration::Real, time_step::Real) where {T,S}
    duration = a.nx / a.sr
    nframes = floor(Int, (duration - window_duration) / time_step) + 1
    mid = 0.5 * duration
    t1 = mid - 0.5 * (nframes * time_step) + 0.5 * time_step
    return nframes, t1
end

# Frame centre times `t1 + (i - 1) dt` for `i = 1:n`, computed in Float64 and stored in `T`.
@inline frame_times(n::Int, dt::T, t1::T) where {T<:AbstractFloat} =
    [t1 + (i - 1) * dt for i in 1:n]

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
