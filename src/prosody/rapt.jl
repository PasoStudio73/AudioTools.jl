# ---------------------------------------------------------------------------------------- #
#                                         setup                                            #
# ---------------------------------------------------------------------------------------- #
struct RaptSetup{T<:AbstractFloat} <: AbstractSetup
    sr::Int
    fmin::Int
    fmax::Int
    winstep::Int
    window::T
    cand_thresh::T
    lag_weight::T
    freq_weight::T
    trans_cost::T
    trans_amp::T
    trans_spec::T
    voice_bias::T
    double_cost::T
    n_cands::Int
end

struct Rapt <: AbstractPitchAlgo end

# ---------------------------------------------------------------------------------------- #
#                                         utils                                            #
# ---------------------------------------------------------------------------------------- #
function _check_args(
    sr::Int,
    fmin::Int,
    fmax::Int,
    winstep::Int,
    window::Int,
    cand_thresh::T,
    n_cands::Int
) where{T<:AbstractFloat}
    sr > 0 || throw(ArgumentError("sampling rate sr must be positive, got $sr"))
    0 < fmin < fmax || throw(ArgumentError("need 0 < fmin < fmax, " *
        "got fmin=$fmin, fmax=$fmax"))
    fmax < sr / 4 || throw(ArgumentError("fmax=$fmax Hz must be below sr/4 = $(sr / 4) Hz"))
    winstep > 0 || throw(ArgumentError("winstep must be positive, got $winstep"))
    window > 0 || throw(ArgumentError("window must be positive, got $window"))
    zero(T) ≤ cand_thresh < one(T) || throw(ArgumentError("cand_thresh must be in [0, 1)"))
    n_cands ≥ 2 || throw(ArgumentError("n_cands must be at least 2"))
    return nothing
end

# ---------------------------------------------------------------------------------------- #
#                                         rapt                                             #
# ---------------------------------------------------------------------------------------- #
"""
    rapt(x, sr; fmin=50, fmax=400, winstep=0.01, window=0.0075, kwargs...) -> F0Track

Estimate the f0 track of signal `x` sampled at `sr` Hz with a RAPT-style
tracker (Talkin 1995): normalized cross-correlation (NCCF) candidates found on
a decimated signal and refined at the full rate, followed by
dynamic-programming tracking with voicing-transition and octave-jump costs.

Returns an [`F0Track`](@ref) with frame times, f0 in Hz (`NaN` when unvoiced),
the voiced flag and the NCCF peak strength of each frame.

# Keyword arguments

* `fmin`, `fmax`: f0 search range in Hz (default 50-400).
* `winstep`: frame winstep in seconds (default 0.01).
* `window`: NCCF correlation window in seconds (default 0.0075, Talkin's
  value). Unlike an autocorrelation window it does not need to span a pitch
  period.
* `cand_thresh = 0.3`: keep NCCF peaks above this fraction of the frame's
  maximum.
* `lag_weight = 0.3`: linear penalty on long lags (discourages subharmonics).
* `freq_weight = 0.02`: weight of the log-frequency change between
  consecutive voiced frames; divided by the winstep in seconds, as in Talkin's
  formulation, so that the cost of a given f0 slope does not depend on the winstep.
* `trans_cost = 0.005`, `trans_amp = 0.5`, `trans_spec = 0.5`: fixed,
  rms-ratio and spectral-stationarity terms of the voicing-transition cost.
* `voice_bias = 0.0`: added to the unvoiced cost; positive values favour
  voiced decisions.
* `double_cost = 0.35`: cost of an octave jump between voiced frames.
* `n_cands = 20`: maximum number of hypotheses per frame, including unvoiced.
"""
function _calc_pitch(
    ::Type{Rapt},
    data::Vector{T}, 
    sr::Int;
    fmin::Int=50,
    fmax::Int=400,
    winstep::Int=round(Int, 0.01 * sr),
    window::Int=round(Int, 0.0075 * sr),
    cand_thresh::Real=0.3,
    lag_weight::Real=0.3,
    freq_weight::Real=0.02,
    trans_cost::Real=0.005,
    trans_amp::Real=0.5,
    trans_spec::Real=0.5,
    voice_bias::Real=0.0,
    double_cost::Real=0.35,
    n_cands::Integer=20
) where {T<:AbstractFloat}
    cand_thresh = T(cand_thresh)
    _check_args(sr, fmin, fmax, winstep, window, cand_thresh, n_cands)

    # They're internals in the reference implementation
    STAT_WSIZE = 0.030   # stationarity window (s)
    STAT_AINT = 0.020    # distance between the two stationarity windows (s)
    STAT_ORDER = 0.001
    PREEMPH = 0.4        # pre-emphasis for the stationarity LPC analysis

    n = length(data)
    nframes = n === 0 ? 0 : (n - 1) ÷ winstep + 1
    # nframes === 0 && return PitchTrack(T[], T[], T[])

    # analysis geometry
    corrsize = max(4, window) # full-rate window
    kmin = max(2, floor(Int, sr / fmax))
    kmax = ceil(Int, sr / fmin)
    ds_factor = max(1, round(Int, sr / (4 * fmax))) # decimation factor
    fds = round(Int, sr / ds_factor)
    nds = max(4, window * fds)
    kmin_ds = max(2, floor(Int, fds / fmax))
    kmax_ds = ceil(Int, fds / fmin)
    half_width = ds_factor + 1 # refinement half-width
    nw = round(Int, STAT_WSIZE * sr)
    agap = round(Int, STAT_AINT * sr)
    order = min(40, round(Int, 2 + sr * STAT_ORDER))
end

# exact, lazy, no allocation
# times = range(0; step = winstep / sr, length = nframes)

# or store winstep + sr in the track and provide
# get_times(t)   = (0:length(t)-1) .* t.winstep ./ t.sr   # seconds
# get_centres(t) = 1 .+ (0:length(t)-1) .* t.winstep       # samples
