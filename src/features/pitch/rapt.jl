# ---------------------------------------------------------------------------------------- #
#                                         setup                                            #
# ---------------------------------------------------------------------------------------- #
struct RaptSetup{T<:AbstractFloat} <: AbstractSetup{T}
    sr::Int
    pitchrange::Tuple{Int,Int}
    winsize::Int
    winstep::Int
    cand_thresh::T
    lag_weight::T
    freq_weight::T
    trans_cost::T
    trans_amp::T
    trans_spec::T
    voice_bias::T
    double_cost::T
    n_cands::Int

    function RaptSetup{T}(
        sr::Int,
        pitchrange::Tuple{Int,Int},
        winsize::Int,
        winstep::Int,
        cand_thresh::Real,
        lag_weight::Real,
        freq_weight::Real,
        trans_cost::Real,
        trans_amp::Real,
        trans_spec::Real,
        voice_bias::Real,
        double_cost::Real,
        n_cands::Int
    ) where {T<:AbstractFloat}
        _check_args(sr, pitchrange, winsize, winstep, cand_thresh, n_cands)
        new{T}(
            sr,
            pitchrange,
            winsize,
            winstep,
            cand_thresh,
            lag_weight,
            freq_weight,
            trans_cost,
            trans_amp,
            trans_spec,
            voice_bias,
            double_cost,
            n_cands
        )
    end
end

_fmin(s::RaptSetup) = s.pitchrange[1]

struct Rapt <: AbstractPitchAlgo end

# ---------------------------------------------------------------------------------------- #
#                                           show                                           #
# ---------------------------------------------------------------------------------------- #
function Base.show(io::IO, s::RaptSetup{T}) where T
    print(io, "RaptSetup{$T}(sr=$(s.sr) Hz, f0 $(s.pitchrange[1])-$(s.pitchrange[2]) Hz, " *
        "winstep=$(s.winstep), winsize=$(s.winsize), n_cands=$(s.n_cands))")
end

function Base.show(io::IO, ::MIME"text/plain", s::RaptSetup{T}) where T
    println(io, "RaptSetup{$T}")
    println(io, "  Analysis:")
    println(io, "    Sample rate:         $(s.sr) Hz")
    println(io, "    f0 range:            $(s.pitchrange[1]) - $(s.pitchrange[2]) Hz")
    println(io, "    Window size:         $(s.winsize) samples")
    println(io, "    Window step:         $(s.winstep) samples")
    println(io, "  Candidates:")
    println(io, "    Max per frame:       $(s.n_cands)")
    println(io, "    Threshold:           $(s.cand_thresh)")
    println(io, "  Costs:")
    println(io, "    Lag weight:          $(s.lag_weight)")
    println(io, "    Frequency weight:    $(s.freq_weight)")
    println(io, "    Transition:          $(s.trans_cost)")
    println(io, "    Transition amp:      $(s.trans_amp)")
    println(io, "    Transition spec:     $(s.trans_spec)")
    println(io, "    Voice bias:          $(s.voice_bias)")
    print(io,   "    Octave jump:         $(s.double_cost)")
end

# ---------------------------------------------------------------------------------------- #
#                                         utils                                            #
# ---------------------------------------------------------------------------------------- #
function _check_args(
    sr::Int,
    pitchrange::Tuple{Int,Int},
    winsize::Int,
    winstep::Int,
    cand_thresh::Real,
    n_cands::Int
)
    sr > 0 || throw(ArgumentError("sampling rate sr must be positive, got $sr"))
    0 < pitchrange[1] < pitchrange[2] || throw(ArgumentError("need 0 < pitchrange[1] < " *
        "pitchrange[2], got pitchrange[1]=$pitchrange[1], pitchrange[2]=$pitchrange[2]"))
    pitchrange[2] < sr / 4 || throw(ArgumentError("pitchrange[2]=$pitchrange[2] Hz must be " *
        "below sr/4 = $(sr / 4) Hz"))
    winsize > 0 || throw(ArgumentError("winsize must be positive, got $winsize"))
    winstep > 0 || throw(ArgumentError("winstep must be positive, got $winstep"))
    0 ≤ cand_thresh < 1 || throw(ArgumentError("cand_thresh must be in [0, 1)"))
    n_cands ≥ 2 || throw(ArgumentError("n_cands must be at least 2"))
    return nothing
end

# Low-pass (Hann-windowed sinc, cutoff `0.45/decim` cycles/sample, zero phase)
# and keep every `decim`-th sample, so that `y[q]` ↔ `x[1 + (q-1)*decim]`.
function _digitalfilter(data::Vector{T}, decim::Int) where {T<:AbstractFloat}
    decim === 1 && return data
    half = 8decim
    win = hanning(2half + 3)[2:(end-1)] # Hann without zero ends
    # cutoff relative to Nyquist
    h = T.(DSP.digitalfilter(DSP.Lowpass(0.9 / decim), DSP.FIRWindow(win)))
    # DSP.resample is inferred as AbstractVector: assert the concrete type
    return DSP.resample(data, 1 // decim, h)::Vector{T}
end

# Copy x[start:start+span-1] into y (zero outside the array), subtract the mean of the
# reference window y[1:nds] and fill the cumulative energy cs.
function _load_span!(
    y::Vector{T},
    cs::Vector{T},
    x::Vector{T},
    start::Int,
    span::Int,
    nds::Int
) where {T<:AbstractFloat}
    m = zero(T)
    @inbounds for i in 1:span
        j = start + i - 1
        v = 1 <= j <= length(x) ? x[j] : zero(T)
        y[i] = v
        i <= nds && (m += v)
    end
    m /= nds
    cs[1] = zero(T)
    @inbounds for i in 1:span
        y[i] -= m
        cs[i + 1] = cs[i] + y[i]^2
    end
    return nothing
end

# Coarse/fine NCCF of one frame. `y` holds the frame span with its mean
# removed, `cs` the cumulative sum of `y.^2` (with cs[1] == 0, cs[i+1] == sum
# y[1:i]^2); the reference window is y[1:nds].
@inline function _nccf(
    y::Vector{T},
    cs::Vector{T},
    nds::Int,
    k::Int,
    efloor_ds::T
) where {T<:AbstractFloat}
    e0 = cs[nds + 1]
    ek = cs[nds + k + 1] - cs[k + 1]
    (e0 > efloor_ds && ek > efloor_ds) || return zero(T)

    centre = zero(T)
    @inbounds @simd for j in 1:nds
        centre += y[j] * y[j + k]
    end

    return centre / sqrt(e0 * ek)
end

# Vertex of the parabola through (-1, ym), (0, y0), (1, yp): (offset, value).
@inline function _parabolic(ym::T, y0::T, yp::T) where {T<:AbstractFloat}
    den = ym - 2y0 + yp
    if iszero(den) || !isfinite(den)
        return zero(T), y0
    end
    δ = T(0.5) * (ym - yp) / den
    δ = clamp(δ, T(-0.5), T(0.5))
    return δ, y0 - T(0.25) * (ym - yp) * δ
end

# Windowed, pre-emphasized autocorrelation (lags 0..order) of x[start:start+size-1]
# into `r` (length order + 1), using `seg` (length size) as scratch; returns the rms of
# the windowed segment.
function _win_autocorr!(
    r::Vector{T},
    seg::Vector{T},
    x::Vector{T},
    start::Int,
    size::Int,
    win::Vector{T},
    order::Int,
    preemph::T
) where {T<:AbstractFloat}
    @inbounds for i in 1:size
        j = start + i - 1
        cur = 1 ≤ j ≤ length(x) ? x[j] : zero(T)
        prv = 1 ≤ j - 1 ≤ length(x) ? x[j - 1] : zero(T)
        seg[i] = win[i] * (cur - preemph * prv)
    end
    @inbounds for k in 0:order
        acc = zero(T)
        for i in 1:(size - k)
            acc += seg[i] * seg[i + k]
        end
        r[k + 1] = acc
    end
    return sqrt(r[1] / size)
end

# Allocating variant: returns (r, rms).
function _win_autocorr(
    x::Vector{T},
    start::Int,
    size::Int,
    win::Vector{T},
    order::Int,
    preemph::T
) where {T<:AbstractFloat}
    r = zeros(T, order + 1)
    rms = _win_autocorr!(r, Vector{T}(undef, size), x, start, size, win, order, preemph)
    return r, rms
end

# Levinson-Durbin: autocorrelation r[1..p+1] (lags 0..p) -> predictor lpc_b[1..p+1]
# (lpc_b[1] == 1), written in place (`tmp` is scratch of the same length); returns the
# prediction error energy.
function _levinson!(
    lpc_b::Vector{T},
    tmp::Vector{T},
    r::Vector{T},
    order::Int
) where {T<:AbstractFloat}
    fill!(lpc_b, zero(T))
    lpc_b[1] = one(T)
    err = r[1]
    @inbounds for i in 1:order
        err ≤ 0 && break
        acc = r[i + 1]
        for j in 1:(i - 1)
            acc += lpc_b[j + 1] * r[i - j + 1]
        end
        k = -acc / err
        copyto!(tmp, lpc_b)
        for j in 1:(i - 1)
            lpc_b[j + 1] = tmp[j + 1] + k * tmp[i - j + 1]
        end
        lpc_b[i + 1] = k
        err *= (1 - k^2)
    end
    return err
end

# Allocating variant: returns (lpc_b, err).
function _levinson(r::Vector{T}, order::Int) where {T<:AbstractFloat}
    lpc_b = Vector{T}(undef, order + 1)
    err = _levinson!(lpc_b, similar(lpc_b), r, order)
    return lpc_b, err
end

# DP local cost of state `s` (1 = unvoiced, j + 1 = candidate j) of frame `f`.
@inline function _rapt_local_cost(
    cand_val::Matrix{T},
    cand_lag::Matrix{T},
    maxval::Vector{T},
    voice_bias::T,
    lag_weight::T,
    kmax::Int,
    f::Int,
    s::Int
) where {T<:AbstractFloat}
    s === 1 && return voice_bias + maxval[f]
    return 1 - cand_val[s - 1, f] * (1 - lag_weight * cand_lag[s - 1, f] / kmax)
end

# Itakura ratio of predictor `a` against the autocorrelation `r` of another
# segment whose own optimal prediction error is `err`: a'Ra / err >= 1.
function _itakura_ratio(lpc_b::Vector{T}, r::Vector{T}, err::T) where {T<:AbstractFloat}
    order = length(lpc_b) - 1
    num = zero(T)
    for k in 0:order
        acc = zero(T)
        for i in 1:(order + 1 - k)
            acc += lpc_b[i] * lpc_b[i + k]
        end
        num += (k == 0 ? one(T) : T(2)) * r[k + 1] * acc
    end
    return num / err
end

# ---------------------------------------------------------------------------------------- #
#                                         rapt                                             #
# ---------------------------------------------------------------------------------------- #
"""
    PitchTrack(x::Vector{T}, sr::Int, Rapt; kwargs...) -> PitchTrack{T}

Estimate the f0 track of signal `x` sampled at `sr` Hz with a RAPT-style
tracker (Talkin 1995): normalized cross-correlation (NCCF) candidates found on
a decimated signal and refined at the full rate, followed by
dynamic-programming tracking with voicing-transition and octave-jump costs.

Returns a [`PitchTrack`](@ref) with one entry per frame: f0 in Hz (`0` when
unvoiced), the voiced flag and the NCCF peak strength, plus the
[`RaptSetup`](@ref) used. Frame `k` is centred on sample `1 + (k - 1) * winstep`.

# Keyword arguments

* `pitchrange = (50, 400)`: f0 search range in Hz (integers; `pitchrange[2] < sr / 4`).
* `winstep = round(Int, 0.01 * sr)`: frame hop in samples (10 ms).
* `winsize = round(Int, 0.0075 * sr)`: NCCF correlation window in samples
  (7.5 ms, Talkin's value). Unlike an autocorrelation window it does not need
  to span a pitch period.
* `cand_thresh = 0.3`: keep NCCF peaks above this fraction of the frame's
  maximum.
* `lag_weight = 0.3`: linear penalty on long lags (discourages subharmonics).
* `freq_weight = 0.02`: weight of the log-frequency change between
  consecutive voiced frames; divided by the hop in seconds (`winstep / sr`), as
  in Talkin's formulation, so that the cost of a given f0 slope does not depend
  on the hop.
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
    pitchrange::Tuple{Int,Int}=(50, 400),
    winsize::Int=round(Int, 0.0075 * sr),
    winstep::Int=round(Int, 0.01 * sr),
    cand_thresh::Real=0.3,
    lag_weight::Real=0.3,
    freq_weight::Real=0.02,
    trans_cost::Real=0.005,
    trans_amp::Real=0.5,
    trans_spec::Real=0.5,
    voice_bias::Real=0.0,
    double_cost::Real=0.35,
    n_cands::Int=20
) where {T<:AbstractFloat}
    setup = RaptSetup{T}(
        sr,
        pitchrange,
        winsize,
        winstep,
        cand_thresh,
        lag_weight,
        freq_weight,
        trans_cost,
        trans_amp,
        trans_spec,
        voice_bias,
        double_cost,
        n_cands
    )
    cand_thresh, lag_weight = setup.cand_thresh, setup.lag_weight
    trans_cost, trans_amp, trans_spec = setup.trans_cost, setup.trans_amp, setup.trans_spec
    double_cost = setup.double_cost

    # They're internals in the reference implementation
    STAT_WINSIZE = 0.030 # stationarity window (start)
    STAT_GAP = 0.020     # distance between the two stationarity windows (start)
    STAT_ORDER = 0.001
    STAT_PREEMPH = 0.4   # pre-emphasis for the stationarity LPC analysis

    n = length(data)
    nframes = n === 0 ? 0 : (n - 1) ÷ winstep + 1
    nframes === 0 && return _pitch_track(T[], falses(0), T[], data, setup)

    # analysis geometry
    corrsize = max(4, winsize) # full-rate window
    kmin = max(2, floor(Int, sr / pitchrange[2]))
    kmax = ceil(Int, sr / pitchrange[1])
    decim = max(1, round(Int, sr / (4 * pitchrange[2]))) # decimation factor
    fds = round(Int, sr / decim)
    nds = max(4, round(Int, corrsize / decim))
    kmin_ds = max(2, floor(Int, fds / pitchrange[2]))
    kmax_ds = ceil(Int, fds / pitchrange[1])
    half_width = decim + 1 # refinement half-width
    statsize = round(Int, STAT_WINSIZE * sr)
    statgap = round(Int, STAT_GAP * sr)
    order = min(40, round(Int, 2 + sr * STAT_ORDER))

    span = corrsize + kmax + 2 # full-rate frame span
    span_ds = nds + kmax_ds + 2
    pad = 2 * (span + statsize + statgap) + 20decim
    xpad = _padded(data, n, pad)
    xds = _digitalfilter(xpad, decim)

    signal_power = sum(abs2, xpad) / n
    efloor = max(corrsize * signal_power * T(1e-8), floatmin(T))
    efloor_ds = max(nds * signal_power * T(1e-8), floatmin(T))

    # candidates per frame, stored column-wise: frame f has ncand[f] candidates
    # cand_lag[1:ncand[f], f] (refined lags, samples) and cand_val[1:ncand[f], f]
    # (NCCF peak values), ranked by lag-weighted strength
    maxc = n_cands - 1
    cand_lag = Matrix{T}(undef, maxc, nframes)
    cand_val = Matrix{T}(undef, maxc, nframes)
    ncand = zeros(Int, nframes)
    maxval = zeros(T, nframes)
    y = Vector{T}(undef, max(span, span_ds))
    cs = Vector{T}(undef, max(span, span_ds) + 1)
    phi_ds = zeros(T, kmax_ds + 2)
    # per-frame scratch: at most one coarse peak per lag in kmin_ds:kmax_ds
    npeak_max = kmax_ds - kmin_ds + 1
    coarse = Vector{T}(undef, npeak_max)
    fine_lags = Vector{T}(undef, npeak_max)
    fine_peaks = Vector{T}(undef, npeak_max)
    keep = Vector{Int}(undef, npeak_max)
    score = Vector{T}(undef, npeak_max)

    for f in 1:nframes
        centre = pad + 1 + (f - 1) * winstep # centre in xpad
        start = centre - corrsize ÷ 2        # referencew) # f window start in xpad
        # coarse pass on the decimated signal
        sds = round(Int, (start - 1) / decim) + 1

        _load_span!(y, cs, xds, sds, span_ds, nds)

        cmax = zero(T)
        for k in (kmin_ds - 1):(kmax_ds + 1)
            phi_ds[k] = _nccf(y, cs, nds, k, efloor_ds)
        end
        for k in kmin_ds:kmax_ds
            cmax = max(cmax, phi_ds[k])
        end
        nc = 0
        if cmax > 0
            for k in kmin_ds:kmax_ds
                if phi_ds[k] > cand_thresh * cmax &&
                    phi_ds[k] > phi_ds[k - 1] &&
                    phi_ds[k] >= phi_ds[k + 1]
                    δ, _ = _parabolic(phi_ds[k - 1], phi_ds[k], phi_ds[k + 1])
                    nc += 1
                    coarse[nc] = (k + δ) * decim
                end
            end
        end

        # fine pass at the full rate around each coarse candidate
        _load_span!(y, cs, xpad, start, span, corrsize)
        nf = 0

        for c in 1:nc
            coarse_lag = coarse[c]
            lo = max(kmin, round(Int, coarse_lag) - half_width)
            hi = min(kmax, round(Int, coarse_lag) + half_width)
            lo > hi && continue

            best = T(-Inf)
            for k in lo:hi
                v = _nccf(y, cs, corrsize, k, efloor)
                if v > best
                    best = v
                    lo = k
                end
            end
            best ≤ zero(T) && continue

            left = _nccf(y, cs, corrsize, lo - 1, efloor)
            right = _nccf(y, cs, corrsize, lo + 1, efloor)
            if left <= best && right <= best
                δ, pv = _parabolic(left, best, right)
            else
                δ, pv = zero(T), best
            end
            lag = lo + δ

            # merge with an already found candidate less than one sample away
            i = 0
            for m in 1:nf
                if abs(fine_lags[m] - lag) < one(T)
                    i = m
                    break
                end
            end
            if i === 0
                nf += 1
                fine_lags[nf] = lag
                fine_peaks[nf] = min(pv, one(T))
            elseif pv > fine_peaks[i]
                fine_lags[i] = lag
                fine_peaks[i] = min(pv, one(T))
            end
        end

        maxpeak = zero(T)
        for i in 1:nf
            maxpeak = max(maxpeak, fine_peaks[i])
        end
        # keep peaks above cand_thresh * maxpeak, ranked by lag-weighted strength
        # (stable insertion sort, descending), at most n_cands - 1
        nk = 0
        for i in 1:nf
            fine_peaks[i] > cand_thresh * maxpeak || continue
            sc = fine_peaks[i] * (1 - lag_weight * fine_lags[i] / kmax)
            pos = nk + 1
            while pos > 1 && score[pos - 1] < sc
                keep[pos] = keep[pos - 1]
                score[pos] = score[pos - 1]
                pos -= 1
            end
            keep[pos] = i
            score[pos] = sc
            nk += 1
        end
        nk = min(nk, maxc)
        for j in 1:nk
            cand_lag[j, f] = fine_lags[keep[j]]
            cand_val[j, f] = fine_peaks[keep[j]]
        end
        ncand[f] = nk
        maxval[f] = maxpeak
    end

    # stationarity and rms ratio for transition costs
    stat = zeros(T, nframes)
    rms_ratio = ones(T, nframes)
    hwin = T.(hanning(statsize))
    signal_rms = sqrt(signal_power)
    eps_rms = T(1e-3) * signal_rms + floatmin(T)
    seg = Vector{T}(undef, statsize)
    ra = Vector{T}(undef, order + 1)
    rb = Vector{T}(undef, order + 1)
    lpc_a = Vector{T}(undef, order + 1)
    lpc_b = Vector{T}(undef, order + 1)
    lpc_tmp = Vector{T}(undef, order + 1)

    for f in 1:nframes
        centre = pad + 1 + (f - 1) * winstep
        start_a = centre - statgap ÷ 2 - statsize ÷ 2 # earlier window
        start_b = start_a + statgap                   # later window
        rms_a = _win_autocorr!(
            ra, seg, xpad, start_a, statsize, hwin, order, T(STAT_PREEMPH))
        rms_b = _win_autocorr!(
            rb, seg, xpad, start_b, statsize, hwin, order, T(STAT_PREEMPH))
        rms_ratio[f] = (rms_b + eps_rms) / (rms_a + eps_rms)
        floor_r0 = statsize * signal_power * T(1e-8)

        if ra[1] ≤ floor_r0 || rb[1] ≤ floor_r0 || signal_power == zero(T)
            stat[f] = T(0.02)
        else
            ra[1] *= one(T) + T(1e-9)
            rb[1] *= one(T) + T(1e-9)
            err_a = _levinson!(lpc_a, lpc_tmp, ra, order)
            _levinson!(lpc_b, lpc_tmp, rb, order)
            itakura = err_a > zero(T) ? _itakura_ratio(lpc_b, ra, err_a) : T(10)
            stat[f] = 0.2 / max(itakura - 0.8, 0.2)
        end
    end

    # dynamic programming
    # state 1 = unvoiced, state j+1 = candidate j; column f holds frame f
    freq_penalty = setup.freq_weight / (winstep / sr) # Talkin: FREQ_WT / frame interval
    octave = log(2.0)
    F = typeof(freq_penalty * octave) # precision of the transition costs
    path_cost = Matrix{T}(undef, n_cands, nframes)
    backptr = zeros(Int32, n_cands, nframes)
    vbias = setup.voice_bias
    for s in 1:(ncand[1] + 1)
        path_cost[s, 1] = _rapt_local_cost(
            cand_val, cand_lag, maxval, vbias, lag_weight, kmax, 1, s)
    end

    for f in 2:nframes
        nprev = ncand[f - 1]
        # unvoiced -> voiced
        onset_cost = trans_cost + trans_spec * stat[f] + trans_amp / rms_ratio[f]
        # voiced -> unvoiced
        offset_cost = trans_cost + trans_spec * stat[f] + trans_amp * rms_ratio[f]

        # unvoiced now
        best = path_cost[1, f - 1]
        best_prev = 1
        for k in 2:(nprev + 1)
            via = path_cost[k, f - 1] + offset_cost
            if via < best
                best = via; best_prev = k
            end
        end
        path_cost[1, f] = _rapt_local_cost(
            cand_val, cand_lag, maxval, vbias,
            lag_weight, kmax, f, 1) + best; backptr[1, f] = best_prev

        # voiced now
        for j in 1:ncand[f]
            cur_lag = cand_lag[j, f]
            vbest = F(path_cost[1, f - 1] + onset_cost); best_prev = 1
            for k in 1:nprev
                log_jump = log(cand_lag[k, f - 1] / cur_lag) # log(F_now / F_prev)
                freq_jump = min(
                    abs(log_jump),
                    double_cost + abs(log_jump - octave),
                    double_cost + abs(log_jump + octave)
                )
                via = path_cost[k + 1, f - 1] + freq_penalty * freq_jump
                if via < vbest
                    vbest = via
                    best_prev = k + 1
                end
            end
            path_cost[j + 1, f] = _rapt_local_cost(
                cand_val, cand_lag, maxval, vbias,
                lag_weight, kmax, f, j + 1) + vbest; backptr[j + 1, f] = best_prev
        end
    end

    # backtrack
    f0 = zeros(T, nframes)
    voiced = falses(nframes)
    state = 1
    for s in 2:(ncand[nframes] + 1)
        path_cost[s, nframes] < path_cost[state, nframes] && (state = s)
    end

    for f in nframes:-1:1
        if state > 1
            f0[f] = sr / cand_lag[state - 1, f]
            voiced[f] = true
        end
        state = Int(backptr[state, f])
    end

    return _pitch_track(f0, voiced, maxval, data, setup)
end
