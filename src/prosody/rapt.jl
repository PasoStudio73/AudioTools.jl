# ---------------------------------------------------------------------------------------- #
#                                         setup                                            #
# ---------------------------------------------------------------------------------------- #
struct RaptSetup{T<:AbstractFloat} <: AbstractSetup
    sr::Int
    fmin::Int
    fmax::Int
    winstep::Int
    window::Int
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
        fmin::Int,
        fmax::Int,
        winstep::Int,
        window::Int,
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
        _check_args(sr, fmin, fmax, winstep, window, cand_thresh, n_cands)
        new{T}(
            sr,
            fmin,
            fmax,
            winstep,
            window,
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

struct Rapt <: AbstractPitchAlgo end

# ---------------------------------------------------------------------------------------- #
#                                           show                                           #
# ---------------------------------------------------------------------------------------- #
function Base.show(io::IO, s::RaptSetup{T}) where T
    print(io, "RaptSetup{$T}(sr=$(s.sr) Hz, f0 $(s.fmin)-$(s.fmax) Hz, " *
        "winstep=$(s.winstep), window=$(s.window), n_cands=$(s.n_cands))")
end

function Base.show(io::IO, ::MIME"text/plain", s::RaptSetup{T}) where T
    println(io, "RaptSetup{$T}")
    println(io, "  Analysis:")
    println(io, "    Sample rate:         $(s.sr) Hz")
    println(io, "    f0 range:            $(s.fmin) - $(s.fmax) Hz")
    println(io, "    Hop size:            $(s.winstep) samples")
    println(io, "    Window size:         $(s.window) samples")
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

# Zero-pad `data` by `pad` samples on each side (as T).
function _padded(data::Vector{T}, n::Int, pad::Int) where {T<:AbstractFloat}
    xpad = zeros(T, n + 2pad)
    for i in eachindex(data)
        xpad[pad + i] = data[i]
    end
    return xpad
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

# Windowed, pre-emphasized autocorrelation (lags 0..p) of x[s:s+n-1]; returns
# (r, rms of the windowed segment).
function _win_autocorr(
    x::Vector{T},
    start::Int,
    size::Int,
    win::Vector{T},
    order::Int,
    preemph::T
) where {T<:AbstractFloat}
    seg = Vector{T}(undef, size)
    @inbounds for i in 1:size
        j = start + i - 1
        cur = 1 ≤ j ≤ length(x) ? x[j] : zero(T)
        prv = 1 ≤ j - 1 ≤ length(x) ? x[j - 1] : zero(T)
        seg[i] = win[i] * (cur - preemph * prv)
    end
    r = zeros(T, order + 1)
    @inbounds for k in 0:order
        acc = zero(T)
        for i in 1:(size - k)
            acc += seg[i] * seg[i + k]
        end
        r[k + 1] = acc
    end
    return r, sqrt(r[1] / size)
end

# Levinson-Durbin: autocorrelation r[1..p+1] (lags 0..p) -> predictor lpc_b[1..p+1]
# (lpc_b[1] == 1) and prediction error energy.
function _levinson(r::Vector{T}, order::Int) where {T<:AbstractFloat}
    lpc_b = zeros(T, order + 1)
    lpc_b[1] = 1.0
    err = r[1]
    tmp = similar(lpc_b)
    for i in 1:order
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
    return lpc_b, err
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

* `fmin = 50`, `fmax = 400`: f0 search range in Hz (integers; `fmax < sr / 4`).
* `winstep = round(Int, 0.01 * sr)`: frame hop in samples (10 ms).
* `window = round(Int, 0.0075 * sr)`: NCCF correlation window in samples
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
    n_cands::Int=20
) where {T<:AbstractFloat}
    setup = RaptSetup{T}(
        sr,
        fmin,
        fmax,
        winstep,
        window,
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
    STAT_WINSIZE = 0.030   # stationarity window (start)
    STAT_GAP = 0.020    # distance between the two stationarity windows (start)
    STAT_ORDER = 0.001
    STAT_PREEMPH = 0.4        # pre-emphasis for the stationarity LPC analysis

    n = length(data)
    nframes = n === 0 ? 0 : (n - 1) ÷ winstep + 1
    nframes === 0 && return PitchTrack(T[], T[], T[], setup)

    # analysis geometry
    corrsize = max(4, window) # full-rate window
    kmin = max(2, floor(Int, sr / fmax))
    kmax = ceil(Int, sr / fmin)
    decim = max(1, round(Int, sr / (4 * fmax))) # decimation factor
    fds = round(Int, sr / decim)
    nds = max(4, round(Int, corrsize / decim))
    kmin_ds = max(2, floor(Int, fds / fmax))
    kmax_ds = ceil(Int, fds / fmin)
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

    # candidates per frame
    lags = Vector{Vector{T}}(undef, nframes) # refined lags (samples)
    vals = Vector{Vector{T}}(undef, nframes) # NCCF peak values
    maxval = zeros(T, nframes)
    y = Vector{T}(undef, max(span, span_ds))
    cs = Vector{T}(undef, max(span, span_ds) + 1)
    phi_ds = zeros(T, kmax_ds + 2)

    for f in 1:nframes
        centre = pad + 1 + (f - 1) * winstep # centre in xpad
        start = centre - corrsize ÷ 2                   # reference window start in xpad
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
        coarse = T[]
        if cmax > 0
            for k in kmin_ds:kmax_ds
                if phi_ds[k] > cand_thresh * cmax &&
                    phi_ds[k] > phi_ds[k - 1] &&
                    phi_ds[k] >= phi_ds[k + 1]
                    δ, _ = _parabolic(phi_ds[k - 1], phi_ds[k], phi_ds[k + 1])
                    push!(coarse, (k + δ) * decim)
                end
            end
        end

        # fine pass at the full rate around each coarse candidate
        _load_span!(y, cs, xpad, start, span, corrsize)
        fine_lags = T[]
        fine_peaks = T[]

        for coarse_lag in coarse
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

            i = findfirst(l -> abs(l - lag) < one(T), fine_lags)
            if i === nothing
                push!(fine_lags, lag)
                push!(fine_peaks, min(pv, one(T)))
            elseif pv > fine_peaks[i]
                fine_lags[i] = lag
                fine_peaks[i] = min(pv, one(T))
            end
        end

        maxpeak = isempty(fine_peaks) ? zero(T) : maximum(fine_peaks)
        keep = [i for i in eachindex(fine_peaks) if fine_peaks[i] > cand_thresh * maxpeak]
        # rank by lag-weighted strength and keep at most n_cands - 1
        score = [fine_peaks[i] * (1 - lag_weight * fine_lags[i] / kmax) for i in keep]
        keep = keep[sortperm(score; rev=true)]
        length(keep) > n_cands - 1 && resize!(keep, n_cands - 1)
        lags[f] = fine_lags[keep]
        vals[f] = fine_peaks[keep]
        maxval[f] = maxpeak
    end

    # stationarity and rms ratio for transition costs
    stat = zeros(T, nframes)
    rms_ratio = ones(T, nframes)
    hwin = T.(hanning(statsize))
    signal_rms = sqrt(signal_power)
    eps_rms = T(1e-3) * signal_rms + floatmin(T)

    for f in 1:nframes
        centre = pad + 1 + (f - 1) * winstep
        start_a = centre - statgap ÷ 2 - statsize ÷ 2 # earlier window
        start_b = start_a + statgap              # later window
        ra, rms_a = _win_autocorr(xpad, start_a, statsize, hwin, order, T(STAT_PREEMPH))
        rb, rms_b = _win_autocorr(xpad, start_b, statsize, hwin, order, T(STAT_PREEMPH))
        rms_ratio[f] = (rms_b + eps_rms) / (rms_a + eps_rms)
        floor_r0 = statsize * signal_power * T(1e-8)

        if ra[1] ≤ floor_r0 || rb[1] ≤ floor_r0 || signal_power == zero(T)
            stat[f] = T(0.02)
        else
            ra[1] *= one(T) + T(1e-9)
            rb[1] *= one(T) + T(1e-9)
            _, err_a = _levinson(ra, order)
            lpc_b, _ = _levinson(rb, order)
            itakura = err_a > zero(T) ? _itakura_ratio(lpc_b, ra, err_a) : T(10)
            stat[f] = 0.2 / max(itakura - 0.8, 0.2)
        end
    end

    # dynamic programming
    # state 1 = unvoiced, state j+1 = candidate j
    freq_penalty = setup.freq_weight / (winstep / sr) # Talkin: FREQ_WT / frame interval
    octave = log(2.0)
    path_cost = Vector{Vector{T}}(undef, nframes)
    backptr = Vector{Vector{Int}}(undef, nframes)
    local_cost(f) = vcat(setup.voice_bias + maxval[f],
        [1 - vals[f][j] * (1 - lag_weight * lags[f][j] / kmax) for j in eachindex(vals[f])])
    path_cost[1] = local_cost(1)
    backptr[1] = zeros(Int, length(path_cost[1]))

    for f in 2:nframes
        cur_local = local_cost(f)
        prev_cost = path_cost[f - 1]
        prev_lags = lags[f - 1]
        cur_lags = lags[f]

        # unvoiced -> voiced
        onset_cost = trans_cost + trans_spec * stat[f] + trans_amp / rms_ratio[f]
        # voiced -> unvoiced
        offset_cost = trans_cost + trans_spec * stat[f] + trans_amp * rms_ratio[f]
        cur_cost = similar(cur_local)
        cur_back = zeros(Int, length(cur_local))

        # unvoiced now
        best = prev_cost[1]
        best_prev = 1
        for k in 2:length(prev_cost)
            via = prev_cost[k] + offset_cost
            if via < best
                best = via; best_prev = k
            end
        end
        cur_cost[1] = cur_local[1] + best; cur_back[1] = best_prev

        # voiced now
        for j in eachindex(cur_lags)
            best = prev_cost[1] + onset_cost; best_prev = 1
            for k in eachindex(prev_lags)
                log_jump = log(prev_lags[k] / cur_lags[j]) # log(F_now / F_prev)
                freq_jump = min(
                    abs(log_jump),
                    double_cost + abs(log_jump - octave),
                    double_cost + abs(log_jump + octave)
                )
                via = prev_cost[k + 1] + freq_penalty * freq_jump
                if via < best
                    best = via
                    best_prev = k + 1
                end
            end
            cur_cost[j + 1] = cur_local[j + 1] + best; cur_back[j + 1] = best_prev
        end
        path_cost[f] = cur_cost; backptr[f] = cur_back
    end

    # backtrack
    f0 = zeros(T, nframes)
    voiced = falses(nframes)
    state = argmin(path_cost[nframes])

    for f in nframes:-1:1
        if state > 1
            f0[f] = sr / lags[f][state - 1]
            voiced[f] = true
        end
        state = backptr[f][state]
    end

    return PitchTrack(f0, Vector{Bool}(voiced), maxval, setup)
end

# exact, lazy, no allocation
# times = range(0; step = winstep / sr, length = nframes)

# or store winstep + sr in the track and provide
# get_times(t)   = (0:length(t)-1) .* t.winstep ./ t.sr   # seconds
# get_centres(t) = 1 .+ (0:length(t)-1) .* t.winstep       # samples
