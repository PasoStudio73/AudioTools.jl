# pYIN: probabilistic YIN with HMM/Viterbi tracking.
#
# Clean-room implementation from the published description in
#   M. Mauch and S. Dixon, "pYIN: A fundamental frequency estimator using
#   probabilistic threshold distributions", Proc. IEEE ICASSP 2014,
#   pp. 659-663,
# building on
#   A. de Cheveigné and H. Kawahara, "YIN, a fundamental frequency estimator
#   for speech and music", J. Acoust. Soc. Am. 111(4), 2002.
#
# Stage 1 (per frame): YIN difference function d(τ) and cumulative mean
# normalized difference d'(τ). Instead of a single threshold, a distribution of
# thresholds s_i (Beta prior) is used; each threshold selects the minimum of
# the first dip of d' below it (or, with a small probability p_a, the global
# minimum if no dip falls below it). Summing the prior over thresholds gives a set of
# pitch candidates with probabilities whose total is the voicing probability.
#
# Stage 2 (across frames): an HMM with one voiced and one unvoiced state per
# pitch bin (log-spaced). Voiced states emit the candidate probabilities,
# unvoiced states share the remaining mass; pitch transitions follow a
# triangular distribution limited to a maximum jump per frame, voicing switches
# with a fixed probability. Viterbi decoding gives the f0 track and voicing.

# Probability mass of a Beta(α, β) prior on each threshold bin
# ((i-1)/nt, i/nt], i = 1..nt; computed by numerical integration so any
# α, β > 0 is supported without special functions.
# ---------------------------------------------------------------------------------------- #
#                                         setup                                            #
# ---------------------------------------------------------------------------------------- #
struct PyinSetup{T<:AbstractFloat} <: AbstractSetup{T}
    sr::Int
    pitchrange::Tuple{Int,Int}
    winstep::Int
    winsize::Int
    n_thresholds::Int
    beta_params::Tuple{T,T}
    abs_min_prob::T
    bins_per_semitone::Int
    max_transition_rate::T
    switch_prob::T
    yin_trust::T

    function PyinSetup{T}(
        sr::Int,
        pitchrange::Tuple{Int,Int},
        winstep::Int,
        winsize::Int,
        n_thresholds::Int,
        beta_params::Tuple{Real,Real},
        abs_min_prob::Real,
        bins_per_semitone::Int,
        max_transition_rate::Real,
        switch_prob::Real,
        yin_trust::Real
    ) where {T<:AbstractFloat}
        _check_args(
            sr,
            pitchrange,
            winstep,
            winsize,
            n_thresholds,
            beta_params,
            bins_per_semitone,
            switch_prob,
            yin_trust
        )
        new{T}(
            sr,
            pitchrange,
            winstep,
            winsize,
            n_thresholds,
            beta_params,
            abs_min_prob,
            bins_per_semitone,
            max_transition_rate,
            switch_prob,
            yin_trust
        )
    end
end

struct Pyin <: AbstractPitchAlgo end

# ---------------------------------------------------------------------------------------- #
#                                         utils                                            #
# ---------------------------------------------------------------------------------------- #
function _check_args(
    sr::Int,
    pitchrange::Tuple{Int,Int},
    winstep::Int,
    winsize::Int,
    n_thresholds::Int,
    beta_params::Tuple{T,T},
    bins_per_semitone::Int,
    switch_prob::T,
    yin_trust::T
) where{T<:AbstractFloat}
    sr > 0 || throw(ArgumentError("sampling rate sr must be positive, got $sr"))
    0 < pitchrange[1] < pitchrange[2] || throw(ArgumentError("need 0 < pitchrange[1] < " *
        "pitchrange[2], got pitchrange=$pitchrange[1], $pitchrange[2]"))
    pitchrange[2] < sr / 4 || throw(ArgumentError("pitchrange[2]=$pitchrange[2] Hz must be below " *
        "sr/4 = $(sr / 4) Hz"))
    winstep > 0 || throw(ArgumentError("winstep must be positive, got $winstep"))
    winsize > 0 || throw(ArgumentError("winsize must be positive, got $winsize"))
    n_thresholds ≥ 1 || throw(ArgumentError("n_thresholds must be positive"))
    all(>(zero(T)), beta_params) || throw(ArgumentError("beta_params must be positive"))
    bins_per_semitone ≥ 1 || throw(ArgumentError("bins_per_semitone must be positive"))
    zero(T) < switch_prob < one(T) || throw(ArgumentError("switch_prob must be in (0, 1)"))
    zero(T) < yin_trust ≤ one(T) || throw(ArgumentError("yin_trust must be in (0, 1]"))
    return nothing
end

function _beta_threshold_prior(nt::Int, α::T, β::T) where {T<:AbstractFloat}
    sub = 64
    pdf(u) = (u ≤ 0 || u ≥ 1) ? zero(T) : exp((α - 1) * log(u) + (β - 1) * log1p(-u))
    w = zeros(T, nt)
    h = one(T) / (nt * sub)
    for i in 1:nt, j in 1:sub
        u = ((i - 1) * sub + j - T(0.5)) * h
        w[i] += pdf(u) * h
    end
    return w ./ sum(w)
end

# Lag of the minimum of the first dip of d' (stored as dn[τ + 1]) below `s`
# within [τmin, τmax]; 0 if d' never drops below `s`.
function _first_dip_min(dn::Vector{T}, τmin::Int, τmax::Int, s::T) where {T<:AbstractFloat}
    τ = τmin
    @inbounds while τ ≤ τmax && dn[τ + 1] ≥ s
        τ += 1
    end
    τ > τmax && return 0
    return _dip_min(dn, τ, τmax, s)
end

# Same as `_first_dip_min`, with `pm[τ + 1]` the running minimum of d' from τmin to τ
# (non-increasing), so the start of the first dip is found by bisection.
function _first_dip_min(
    dn::Vector{T},
    pm::Vector{T},
    τmin::Int,
    τmax::Int,
    s::T
) where {T<:AbstractFloat}
    @inbounds pm[τmax + 1] < s || return 0
    lo, hi = τmin, τmax # first τ with pm[τ + 1] < s lies in [lo, hi]
    @inbounds while lo < hi
        mid = (lo + hi) >>> 1
        pm[mid + 1] < s ? (hi = mid) : (lo = mid + 1)
    end
    return _dip_min(dn, lo, τmax, s)
end

# Lag of the minimum of the dip of d' below `s` starting at τ.
@inline function _dip_min(dn::Vector{T}, τ::Int, τmax::Int, s::T) where {T<:AbstractFloat}
    best = τ
    @inbounds while τ ≤ τmax && dn[τ + 1] < s
        dn[τ + 1] < dn[best + 1] && (best = τ)
        τ += 1
    end
    return best
end

# Frequency for a decoded voiced bin: the most probable candidate in that bin
# (or an adjacent one), else the bin centre. The frame's candidates are
# cand_freqs[idx], cand_probs[idx].
function _pick_freq(
    cand_freqs::Vector{T},
    cand_probs::Vector{T},
    idx::UnitRange{Int},
    bin::Int,
    bin_freq::T,
    freq_to_bin::F
) where {T<:AbstractFloat,F}
    best = zero(T); choice = bin_freq
    for radius in 0:1
        for i in idx
            freq, prob = cand_freqs[i], cand_probs[i]
            if abs(freq_to_bin(freq) - bin) == radius && prob > best
                best = prob; choice = freq
            end
        end
        best > 0 && return choice
    end
    return choice
end

# ---------------------------------------------------------------------------------------- #
#                                         pyin                                             #
# ---------------------------------------------------------------------------------------- #
"""
    pyin(data, sr; pitchrange=(50, 400), hop=0.01, winsize=2/pitchrange[1], kwargs...) -> PitchTrack

Estimate the f0 track of signal `data` sampled at `sr` Hz with pYIN (Mauch &
Dixon 2014): YIN cumulative-mean-normalized difference with a Beta-distributed
threshold prior gives per-frame pitch candidates and probabilities; an HMM with
voiced and unvoiced states per pitch bin is decoded with Viterbi.

Returns an [`PitchTrack`](@ref) with frame times, f0 in Hz (`NaN` when unvoiced),
the voiced flag and the per-frame voicing probability.

# Keyword arguments

* `pitchrange`: f0 search range in Hz (default 50-400).
* `hop`: frame hop in seconds (default 0.01).
* `winsize`: YIN integration window in seconds (default `2/pitchrange[1]`, two periods of
  the lowest f0). Each frame spans `winsize + 1/pitchrange[1]` seconds.
* `n_thresholds = 100`: number of thresholds, evenly spaced in (0, 1].
* `beta_params = (2.0, 18.0)`: Beta prior on the threshold (mean 0.1).
  The paper also uses means 0.15 `(2.0, 11.33)` and 0.2 `(2.0, 8.0)`.
* `abs_min_prob = 0.01`: probability factor given to the global minimum of
  d' for thresholds with no dip below them.
* `bins_per_semitone = 5`: HMM pitch resolution (20 cents).
* `max_transition_rate = 35.92`: largest f0 change in octaves per second
  allowed between consecutive frames.
* `switch_prob = 0.01`: probability of switching between voiced and unvoiced
  from one frame to the next.
* `yin_trust = 0.5`: fraction of the candidate probability mass trusted as
  voiced evidence in the HMM observation model; the rest supports unvoiced.
"""
function _calc_pitch(
    ::Type{Pyin},
    data::Vector{T},
    sr::Int;
    pitchrange::Tuple{Int,Int}=(50,400),
    winstep::Int=round(Int, 0.01 * sr),
    winsize::Int=round(Int, 2 * sr / pitchrange[1]), # two periods of the lowest f0
    n_thresholds::Int=100,
    beta_params::Tuple{Real,Real}=(2.0, 18.0),
    abs_min_prob::Real=0.01,
    bins_per_semitone::Int=5,
    max_transition_rate::Real=35.92,
    switch_prob::Real=0.01,
    yin_trust::Real=0.5
) where {T<:AbstractFloat}
    setup = PyinSetup{T}(
        sr,
        pitchrange,
        winstep,
        winsize,
        n_thresholds,
        beta_params,
        abs_min_prob,
        bins_per_semitone,
        max_transition_rate,
        switch_prob,
        yin_trust
    )
    n_thresholds, beta_params = setup.n_thresholds, setup.beta_params

    n = length(data)
    nframes = n === 0 ? 0 : (n - 1) ÷ winstep + 1
    nframes == 0 && return _pitch_track(T[], falses(0), T[], data, setup)

    diffsize = max(2, winsize) # difference-function window
    kmin = max(2, floor(Int, sr / pitchrange[2]))
    kmax = ceil(Int, sr / pitchrange[1])
    span = diffsize + kmax + 1
    pad = span + 1
    xpad = _padded(data, n, pad)
    signal_power = sum(abs2, xpad) / max(n, 1)
    efloor = max(span * signal_power * T(1e-10), floatmin(T))

    prior = _beta_threshold_prior(Int(n_thresholds), beta_params[1], beta_params[2])
    thr = [T(i / n_thresholds) for i in 1:n_thresholds]

    # stage 1: candidates per frame; frame f has the candidates
    # cand_freq[cand_ptr[f]:(cand_ptr[f + 1] - 1)] with probabilities cand_prob[...]
    cand_freq = T[]
    cand_prob = T[]
    sizehint!(cand_freq, 4nframes); sizehint!(cand_prob, 4nframes)
    cand_ptr = Vector{Int}(undef, nframes + 1)
    vprob = zeros(T, nframes)
    d = zeros(T, kmax + 2)       # d[τ+1] for τ = 0..kmax+1
    dn = zeros(T, kmax + 2)
    pm = zeros(T, kmax + 2)      # running minimum of dn from kmin
    lag_mass = zeros(T, kmax + 1) # probability mass per lag τ (lag_mass[τ])
    lag_seen = fill(false, kmax + 1)
    lag_list = Vector{Int}(undef, n_thresholds) # distinct selected lags, first-seen order

    for f in 1:nframes
        cand_ptr[f] = length(cand_freq) + 1
        centre = pad + 1 + (f - 1) * winstep
        start = centre - span ÷ 2
        e = zero(T)
        @inbounds for i in start:(start + span - 1)
            e += xpad[i]^2
        end
        e ≤ efloor && continue
        # difference function
        @inbounds for τ in 1:(kmax + 1)
            acc = zero(T)
            @simd for j in start:(start + diffsize - 1)
                acc += (xpad[j] - xpad[j + τ])^2
            end
            d[τ + 1] = acc
        end
        # cumulative mean normalized difference
        dn[1] = one(T)
        run = zero(T)
        @inbounds for τ in 1:(kmax + 1)
            run += d[τ + 1]
            dn[τ + 1] = run > 0 ? d[τ + 1] * τ / run : one(T)
        end

        # global minimum of d' within [kmin, kmax] and running minimum
        gmin = kmin
        @inbounds for τ in kmin:kmax
            dn[τ + 1] < dn[gmin + 1] && (gmin = τ)
            pm[τ + 1] = dn[gmin + 1]
        end

        # threshold distribution -> probability per period candidate. For each
        # threshold, the candidate is the minimum of the first dip of d' below
        # it (the first contiguous run of lags with d' < threshold).
        nl = 0
        for i in eachindex(thr)
            τsel = _first_dip_min(dn, pm, kmin, kmax, thr[i])
            mass = τsel > 0 ? prior[i] : abs_min_prob * prior[i]
            τsel > 0 || (τsel = gmin)
            if !lag_seen[τsel]
                lag_seen[τsel] = true
                nl += 1
                lag_list[nl] = τsel
            end
            lag_mass[τsel] += mass
        end
        total = zero(T)
        for l in 1:nl
            τ = lag_list[l]
            p = lag_mass[τ]
            lag_mass[τ] = zero(T); lag_seen[τ] = false
            δ, _ = _parabolic(dn[τ], dn[τ + 1], dn[τ + 2])
            push!(cand_freq, sr / (τ + δ))
            push!(cand_prob, p)
            total += p
        end
        vprob[f] = min(total, one(T))
    end
    cand_ptr[nframes + 1] = length(cand_freq) + 1
    cand_range(f) = cand_ptr[f]:(cand_ptr[f + 1] - 1)

    # stage 2: HMM over pitch bins, each either voiced or unvoiced
    # state b = voiced in bin b, state nbins + b = unvoiced in bin b
    nbins = floor(Int, 12 * bins_per_semitone * log2(pitchrange[2] / pitchrange[1])) + 1
    bin_freqs = [T(pitchrange[1] * 2^((b - 1) / (12 * bins_per_semitone))) for b in 1:nbins]
    freq_to_bin(freq) =
        clamp(round(Int, 12 * bins_per_semitone * log2(freq / pitchrange[1])) + 1, 1, nbins)
    max_jump =
        max(1, round(Int, max_transition_rate * 12 * bins_per_semitone * winstep / sr))

    # triangular transition weights, normalized per source bin
    log_jump_weight = [log(T(max_jump + 1 - abs(jump))) for jump in -max_jump:max_jump]
    log_norm = zeros(T, nbins)

    for b in 1:nbins
        norm = zero(T)
        for jump in -max_jump:max_jump
            1 ≤ b + jump ≤ nbins && (norm += max_jump + 1 - abs(jump))
        end
        log_norm[b] = log(norm)
    end
    log_stay = log(1 - switch_prob)
    log_switch = log(switch_prob)
    # floor applied in the log domain: 1e-300 underflows to 0 in Float32, its log doesn't
    log_floor = T(log(1e-300))
    floored_log(p) = p > 0 ? max(log(p), log_floor) : log_floor

    # observation log-likelihoods for frame f: fills voiced_loglik, returns the unvoiced one
    voiced_loglik = zeros(T, nbins)
    function observe!(f)
        fill!(voiced_loglik, zero(T))
        for i in cand_range(f)
            voiced_loglik[freq_to_bin(cand_freq[i])] += yin_trust * cand_prob[i]
        end
        for b in 1:nbins
            voiced_loglik[b] = floored_log(voiced_loglik[b])
        end
        return floored_log((1 - yin_trust * vprob[f]) / nbins)
    end

    # Viterbi (maximizes log-probability)
    prev_voiced = zeros(T, nbins); prev_unvoiced = zeros(T, nbins)
    cur_voiced = similar(prev_voiced); cur_unvoiced = similar(prev_unvoiced)
    backptr = zeros(Int32, 2nbins, nframes)
    unvoiced_loglik = observe!(1)
    log_init = -log(2nbins)
    for b in 1:nbins
        prev_voiced[b] = log_init + voiced_loglik[b]
        prev_unvoiced[b] = log_init + unvoiced_loglik
    end

    # best way into each state from source bin p, before the pitch transition:
    # to_voiced[p] (from voiced p staying or unvoiced p switching; voiced wins ties)
    # and to_unvoiced[p] (unvoiced wins ties), with the source state in *_src
    to_voiced = zeros(T, nbins); to_unvoiced = zeros(T, nbins)
    to_voiced_src = zeros(Int32, nbins); to_unvoiced_src = zeros(Int32, nbins)

    for f in 2:nframes
        unvoiced_loglik = observe!(f)
        @inbounds for p in 1:nbins
            v = prev_voiced[p] - log_norm[p]
            u = prev_unvoiced[p] - log_norm[p]
            stay, switch = v + log_stay, u + log_switch
            to_voiced[p] = switch > stay ? switch : stay
            to_voiced_src[p] = switch > stay ? nbins + p : p
            stay, switch = u + log_stay, v + log_switch
            to_unvoiced[p] = switch > stay ? switch : stay
            to_unvoiced_src[p] = switch > stay ? p : nbins + p
        end
        @inbounds for cur_bin in 1:nbins
            best_voiced = T(-Inf); best_voiced_prev = 1
            best_unvoiced = T(-Inf); best_unvoiced_prev = 1
            for prev_bin in max(1, cur_bin - max_jump):min(nbins, cur_bin + max_jump)
                w = log_jump_weight[cur_bin - prev_bin + max_jump + 1]
                via = to_voiced[prev_bin] + w
                via > best_voiced && (best_voiced = via; best_voiced_prev = prev_bin)
                via = to_unvoiced[prev_bin] + w
                via > best_unvoiced && (best_unvoiced = via; best_unvoiced_prev = prev_bin)
            end
            cur_voiced[cur_bin] = best_voiced + voiced_loglik[cur_bin]
            cur_unvoiced[cur_bin] = best_unvoiced + unvoiced_loglik
            backptr[cur_bin, f] = to_voiced_src[best_voiced_prev]
            backptr[nbins + cur_bin, f] = to_unvoiced_src[best_unvoiced_prev]
        end
        # renormalize to avoid drift
        peak = max(maximum(cur_voiced), maximum(cur_unvoiced))
        prev_voiced .= cur_voiced .- peak
        prev_unvoiced .= cur_unvoiced .- peak
    end

    # backtrack
    state = 0; best = T(-Inf)
    for b in 1:nbins
        prev_voiced[b] > best && (best = prev_voiced[b]; state = b)
        prev_unvoiced[b] > best && (best = prev_unvoiced[b]; state = nbins + b)
    end
    f0 = zeros(T, nframes)
    voiced = falses(nframes)
    for f in nframes:-1:1
        if state ≤ nbins
            voiced[f] = true
            f0[f] = _pick_freq(
                cand_freq, cand_prob, cand_range(f), state, bin_freqs[state], freq_to_bin)
        end
        f > 1 && (state = Int(backptr[state, f]))
    end

    return _pitch_track(f0, voiced, vprob, data, setup)
end
