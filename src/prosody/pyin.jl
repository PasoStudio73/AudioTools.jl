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
function _beta_threshold_prior(nt::Int, α::Float64, β::Float64)
    sub = 64
    pdf(u) = (u <= 0 || u >= 1) ? 0.0 : exp((α - 1) * log(u) + (β - 1) * log1p(-u))
    w = zeros(Float64, nt)
    h = 1.0 / (nt * sub)
    for i in 1:nt, j in 1:sub
        u = ((i - 1) * sub + j - 0.5) * h
        w[i] += pdf(u) * h
    end
    return w ./ sum(w)
end

"""
    pyin(x, fs; fmin=50, fmax=400, hop=0.01, window=2/fmin, kwargs...) -> F0Track

Estimate the f0 track of signal `x` sampled at `fs` Hz with pYIN (Mauch &
Dixon 2014): YIN cumulative-mean-normalized difference with a Beta-distributed
threshold prior gives per-frame pitch candidates and probabilities; an HMM with
voiced and unvoiced states per pitch bin is decoded with Viterbi.

Returns an [`F0Track`](@ref) with frame times, f0 in Hz (`NaN` when unvoiced),
the voiced flag and the per-frame voicing probability.

# Keyword arguments

* `fmin`, `fmax`: f0 search range in Hz (default 50-400).
* `hop`: frame hop in seconds (default 0.01).
* `window`: YIN integration window in seconds (default `2/fmin`, two periods of
  the lowest f0). Each frame spans `window + 1/fmin` seconds.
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
function pyin(x::AbstractVector{<:Real}, fs::Real;
              fmin::Real=50.0, fmax::Real=400.0, hop::Real=0.01, window::Real=2 / fmin,
              n_thresholds::Integer=100, beta_params::Tuple{Real,Real}=(2.0, 18.0),
              abs_min_prob::Real=0.01, bins_per_semitone::Integer=5,
              max_transition_rate::Real=35.92, switch_prob::Real=0.01,
              yin_trust::Real=0.5)
    fs = Float64(fs); fmin = Float64(fmin); fmax = Float64(fmax)
    hop = Float64(hop); window = Float64(window)
    _check_common(fs, fmin, fmax, hop, window)
    n_thresholds >= 1 || throw(ArgumentError("n_thresholds must be positive"))
    all(>(0), beta_params) || throw(ArgumentError("beta_params must be positive"))
    0 < switch_prob < 1 || throw(ArgumentError("switch_prob must be in (0, 1)"))
    0 < yin_trust <= 1 || throw(ArgumentError("yin_trust must be in (0, 1]"))
    bins_per_semitone >= 1 || throw(ArgumentError("bins_per_semitone must be positive"))

    N = length(x)
    hs, nf, times = _frames(N, fs, hop)
    nf == 0 && return F0Track(Float64[], Float64[], Bool[], Float64[])

    W = max(2, round(Int, window * fs))
    τmin = max(2, floor(Int, fs / fmax))
    τmax = ceil(Int, fs / fmin)
    span = W + τmax + 1
    P = span + 1
    xp = _padded(x, P)
    gpow = sum(abs2, xp) / max(N, 1)
    efloor = max(span * gpow * 1e-10, floatmin(Float64))

    prior = _beta_threshold_prior(Int(n_thresholds), Float64(beta_params[1]), Float64(beta_params[2]))
    thr = [i / n_thresholds for i in 1:n_thresholds]

    # --- stage 1: candidates per frame ---------------------------------------
    cand_f = Vector{Vector{Float64}}(undef, nf)
    cand_p = Vector{Vector{Float64}}(undef, nf)
    vprob = zeros(Float64, nf)
    d = zeros(Float64, τmax + 2)       # d[τ+1] for τ = 0..τmax+1
    dn = zeros(Float64, τmax + 2)
    for f in 1:nf
        c = P + 1 + (f - 1) * hs
        s = c - span ÷ 2
        e = 0.0
        @inbounds for i in s:(s + span - 1)
            e += xp[i]^2
        end
        if e <= efloor
            cand_f[f] = Float64[]; cand_p[f] = Float64[]
            continue
        end
        # difference function
        @inbounds for τ in 1:(τmax + 1)
            acc = 0.0
            @simd for j in s:(s + W - 1)
                acc += (xp[j] - xp[j + τ])^2
            end
            d[τ + 1] = acc
        end
        # cumulative mean normalized difference
        dn[1] = 1.0
        run = 0.0
        @inbounds for τ in 1:(τmax + 1)
            run += d[τ + 1]
            dn[τ + 1] = run > 0 ? d[τ + 1] * τ / run : 1.0
        end
        # global minimum of d' within [τmin, τmax]
        gmin = τmin
        @inbounds for τ in τmin:τmax
            dn[τ + 1] < dn[gmin + 1] && (gmin = τ)
        end
        # threshold distribution -> probability per period candidate. For each
        # threshold, the candidate is the minimum of the first dip of d' below
        # it (the first contiguous run of lags with d' < threshold).
        probs = Dict{Int,Float64}()
        for i in eachindex(thr)
            τsel = _first_dip_min(dn, τmin, τmax, thr[i])
            if τsel > 0
                probs[τsel] = get(probs, τsel, 0.0) + prior[i]
            else
                probs[gmin] = get(probs, gmin, 0.0) + abs_min_prob * prior[i]
            end
        end
        fr = Float64[]; pr = Float64[]
        for (τ, p) in probs
            δ, _ = _parabolic(dn[τ], dn[τ + 1], dn[τ + 2])
            push!(fr, fs / (τ + δ))
            push!(pr, p)
        end
        cand_f[f] = fr; cand_p[f] = pr
        vprob[f] = min(sum(pr), 1.0)
    end

    # --- stage 2: HMM ---------------------------------------------------------
    bps = Int(bins_per_semitone)
    M = floor(Int, 12 * bps * log2(fmax / fmin)) + 1
    binf = [fmin * 2^((b - 1) / (12 * bps)) for b in 1:M]
    tobin(fr) = clamp(round(Int, 12 * bps * log2(fr / fmin)) + 1, 1, M)
    dt = hs / fs
    Wt = max(1, round(Int, max_transition_rate * 12 * bps * dt))   # max jump in bins
    # triangular transition weights, normalized per source bin
    logw = [log(Float64(Wt + 1 - abs(Δ))) for Δ in -Wt:Wt]
    logZ = zeros(Float64, M)
    for b in 1:M
        z = 0.0
        for Δ in -Wt:Wt
            1 <= b + Δ <= M && (z += Wt + 1 - abs(Δ))
        end
        logZ[b] = log(z)
    end
    lstay = log(1 - switch_prob)
    lswitch = log(switch_prob)
    tiny = 1e-300

    # observation log-likelihoods for frame f
    ov = zeros(Float64, M)
    function observe!(f)
        fill!(ov, 0.0)
        for (fr, p) in zip(cand_f[f], cand_p[f])
            ov[tobin(fr)] += yin_trust * p
        end
        ou = max((1 - yin_trust * vprob[f]) / M, tiny)
        for b in 1:M
            ov[b] = log(max(ov[b], tiny))
        end
        return log(ou)
    end

    δv = zeros(Float64, M); δu = zeros(Float64, M)
    nv = similar(δv); nu = similar(δu)
    bp = zeros(Int32, 2M, nf)           # back-pointers: 1..M voiced, M+1..2M unvoiced
    lou = observe!(1)
    linit = -log(2M)
    for b in 1:M
        δv[b] = linit + ov[b]
        δu[b] = linit + lou
    end
    for f in 2:nf
        lou = observe!(f)
        @inbounds for b2 in 1:M
            bestv = -Inf; argv = 0
            bestu = -Inf; argu = 0
            for b1 in max(1, b2 - Wt):min(M, b2 + Wt)
                lt = logw[b2 - b1 + Wt + 1] - logZ[b1]
                # to voiced b2
                v = δv[b1] + lt + lstay
                v > bestv && (bestv = v; argv = b1)
                v = δu[b1] + lt + lswitch
                v > bestv && (bestv = v; argv = M + b1)
                # to unvoiced b2
                v = δu[b1] + lt + lstay
                v > bestu && (bestu = v; argu = M + b1)
                v = δv[b1] + lt + lswitch
                v > bestu && (bestu = v; argu = b1)
            end
            nv[b2] = bestv + ov[b2]
            nu[b2] = bestu + lou
            bp[b2, f] = argv
            bp[M + b2, f] = argu
        end
        # renormalize to avoid drift
        m = max(maximum(nv), maximum(nu))
        δv .= nv .- m
        δu .= nu .- m
    end
    # backtrack
    st = 0; best = -Inf
    for b in 1:M
        δv[b] > best && (best = δv[b]; st = b)
        δu[b] > best && (best = δu[b]; st = M + b)
    end
    f0 = fill(NaN, nf)
    voiced = falses(nf)
    for f in nf:-1:1
        if st <= M
            voiced[f] = true
            f0[f] = _pick_freq(cand_f[f], cand_p[f], st, binf[st], tobin)
        end
        f > 1 && (st = Int(bp[st, f]))
    end
    return F0Track(times, f0, Vector{Bool}(voiced), vprob)
end

# Lag of the minimum of the first dip of d' (stored as dn[τ + 1]) below `s`
# within [τmin, τmax]; 0 if d' never drops below `s`.
function _first_dip_min(dn::Vector{Float64}, τmin::Int, τmax::Int, s::Float64)
    τ = τmin
    @inbounds while τ <= τmax && dn[τ + 1] >= s
        τ += 1
    end
    τ > τmax && return 0
    best = τ
    @inbounds while τ <= τmax && dn[τ + 1] < s
        dn[τ + 1] < dn[best + 1] && (best = τ)
        τ += 1
    end
    return best
end

# Frequency for a decoded voiced bin: the most probable candidate in that bin
# (or an adjacent one), else the bin centre.
function _pick_freq(fr, pr, b, fb, tobin)
    best = 0.0; out = fb
    for radius in 0:1
        for (f, p) in zip(fr, pr)
            if abs(tobin(f) - b) == radius && p > best
                best = p; out = f
            end
        end
        best > 0 && return out
    end
    return out
end
