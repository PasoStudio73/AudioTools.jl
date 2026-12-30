# ---------------------------------------------------------------------------------------- #
#                            pitch dynamics: how the voice moves                           #
# ---------------------------------------------------------------------------------------- #
# How far, how fast and how suddenly f0 moves, on the frame grid of a `Pitch`. Everything is
# in semitones: a movement of 4 semitones is the same for a low and for a high voice, so the
# measures of different speakers can be compared, and the usual pitch does not matter.
#
# A tracker makes two kinds of errors, more often on a hoarse voice, that look like sudden
# movements and are not: it jumps to a multiple or a fraction of f0 (an octave, a twelfth), and
# it loses the voice for some frames. `semitones` undoes the first, `pitch_jumps` never
# compares two sides of the second.

# semitones between f0 and its double and triple: the usual errors of a tracker
const _TRACKING_ERRORS = (12.0, -12.0, 12log2(3), -12log2(3))

# frames of `p` in `seconds`, at least `atleast`
_nframes_of(p::Pitch, seconds::Real, atleast::Int=1) =
    max(atleast, round(Int, seconds * p.setup.sr / p.setup.winstep))

"""
    semitones(p::Pitch; reference=100, min_voiced=0.03, tolerance=2.5) -> Vector{T}

The f0 track of `p` in semitones above `reference` Hz, `NaN` where there is no voice, without
the errors that would look like movements of the voice:

* voiced stretches shorter than `min_voiced` seconds are dropped;
* a frame that lies an octave or a twelfth (f0 times or divided by 2 or 3), within `tolerance`
  semitones, from the median of the last 5 voiced frames is moved back by that interval.

The voice itself seldom moves that far from one frame to the next; when it does (9.5 semitones
or more with the default), that movement is lost too. If the track starts on a wrong octave, the octave of most of its frames
is kept.
"""
function semitones(p::Pitch{T}; reference::Real=100, min_voiced::Real=0.03,
    tolerance::Real=2.5) where T
    reference > 0 || throw(ArgumentError("reference must be positive, got $reference Hz"))
    0 ≤ tolerance < 6 || throw(ArgumentError("tolerance must be in [0, 6) semitones, " *
        "got $tolerance"))
    st = fill(T(NaN), length(p))
    shift = zeros(T, length(p))
    recent = T[]
    shortest = _nframes_of(p, min_voiced)
    for run in _voiced_stretches(p.voiced)
        length(run) ≥ shortest || continue
        for k in run
            p.f0[k] > 0 || continue
            v = T(12 * log2(p.f0[k] / reference))
            if !isempty(recent)
                d = v - median(recent)
                for e in _TRACKING_ERRORS
                    abs(d - e) ≤ tolerance && (shift[k] = -T(e); break)
                end
            end
            st[k] = v + shift[k]
            push!(recent, st[k])
            length(recent) > 5 && popfirst!(recent)
        end
    end
    # the shift most frames got is that of a track that started on the wrong octave
    voiced = findall(!isnan, st)
    if !isempty(voiced)
        shifts = view(shift, voiced)
        usual = argmax(s -> count(==(s), shifts), unique(shifts))
        st .-= usual
    end
    return st
end

"""
    pitch_jumps(p::Pitch; min_jump=3, span=0.08, kwargs...) -> Vector{Pair{Int,T}}

The sudden changes of pitch in `p`: `frame => semitones`, positive when the pitch goes up, in
order of time. A change is sudden when the median pitch of the `span` seconds from the frame on
differs by at least `min_jump` semitones from that of the `span` seconds before it. With the
defaults this is about 40 semitones per second, close to the fastest a voice can move (Xu and
Sun 2002): intonation is slower.

Both sides must belong to the same voiced stretch and be voiced for at least half of `span`,
so a gap of the voice, or of the tracker, is never a jump, whatever the pitch after it. Of the
changes closer than `span` only the largest counts. `kwargs` go to [`semitones`](@ref), which
removes the octave errors of the tracker.

# References
- Y. Xu and X. Sun (2002), "Maximum speed of pitch change and how it may relate to speech",
  *J. Acoust. Soc. Am.* 111, 1399-1413.
"""
function pitch_jumps(p::Pitch{T}; min_jump::Real=3, span::Real=0.08, kwargs...) where T
    min_jump > 0 || throw(ArgumentError("min_jump must be positive, got $min_jump"))
    span > 0 || throw(ArgumentError("span must be positive, got $span"))
    return _pitch_jumps(semitones(p; kwargs...), _nframes_of(p, span, 2), T(min_jump))
end

# jumps of a track in semitones; `w` frames on each side
function _pitch_jumps(st::Vector{T}, w::Int, min_jump::T) where T
    change = zeros(T, length(st))
    half = cld(w, 2)
    for run in _voiced_stretches(.!isnan.(st)), t in first(run)+half:last(run)-half+1
        before = view(st, max(first(run), t - w):t-1)
        after = view(st, t:min(last(run), t + w - 1))
        change[t] = median(after) - median(before)
    end
    jumps = Pair{Int,T}[]
    while !isempty(change)
        size, t = findmax(abs, change)
        size ≥ min_jump || break
        # a clean step gives the same change at several frames: the jump is half way
        last_ = t
        while last_ < length(change) && change[last_+1] ≈ change[t]
            last_ += 1
        end
        t = (t + last_) ÷ 2
        push!(jumps, t => change[t])
        change[max(1, t - w):min(end, t + w)] .= 0
    end
    return sort!(jumps; by=first)
end

"""
    pitch_dynamics(p::Pitch; min_jump=3, span=0.08, kwargs...) -> NamedTuple

How the pitch of `p` moves, in semitones, free from the octave errors and the gaps of the
tracker (see [`semitones`](@ref) and [`pitch_jumps`](@ref), which take the keywords):

* `range`: from the 5th to the 95th percentile of the track;
* `speed`: median speed inside the voiced stretches, in semitones per second, over 50 ms;
* `jump_rate`: sudden changes of at least `min_jump` semitones, per second of signal;
* `jump_size`: the largest of them, whatever its direction.

The duration is `nframes * winstep / sr`. Without voice every measure is 0. Meant for a track
with a hop of about 10 ms and a real voicing decision ([`Rapt`](@ref), [`PraatAc`](@ref)):
`Ncf` with its default threshold calls every frame voiced, noise included.
"""
function pitch_dynamics(p::Pitch{T}; min_jump::Real=3, span::Real=0.08, kwargs...) where T
    min_jump > 0 || throw(ArgumentError("min_jump must be positive, got $min_jump"))
    span > 0 || throw(ArgumentError("span must be positive, got $span"))
    st = semitones(p; kwargs...)
    voiced = filter(!isnan, st)
    isempty(voiced) &&
        return (range=zero(T), speed=zero(T), jump_rate=zero(T), jump_size=zero(T))

    h = _nframes_of(p, 0.05)
    per_second = T(p.setup.sr / (h * p.setup.winstep))
    speeds = T[abs(st[t+h] - st[t]) * per_second for run in _voiced_stretches(.!isnan.(st))
        for t in first(run):last(run)-h]
    jumps = _pitch_jumps(st, _nframes_of(p, span, 2), T(min_jump))
    lo, hi = quantile(voiced, (0.05, 0.95))
    return (
        range = T(hi - lo),
        speed = isempty(speeds) ? zero(T) : T(median(speeds)),
        jump_rate = T(length(jumps) * p.setup.sr / (length(p) * p.setup.winstep)),
        jump_size = isempty(jumps) ? zero(T) : maximum(j -> abs(last(j)), jumps),
    )
end
