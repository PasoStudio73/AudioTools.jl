# ---------------------------------------------------------------------------------------- #
#                                         setup                                            #
# ---------------------------------------------------------------------------------------- #
"""
    Prosody(; pitch_method="rapt", size_frame=0.02, step=0.01, thr_len=0.14,
            minf0=60, maxf0=350, voice_bias=-0.2, P=5)

Prosody feature extractor (translation of DisVoice's `Prosody` class) with the
same configuration fields and defaults:

* `pitch_method`: `"rapt"` (native port of SPTK's RAPT) or `"praat"` (runs the
  external Praat binary);
* `size_frame`, `step`: frame length and hop in seconds;
* `thr_len`: unvoiced segments longer than this (seconds) are pauses;
* `minf0`, `maxf0`: F0 search range in Hz;
* `voice_bias`: RAPT voicing bias;
* `P`: degree of the polynomials used for the dynamic features.

The feature names are available as `p.head_st` / `p.head_dyn` (also
[`HEAD_ST`](@ref), [`HEAD_DYN`](@ref)).
"""
struct ProsodySetup{T<:AbstractFloat} <: AbstractSetup
    pitch_method::Symbol
    size_frame::T
    step::T
    thr_len::T
    minf0::T
    maxf0::T
    voice_bias::T
    P::Int

    function ProsodySetup(;
        pitch_method::Symbol=:rapt,
        size_frame::Real=0.02,
        step::Real=0.01,
        thr_len::Real=0.14,
        minf0::Int=60,
        maxf0::Int=350,
        voice_bias::Real=-0.2,
        P::Integer=5,
        resolution::Type=Float32
    )
        pitch_method in (:rapt, :praat) ||
            throw(ArgumentError("pitch_method must be :rapt or :praat"))
        new{resolution}(
            pitch_method,
            size_frame,
            step,
            thr_len,
            minf0,
            maxf0,
            voice_bias,
            P
        )
    end
end
