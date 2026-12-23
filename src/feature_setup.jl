# ---------------------------------------------------------------------------------------- #
#                           audio features setup configuration                             #
# ---------------------------------------------------------------------------------------- #
"""
# Filterbank
- `nbands::Int=26`: number of bands
- `spectrogram=MelSpec`: band spectrogram, `MelSpec` or `BarkSpec` (both on an
  auditory filterbank) or `ErbSpec` (on a gammatone filterbank)
- `scale=Htk`: frequency scale (`MelSpec` only): `Htk`, `Slaney`, `Bark`, `Erb`,
  `LinSpace`, `LogSpace` or `Octave`
- `norm=Bandwidth`: band normalization, `Bandwidth`, `Area` or `NoNorm`
- `domain=Linear`: how the bands are drawn (`MelSpec` and `BarkSpec`): `Linear`,
  `Warped` or `Bins`
- `window=Bartlett`: band shape (`MelSpec` and `BarkSpec`); `Linear` and `Warped`
  take `Bartlett` only, `Bins` takes any window
- `freqrange::FreqRange=(20, sr÷2)`: frequency range in Hz

A setting the chosen spectrogram does not use (`scale` with `BarkSpec`, or `scale`,
`domain` and `window` with `ErbSpec`) must keep its default.

# Mfcc
- `ncoeffs::Int=20`: number of DCT coefficients kept
- `rect=Mlog`: rectification:
  `Mlog` (log10), `Nlog` (ln), `CubicRoot` or `Db` (10 log10)
- `dither::Real=0`: only picks the default `floor`: `floatmin(T)` when
  `dither == 0`, `1e-8` otherwise (MATLAB's `dither`)
- `dct=OrthoDct`: DCT matrix, `OrthoDct`, `HtkDct` or `PlainDct`
- `lifter::Int=0`: cepstral lifter length `lift`; coefficient `i` is scaled by
  `1 + lift/2 sin(π i / lift)` (22 in HTK and Kaldi), `0` disables it
- `lifter_offset::Int=0`: added to `i` before liftering (`1` reproduces librosa)
- `first::Int=0`: index of the first coefficient kept (`1` drops C0, HTK default)
- `energy_source=RawEnergy`: source of the frame energy computed by [`Energy`](@ref),
  `RawEnergy` (frame energy of the raw signal) or `SpecEnergy` (sum of the
  front-end spectrum bins)
- `top_db::Real=-Inf`: clip the rectified bands to `maximum - top_db` (librosa's
  `power_to_db(top_db=80)`), meant for `rect=Db`; `-Inf` disables it
"""
struct FeatureSetup{
    T<:AbstractFloat,
    S<:AbstractSpectrogram,
    Sc<:AbstractScale,
    N<:AbstractNormalization,
    Dm<:AbstractDomain,
    W<:AbstractWindow,
    C<:AbstractCepstrum,
    R<:AbstractRectifier,
    D<:AbstractDct,
    E<:AbstractEnergySource,
    Sp<:Tuple # spectral descriptor types, as Tuple{Centroid,Spread,...}
}
    sr::Int
    use_spectrogram::Bool
    winsize::Int
    winstep::Int
    nfft::Int
    preemph::T
    nbands::Int
    freqrange::FreqRange
    ncoeffs::Int
    dither::T
    lifter::Int
    lifter_offset::Int
    first::Int
    top_db::T
    deltas::Int
    delta_length::Int
    use_spectrals::Bool
    # ncontrast::Int
    vad::Bool
    vad_db::T
    min_frames::Int
    max_length::Int
    use_pitch::Bool
    pitch_algo::Type{<:AbstractPitchAlgo}
    pitchrange::FreqRange
    pitch_kwargs::NamedTuple
    nformants::Int
    maximum_formant::T
    use_statistics::Bool
    jitter::Symbol
    shimmer::Symbol
    not_measured::T
    hnr_not_measured::T
    cpp_not_measured::T
    period_range::Tuple{T,T}
    max_period_factor::T
    max_amplitude_factor::T
    min_pairs::Int
    min_correlation::T
    lag_range::Tuple{T,T}
    hnr_periods::T
    cpp_kwargs::NamedTuple

    function FeatureSetup(
        sr::Int;
        use_spectrogram::Bool=true,
        winsize::Int=512,
        winstep::Int=256,
        nfft::Int=nextpow(2, winsize),
        preemph::Float64=0.97,
        spectrogram::Type{S}=MelSpec,
        # filterbank
        nbands::Int=26,
        scale::Type{<:AbstractScale}=Htk,
        norm::Type{<:AbstractNormalization}=Bandwidth,
        domain::Type{<:AbstractDomain}=Linear,
        window::Type{<:AbstractWindow}=Bartlett,
        freqrange::FreqRange=(0, sr ÷ 2),
        # mfcc
        cepstrum::Type{<:AbstractCepstrum}=Mfcc,
        ncoeffs::Int=20,
        rect::Type{<:AbstractRectifier}=Mlog,
        dither::Real=0.0,
        dct::Type{<:AbstractDct}=OrthoDct,
        lifter::Int=0,
        lifter_offset::Int=0,
        first::Int=0,
        energy_source::Type{<:AbstractEnergySource}=RawEnergy,
        top_db::Real=(-Inf),
        # deltas
        deltas::Int=0,
        delta_length::Int=9,
        ## delta source TODO
        use_spectrals::Bool=true,
        spectrals::AbstractVector=Type{<:AbstractSpectral}[],
        # vad
        vad::Bool=false,
        vad_db::Float64=30.0,
        min_frames::Int=10,
        max_length::Int=0,
        # ncontrast::Int=6,
        # pitch
        use_pitch::Bool=true,
        pitch_algo::Type{<:AbstractPitchAlgo}=Rapt,
        pitchrange::FreqRange=(50, 450),
        pitch_kwargs::NamedTuple=(;),
        nformants::Int=0,
        maximum_formant::Real=5500.0,
        # statistics
        use_statistics::Bool=false,
        jitter::Symbol=:local,
        shimmer::Symbol=:local,
        not_measured::Real=-1.0,
        hnr_not_measured::Real=-50.0,
        cpp_not_measured::Real=0.0,
        period_range::Tuple{Real,Real}=(0.0,0.0),
        max_period_factor::Real=1.3,
        max_amplitude_factor::Real=1.6,
        min_pairs::Int=3,
        min_correlation::Real=0.45,
        lag_range::Tuple{Real,Real}=(0.8, 1.2),
        hnr_periods::Real=4.5,
        cpp_kwargs::NamedTuple=(;),

        resolution::Type{T}=Float32
    ) where {T<:AbstractFloat,S<:AbstractSpectrogram}

        check_args(;
            sr, winsize, winstep, nfft, preemph, nbands, spectrogram, scale, domain,
            window, freqrange, ncoeffs,
            first, lifter, dither, deltas, delta_length, # ncontrast,
            spectrals, nformants, vad_db, min_frames, max_length, pitchrange
        )
        maximum_formant > 0 || throw(ArgumentError("maximum_formant must be positive, " *
            "got $maximum_formant"))

        new{
            resolution,
            spectrogram,
            scale,
            norm,
            domain,
            window,
            cepstrum,
            rect,
            dct,
            energy_source,
            Tuple{spectrals...}
        }(
            sr,
            use_spectrogram,
            winsize,
            winstep,
            nfft,
            preemph,
            nbands,
            freqrange,
            ncoeffs,
            dither,
            lifter,
            lifter_offset,
            first,
            top_db,
            deltas,
            delta_length,
            use_spectrals,
            # ncontrast,
            vad,
            vad_db,
            min_frames,
            max_length,

            use_pitch,
            pitch_algo,
            pitchrange,
            pitch_kwargs,
            nformants,
            maximum_formant,
            use_statistics,
            jitter,
            shimmer,
            not_measured,
            hnr_not_measured,
            cpp_not_measured,
            period_range,
            max_period_factor,
            max_amplitude_factor,
            min_pairs,
            min_correlation,
            lag_range,
            hnr_periods,
            cpp_kwargs,
        )
    end
end

# ---------------------------------------------------------------------------------------- #
#                                         methods                                          #
# ---------------------------------------------------------------------------------------- #
# Base.eltype(::FeatureSetup{T}) where {T} = T

# Internal getters. The type-valued settings are type parameters of `FeatureSetup`
# (T, S, Sc, N, Dm, W, C, R, D, E, M, Sp, in this order): their getters return the type,
# so code dispatching on them is compiled for the exact choice.
@inline get_spectrogram(::FeatureSetup{T,S}) where {T,S} = S
@inline get_scale(::FeatureSetup{T,S,Sc}) where {T,S,Sc} = Sc
@inline get_norm(::FeatureSetup{T,S,Sc,N}) where {T,S,Sc,N} = N
@inline get_domain(::FeatureSetup{T,S,Sc,N,Dm}) where {T,S,Sc,N,Dm} = Dm
@inline get_window(::FeatureSetup{T,S,Sc,N,Dm,W}) where {T,S,Sc,N,Dm,W} = W
@inline get_cepstrum(::FeatureSetup{T,S,Sc,N,Dm,W,C}) where {T,S,Sc,N,Dm,W,C} = C
@inline get_rect(::FeatureSetup{T,S,Sc,N,Dm,W,C,R}) where {T,S,Sc,N,Dm,W,C,R} = R
@inline get_dct(::FeatureSetup{T,S,Sc,N,Dm,W,C,R,D}) where {T,S,Sc,N,Dm,W,C,R,D} = D
@inline get_energy_source(
    ::FeatureSetup{T,S,Sc,N,Dm,W,C,R,D,E}
) where {T,S,Sc,N,Dm,W,C,R,D,E} = E
# spectral descriptors are stored as Tuple{Centroid,Spread,...}: `fieldtypes` returns
# them as a tuple of types, `()` when there are none
@inline get_spectrals(
    ::FeatureSetup{T,S,Sc,N,Dm,W,C,R,D,E,Sp}
) where {T,S,Sc,N,Dm,W,C,R,D,E,Sp} = fieldtypes(Sp)

@inline get_sr(f::FeatureSetup) = f.sr
@inline get_winsize(f::FeatureSetup) = f.winsize
@inline get_winstep(f::FeatureSetup) = f.winstep
@inline get_nfft(f::FeatureSetup) = f.nfft
@inline get_overlap(f::FeatureSetup) = f.winsize - f.winstep
@inline get_nbands(f::FeatureSetup) = f.nbands
@inline get_freqrange(f::FeatureSetup) = f.freqrange
@inline get_ncoeffs(f::FeatureSetup) = f.ncoeffs
@inline get_dither(f::FeatureSetup) = f.dither
@inline get_lifter(f::FeatureSetup) = f.lifter
@inline get_lifter_offset(f::FeatureSetup) = f.lifter_offset
@inline get_first(f::FeatureSetup) = f.first
@inline get_top_db(f::FeatureSetup) = f.top_db

# filterbank keywords for the band spectrogram of the setup: each one gets only the
# settings it accepts (BarkSpec fixes the scale, ErbSpec draws gammatone responses)
fbank_kwargs(f::FeatureSetup) = fbank_kwargs(get_spectrogram(f), f)
fbank_kwargs(::Type{MelSpec}, f::FeatureSetup) = (; nbands=get_nbands(f),
    scale=get_scale(f), norm=get_norm(f), domain=get_domain(f), window=get_window(f),
    freqrange=get_freqrange(f))
fbank_kwargs(::Type{BarkSpec}, f::FeatureSetup) = (; nbands=get_nbands(f),
    norm=get_norm(f), domain=get_domain(f), window=get_window(f),
    freqrange=get_freqrange(f))
fbank_kwargs(::Type{ErbSpec}, f::FeatureSetup) = (; nbands=get_nbands(f),
    norm=get_norm(f), freqrange=get_freqrange(f))

# not used yet
# @inline get_preemph(f::FeatureSetup) = f.preemph
@inline get_deltas(f::FeatureSetup) = f.deltas
# @inline get_delta_length(f::FeatureSetup) = f.delta_length
# @inline get_ncontrast(f::FeatureSetup) = f.ncontrast
@inline get_vad(f::FeatureSetup) = f.vad
@inline get_vad_db(f::FeatureSetup) = f.vad_db
@inline get_min_frames(f::FeatureSetup) = f.min_frames
# @inline get_max_length(f::FeatureSetup) = f.max_length
@inline get_pitch_algo(f::FeatureSetup) = f.pitch_algo
@inline get_pitchrange(f::FeatureSetup) = f.pitchrange
@inline get_pitch_kwargs(f::FeatureSetup) = f.pitch_kwargs
@inline get_nformants(f::FeatureSetup) = f.nformants
@inline get_maximum_formant(f::FeatureSetup) = f.maximum_formant
# statistics
@inline get_jitter(f::FeatureSetup) = f.jitter
@inline get_shimmer(f::FeatureSetup) = f.shimmer
@inline get_not_measured(f::FeatureSetup) = f.not_measured
@inline get_hnr_not_measured(f::FeatureSetup) = f.hnr_not_measured
@inline get_cpp_not_measured(f::FeatureSetup) = f.cpp_not_measured
@inline get_period_range(f::FeatureSetup) = f.period_range
@inline get_max_period_factor(f::FeatureSetup) = f.max_period_factor
@inline get_max_amplitude_factor(f::FeatureSetup) = f.max_amplitude_factor
@inline get_min_pairs(f::FeatureSetup) = f.min_pairs
@inline get_min_correlation(f::FeatureSetup) = f.min_correlation
@inline get_lag_range(f::FeatureSetup) = f.lag_range
@inline get_hnr_periods(f::FeatureSetup) = f.hnr_periods
@inline get_cpp_kwargs(f::FeatureSetup) = f.cpp_kwargs

# cepstral column names, prefixed by the cepstrum type, base coefficients first then each
# delta order: mfcc1..mfccN, dmfcc1..dmfccN, ddmfcc1..ddmfccN, ... (gtcc1.. for Gtcc)
@inline function get_cepstrum_names(f::FeatureSetup)
    c = lowercase(string(nameof(get_cepstrum(f))))
    String[repeat("d", k) * "$c$i" for k in 0:f.deltas for i in 1:f.ncoeffs]
end

# column name of a spectral descriptor: `AudioTools.Centroid` -> "centroid"
@inline spectral_name(s::Type{<:AudioTools.AbstractSpectral}) = lowercase(string(nameof(s)))

@inline get_spectral_names(f::FeatureSetup) = 
    String[spectral_name(S) for S in get_spectrals(f)]

@inline get_formant_names(f::FeatureSetup) = String["f$i" for i in 1:f.nformants]

# one column per jitter and shimmer kind (Praat's measures, one value per file): `jitter`,
# `shimmer` for the `:local` kinds, `jitter_<kind>`, `shimmer_<kind>` for the others; then
# Praat's voice breaks, `voice_breaks` (number) and `degree_voice_breaks` (fraction)
# (disabled); then Praat's harmonicity, `hnr` (mean, dB) and `hnr_sd` (its standard
# deviation); then Praat's long-term average spectrum, `ltas_slope` (dB, 1-4 kHz over
# 0-1 kHz) and `hammarberg` (dB, peak of 0-2 kHz minus peak of 2-5 kHz); then Praat's
# glottal-to-noise excitation ratio, `gne` (disabled); then Praat's voice report on a
# PraatAc track, `fraction_unvoiced`, `mean_autocorrelation` and `mean_nhr`
function get_voice_quality_names(f::FeatureSetup)
    jk, sk = _kinds(f.jitter), _kinds(f.shimmer)
    foreach(_jitter_spec, jk)
    foreach(_shimmer_spec, sk)
    return vcat(String[_vq_stem("jitter", k) for k in jk],
        String[_vq_stem("shimmer", k) for k in sk],
        ["hnr", "hnr_sd", "ltas_slope", "hammarberg"],
    )
end

# ---------------------------------------------------------------------------------------- #
#                                        base show                                        #
# ---------------------------------------------------------------------------------------- #
function Base.show(io::IO, f::FeatureSetup{T}) where T
    print(io, "FeatureSetup{$T}(sr=$(f.sr) Hz, win=$(f.winsize)/$(f.winstep), " *
        "nfft=$(f.nfft), nbands=$(f.nbands), ncoeffs=$(f.ncoeffs))")
end

function Base.show(io::IO, ::MIME"text/plain", f::FeatureSetup{T}) where T
    println(io, "FeatureSetup{$T}")
    println(io, "  Sample rate:     $(f.sr) Hz")
    println(io, "  Window:          $(f.winsize) samples, step $(f.winstep) " *
        "(overlap $(get_overlap(f)))")
    println(io, "  Pre-emphasis:    $(f.preemph)")
    println(io, "  FFT length:      $(f.nfft)")
    println(io, "  Filterbank:      $(nameof(get_spectrogram(f))), $(f.nbands) bands")
    println(io, "  Band design:     " * join(
        ["$(nameof(v))" for (k, v) in pairs(fbank_kwargs(f))
            if k in (:scale, :norm, :domain, :window)], ", "))
    println(io, "  Frequency range: $(f.freqrange[1]) - $(f.freqrange[2]) Hz")
    println(io, "  Cepstrum:        $(nameof(get_cepstrum(f))), $(f.ncoeffs) coefficients" *
        " (from index $(f.first))")
    println(io, "  Rectification:   $(nameof(get_rect(f)))" *
        (isfinite(f.top_db) ? ", top_db $(f.top_db)" : ""))
    println(io, "  Dither:          $(f.dither)")
    println(io, "  DCT:             $(nameof(get_dct(f)))")
    println(io, "  Lifter:          $(f.lifter == 0 ? "none" :
        "$(f.lifter) (offset $(f.lifter_offset))")")
    println(io, "  Energy:          $(nameof(get_energy_source(f)))")
    println(io, "  Deltas:          $(f.deltas == 0 ? "none" :
        "order $(f.deltas), length $(f.delta_length)")")
    # println(io, "  Contrast bands:  $(f.ncontrast)")
    println(io, "  Spectrals:       $(isempty(get_spectrals(f)) ? "none" :
        join(nameof.(get_spectrals(f)), ", "))")
    println(io, "  Formants:        $(f.nformants == 0 ? "none" :
        "$(f.nformants), Praat burg up to $(f.maximum_formant) Hz")")
    println(io, "  VAD:             $(f.vad ?
        "yes, $(f.vad_db) dB, min $(f.min_frames) frames" : "no")")
    println(io, "  Max length:      $(f.max_length == 0 ? "unlimited" : f.max_length)")
    println(io, "  Pitch range:     $(f.pitchrange[1]) - $(f.pitchrange[2]) Hz")
    println(io, "  Pitch algorithm: $(nameof(f.pitch_algo))")
    println(io, "  Pitch kwargs:    $(isempty(f.pitch_kwargs) ?
        "defaults" : f.pitch_kwargs)")
    print(io,   "  Voice quality:   $(f.use_statistics ?
        "Praat jitter $(f.jitter), shimmer $(f.shimmer), hnr, ltas, voice report" : "no")")
end

# ---------------------------------------------------------------------------------------- #
#                                       check args                                         #
# ---------------------------------------------------------------------------------------- #
# validate the FeatureSetup keyword arguments; throws an ArgumentError on the first
# invalid one. Bounds mirror the checks done downstream (frames, mfcc, deltas), so a bad
# setup fails at construction instead of mid-extraction.
function check_args(;
    sr::Int,
    winsize::Int,
    winstep::Int,
    preemph::Real,
    nfft::Int,
    nbands::Int,
    spectrogram::Type{<:AbstractSpectrogram},
    scale::Type{<:AbstractScale},
    domain::Type{<:AbstractDomain},
    window::Type{<:AbstractWindow},
    freqrange::FreqRange,
    ncoeffs::Int,
    first::Int,
    lifter::Int,
    dither::Real,
    deltas::Int,
    delta_length::Int,
    # ncontrast::Int,
    spectrals::AbstractVector,
    nformants::Int,
    vad_db::Real,
    min_frames::Int,
    max_length::Int,
    pitchrange::Tuple{Int,Int}
)
    nyquist = sr ÷ 2

    sr > 0 || throw(ArgumentError("sr must be positive, got $sr"))

    # framing
    winsize > 0 || throw(ArgumentError("winsize must be positive, got $winsize"))
    winstep > 0 || throw(ArgumentError("winstep must be positive, got $winstep"))
    winstep ≤ winsize || throw(ArgumentError(
        "winstep ($winstep) must not exceed winsize ($winsize)"))
    0.0 ≤ preemph < 1.0 || throw(ArgumentError(
        "preemph must be in [0.0, 1.0), got $preemph"))
    nfft ≥ winsize || throw(ArgumentError(
        "nfft ($nfft) must be ≥ winsize ($winsize)"))

    # filterbank
    nbands ≥ 1 || throw(ArgumentError("nbands must be ≥ 1, got $nbands"))
    spectrogram in (MelSpec, BarkSpec, ErbSpec) || throw(ArgumentError(
        "spectrogram must be MelSpec, BarkSpec or ErbSpec, got $spectrogram"))
    spectrogram === MelSpec || scale === Htk || throw(ArgumentError(
        "scale applies to MelSpec only; $spectrogram fixes its own scale, got scale=$scale"))
    if spectrogram === ErbSpec
        domain === Linear && window === Bartlett || throw(ArgumentError(
            "domain and window do not apply to ErbSpec (gammatone responses), " *
            "got domain=$domain, window=$window"))
    else
        domain === Bins || window === Bartlett || throw(ArgumentError(
            "the $domain domain draws triangular bands (window=Bartlett), " *
            "got window=$window; use domain=Bins for other window shapes"))
    end
    lo, hi = freqrange
    0 ≤ lo < hi ≤ nyquist || throw(ArgumentError(
        "freqrange must satisfy 0 ≤ low < high ≤ sr÷2 = $nyquist, got $freqrange"))

    # cepstrum
    ncoeffs ≥ 1 || throw(ArgumentError("ncoeffs must be ≥ 1, got $ncoeffs"))
    first ≥ 0 || throw(ArgumentError("first must be ≥ 0, got $first"))
    first + ncoeffs ≤ nbands || throw(ArgumentError(
        "first + ncoeffs = $(first + ncoeffs) exceeds nbands ($nbands)"))
    lifter ≥ 0 || throw(ArgumentError("lifter must be ≥ 0, got $lifter"))
    dither ≥ 0 || throw(ArgumentError("dither must be ≥ 0, got $dither"))
    deltas ≥ 0 || throw(ArgumentError("deltas must be ≥ 0, got $deltas"))
    if deltas > 0
        delta_length > 2 || throw(ArgumentError(
            "delta_length must be > 2, got $delta_length"))
        isodd(delta_length) || throw(ArgumentError(
            "delta_length must be odd, got $delta_length"))
    end

    # other descriptors
    # ncontrast ≥ 0 || throw(ArgumentError("ncontrast must be ≥ 0, got $ncontrast"))
    for s in spectrals
        s isa Type && s <: AbstractSpectral || throw(ArgumentError(
            "spectrals must contain spectral descriptor types (Centroid, BandwidthSpec, " *
            "...), got $s"))
    end
    allunique(spectrals) || throw(ArgumentError(
        "spectrals contains duplicates: $spectrals"))
    nformants ≥ 0 || throw(ArgumentError("nformants must be ≥ 0, got $nformants"))

    # voice activity detection and length limits
    vad_db > 0 || throw(ArgumentError("vad_db must be positive, got $vad_db"))
    min_frames ≥ 1 || throw(ArgumentError("min_frames must be ≥ 1, got $min_frames"))
    max_length ≥ 0 || throw(ArgumentError(
        "max_length must be ≥ 0 (0 = unlimited), got $max_length"))

    # pitch
    flo, fhi = pitchrange
    0 < flo < fhi ≤ nyquist || throw(ArgumentError(
        "pitchrange must satisfy 0 < low < high ≤ sr÷2 = $nyquist, got $pitchrange"))

    return nothing
end
