# ---------------------------------------------------------------------------------------- #
#                           audio features setup configuration                             #
# ---------------------------------------------------------------------------------------- #
struct FeatureSetup{T<:AbstractFloat,S<:AbstractSpectrogram,C<:AbstractCepstrum}
    sr::Int
    winsize::Int
    winstep::Int
    preemph::T
    nfft::Int
    nbands::Int
    freqrange::FreqRange
    ncoeffs::Int
    energy_mode::Symbol
    deltas::Int
    delta_length::Int
    ncontrast::Int
    spectrals::Vector{Type{<:AbstractSpectral}}
    nformants::Int
    vad::Bool
    vad_db::T
    min_frames::Int
    max_length::Int
    pitch_algo::Type{<:AbstractPitchAlgo}
    pitchrange::Tuple{Int,Int}
    pitch_kwargs::NamedTuple
    voice_quality::Bool

    function FeatureSetup(
        sr::Int;
        winsize::Int=512,
        winstep::Int=256,
        preemph::Float64=0.97,
        nfft::Int=nextpow(2, winsize),
        nbands::Int=26,
        filterbank::Type{S}=MelSpec,
        freqrange::FreqRange=(20, sr ÷ 2),
        ncoeffs::Int=20,
        cepstrum::Type{C}=Mfcc,
        energy_mode::Symbol=:append,
        deltas::Int=0,
        delta_length::Int=5,
        ncontrast::Int=6,
        spectrals::AbstractVector=Type{<:AbstractSpectral}[],
        nformants::Int=0,
        vad::Bool=false,
        vad_db::Float64=30.0,
        min_frames::Int=10,
        max_length::Int=0,
        pitch_algo::Type{<:AbstractPitchAlgo}=Rapt,
        pitchrange::Tuple{Int,Int}=(50, 450),
        pitch_kwargs::NamedTuple=(;),
        voice_quality::Bool=false,
        resolution::Type{T}=Float32
    ) where {T<:AbstractFloat,S<:AbstractSpectrogram,C<:AbstractCepstrum}

        check_args(;
            sr, winsize, winstep, preemph, nfft, nbands, freqrange, ncoeffs, energy_mode,
            deltas, delta_length, ncontrast, spectrals, nformants, vad_db, min_frames,
            max_length, pitchrange
        )

        new{resolution,filterbank,cepstrum}(
            sr,
            winsize,
            winstep,
            preemph,
            nfft,
            nbands,
            freqrange,
            ncoeffs,
            energy_mode,
            deltas,
            delta_length,
            ncontrast,
            spectrals,
            nformants,
            vad,
            vad_db,
            min_frames,
            max_length,
            pitch_algo,
            pitchrange,
            pitch_kwargs,
            voice_quality
        )
    end
end

# ---------------------------------------------------------------------------------------- #
#                                         methods                                          #
# ---------------------------------------------------------------------------------------- #
Base.eltype(::FeatureSetup{T}) where {T} = T
@inline get_filterbank(::FeatureSetup{T,S}) where {T,S} = S
@inline get_cepstrum(::FeatureSetup{T,S,C}) where {T,S,C} = C

@inline get_sr(f::FeatureSetup) = f.sr
@inline get_winsize(f::FeatureSetup) = f.winsize
@inline get_winstep(f::FeatureSetup) = f.winstep
@inline get_overlap(f::FeatureSetup) = f.winsize - f.winstep
@inline get_preemph(f::FeatureSetup) = f.preemph
@inline get_nfft(f::FeatureSetup) = f.nfft
@inline get_nbands(f::FeatureSetup) = f.nbands
@inline get_freqrange(f::FeatureSetup) = f.freqrange
@inline get_ncoeffs(f::FeatureSetup) = f.ncoeffs
@inline get_energy_mode(f::FeatureSetup) = f.energy_mode
@inline get_deltas(f::FeatureSetup) = f.deltas
@inline get_delta_length(f::FeatureSetup) = f.delta_length
@inline get_ncontrast(f::FeatureSetup) = f.ncontrast
@inline get_spectrals(f::FeatureSetup) = f.spectrals
@inline get_nformants(f::FeatureSetup) = f.nformants
@inline get_vad(f::FeatureSetup) = f.vad
@inline get_vad_db(f::FeatureSetup) = f.vad_db
@inline get_min_frames(f::FeatureSetup) = f.min_frames
@inline get_max_length(f::FeatureSetup) = f.max_length
@inline get_pitch_algo(f::FeatureSetup) = f.pitch_algo
@inline get_pitchrange(f::FeatureSetup) = f.pitchrange
@inline get_pitch_kwargs(f::FeatureSetup) = f.pitch_kwargs
@inline get_voice_quality(f::FeatureSetup) = f.voice_quality

# ---------------------------------------------------------------------------------------- #
#                                        base shiow                                        #
# ---------------------------------------------------------------------------------------- #
function Base.show(io::IO, f::FeatureSetup{T}) where T
    print(io, "FeatureSetup{$T}(sr=$(f.sr) Hz, win=$(f.winsize)/$(f.winstep), " *
        "nfft=$(f.nfft), nbands=$(f.nbands), ncoeffs=$(f.ncoeffs))")
end

function Base.show(io::IO, ::MIME"text/plain", f::FeatureSetup{T}) where T
    println(io, "FeatureSetup{$T}")
    println(io, "    Sample rate:     $(f.sr) Hz")
    println(io, "    Window:          $(f.winsize) samples, step $(f.winstep) " *
        "(overlap $(get_overlap(f)))")
    println(io, "    Pre-emphasis:    $(f.preemph)")
    println(io, "    FFT length:      $(f.nfft)")
    println(io, "    Filterbank:      $(nameof(get_filterbank(f))), $(f.nbands) bands")
    println(io, "    Frequency range: $(f.freqrange[1]) - $(f.freqrange[2]) Hz")
    println(io, "    Cepstrum:        $(nameof(get_cepstrum(f))), $(f.ncoeffs) coefficients")
    println(io, "    Energy:          $(f.energy_mode)")
    println(io, "    Deltas:          $(f.deltas == 0 ? "none" :
        "order $(f.deltas), length $(f.delta_length)")")
    println(io, "    Contrast bands:  $(f.ncontrast)")
    println(io, "    Spectrals:       $(isempty(f.spectrals) ? "none" :
        join(nameof.(f.spectrals), ", "))")
    println(io, "    Formants:        $(f.nformants == 0 ? "none" : f.nformants)")
    println(io, "    VAD:             $(f.vad ?
        "yes, $(f.vad_db) dB, min $(f.min_frames) frames" : "no")")
    println(io, "    Max length:      $(f.max_length == 0 ? "unlimited" : f.max_length)")
    println(io, "    Pitch range:     $(f.pitchrange[1]) - $(f.pitchrange[2]) Hz")
    println(io, "    Pitch algorithm: $(nameof(f.pitch_algo))")
    println(io, "    Pitch kwargs:    $(isempty(f.pitch_kwargs) ?
        "defaults" : f.pitch_kwargs)")
    print(io,   "    Voice quality:   $(f.voice_quality ?
        "jitter, shimmer, hnr, cpp" : "no")")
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
    freqrange::FreqRange,
    ncoeffs::Int,
    energy_mode::Symbol,
    deltas::Int,
    delta_length::Int,
    ncontrast::Int,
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
    lo, hi = freqrange
    0 ≤ lo < hi ≤ nyquist || throw(ArgumentError(
        "freqrange must satisfy 0 ≤ low < high ≤ sr÷2 = $nyquist, got $freqrange"))

    # cepstrum
    1 ≤ ncoeffs ≤ nbands || throw(ArgumentError(
        "ncoeffs must be in [1, nbands = $nbands], got $ncoeffs"))
    energy_mode in (:none, :replace, :append, :prepend) || throw(ArgumentError(
        "energy_mode must be :none, :replace, :append or :prepend, got :$energy_mode"))
    deltas ≥ 0 || throw(ArgumentError("deltas must be ≥ 0, got $deltas"))
    if deltas > 0
        delta_length > 2 || throw(ArgumentError(
            "delta_length must be > 2, got $delta_length"))
        isodd(delta_length) || throw(ArgumentError(
            "delta_length must be odd, got $delta_length"))
    end

    # other descriptors
    ncontrast ≥ 0 || throw(ArgumentError("ncontrast must be ≥ 0, got $ncontrast"))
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
