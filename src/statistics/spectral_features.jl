# ---------------------------------------------------------------------------------------- #
#                                audio features extraction                                 #
# ---------------------------------------------------------------------------------------- #
function spectral_features(
    audio::AudioFile{T},
    audio_setup::FeatureSetup{T,S,Sc,N,Dm,W,C,R,D,E,Sp}
) where {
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
    Sp<:Tuple
}
    check_args(audio, audio_setup)

    stft = Stft(
        audio;
        winsize=get_winsize(audio_setup),
        winstep=get_winstep(audio_setup),
        nfft=get_nfft(audio_setup)
    )
    # band spectrogram (MelSpec, BarkSpec or ErbSpec)
    bands = get_spectrogram(audio_setup)(stft; fbank_kwargs(audio_setup)...)

    # cepstrum (Mfcc or Gtcc)
    cepstrum = get_cepstrum(audio_setup)(
        bands;
        ncoeffs=get_ncoeffs(audio_setup),
        rect=get_rect(audio_setup),
        dither=get_dither(audio_setup),
        dct=get_dct(audio_setup),
        lifter=get_lifter(audio_setup),
        lifter_offset=get_lifter_offset(audio_setup),
        first=get_first(audio_setup),
        top_db=get_top_db(audio_setup)
    )
    coeffs = get_data(cepstrum)

    # natural-log frame energy, one value per frame
    energy = Energy(stft; source=get_energy_source(audio_setup))
    log_energy = get_data(energy)

    # deltas on the full frame sequence (before VAD), appended as extra columns
    get_deltas(audio_setup) > 0 && (coeffs = add_deltas(coeffs, audio_setup))

    lin = AudioTools.LinSpec(
        stft,
        freqrange=get_freqrange(audio_setup)
    )

    # frames × descriptors, one column per type in `get_spectrals(audio_setup)`
    # `Sp` is the type Tuple{Centroid,...}: `fieldtypes` turns it into the tuple
    # (Centroid, ...); `map` over a tuple is compiled per descriptor type
    spectrals = fieldtypes(Sp)
    spectral_feats = isempty(spectrals) ?
        Matrix{T}(undef, size(coeffs, 1), 0) :
        hcat(map(s -> AudioTools.get_data(s(lin)), spectrals)...)

    keep = get_vad(audio_setup) ?
        vad_mask(log_energy, get_vad_db(audio_setup), get_min_frames(audio_setup)) :
        axes(coeffs, 1)

    # speech_coeffs = coeffs[keep, :]
    # speech_descr = spectral_feats[keep, :]   # frames × descriptors, same frames as the mfcc

    # ### pitch related ###
    # pitch = pitch_track(data, sr, audio_setup)
    # voiced = AudioTools.get_voiced(pitch)
    # f0 = AudioTools.get_f0(pitch)[voiced]
    # isempty(f0) && (f0 = zeros(T, 1))

    # # formants: median of each track over the frames where it was found (0 if never)
    # nformants = get_nformants(audio_setup)
    # fmt = if nformants == 0
    #     T[]
    # else
    #     fm = AudioTools.formants(data, pitch; nformants)
    #     map(1:nformants) do j
    #         v = filter(!isnan, view(fm, j, :))
    #         isempty(v) ? zero(T) : T(median(v))
    #     end
    # end

    # aggr_result = mapreduce(vcat, aggregations) do agg
    #     vcat(
    #         colagg(agg, speech_coeffs),
    #         colagg(agg, speech_descr),
    #         agg(f0)
    #     )
    # end

    # # voice quality: jitter, shimmer and hnr on the voiced part of the pitch track, cpp on
    # # the speech (VAD) frames of the stft
    # vq = get_voice_quality(audio_setup) ?
    #     T.(voice_quality(Vector{T}(data), pitch, view(AudioTools.get_spec(stft), keep, :))) :
    #     T[]

    # return vcat(aggr_result, fmt, vq)
end

# ---------------------------------------------------------------------------------------- #
#                                       check args                                         #
# ---------------------------------------------------------------------------------------- #
function check_args(audio::AudioFile, audio_setup::FeatureSetup)
    get_sr(audio) === get_sr(audio_setup) || throw(
        ArgumentError("audio and setup sr mismatch"))
end

# ---------------------------------------------------------------------------------------- #
#                                audio features extraction                                 #
# ---------------------------------------------------------------------------------------- #
function add_deltas(coeffs::AbstractMatrix{T}, f::FeatureSetup) where {T<:AbstractFloat}
    blocks = Matrix{T}[Matrix{T}(coeffs)]
    for _ in 1:f.deltas
        d = AudioTools.Delta(last(blocks); sr=f.sr, delta_length=f.delta_length)
        push!(blocks, Matrix{T}(AudioTools.get_data(d)))
    end
    return reduce(hcat, blocks)
end

# frames kept by the energy VAD: log energy within `vad_db` dB of the maximum
function vad_mask(
    log_e::Vector{T},
    vad_db::T,
    min_frames::Int
) where {T<:AbstractFloat}
    thr = maximum(log_e) - vad_db * log(10) / 10 # dB → natural log of power
    keep = log_e .≥ thr
    return count(keep) ≥ min_frames ? keep : trues(length(log_e))
end