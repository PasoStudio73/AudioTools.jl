# ---------------------------------------------------------------------------------------- #
#                                audio features extraction                                 #
# ---------------------------------------------------------------------------------------- #
function spectral_features(
    audio::AudioFile{T},
    audio_setup::FeatureSetup{T,S,Sc,N,Dm,W,C,R,D,E,Sp},
    aggregations::Vector{<:Function}=[median, maximum, minimum]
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

    data, sr = get_data(audio), get_sr(audio)
    winsize, winstep = get_winsize(audio_setup), get_winstep(audio_setup)

    stft = Stft(
        data, sr;
        winsize,
        winstep,
        nfft=get_nfft(audio_setup)
    )

    # natural-log frame energy
    log_energy = get_data(Energy(stft; source=get_energy_source(audio_setup)))

    keep = get_vad(audio_setup) ?
        vad_mask(log_energy, get_vad_db(audio_setup), get_min_frames(audio_setup)) :
        axes(get_spec(stft), 1)

    # rebuild stft after vad
    stft_spec = get_spec(stft)[keep, :]
    stft = Stft(stft_spec, stft.freq, stft.frames, stft.setup)

    speech_coeffs = if audio_setup.use_spectrogram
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

        # deltas on the full frame sequence, appended as extra columns
        get_deltas(audio_setup) > 0 && (coeffs = add_deltas(coeffs, audio_setup))

        coeffs
    else
        Matrix{T}(undef, size(stft_spec, 1), 0)
    end

    speech_descr = if audio_setup.use_spectrals
        lin = AudioTools.LinSpec(stft, freqrange=get_freqrange(audio_setup))

        # frames × descriptors, one column per type in `get_spectrals(audio_setup)`
        # `Sp` is the type Tuple{Centroid,...}: `fieldtypes` turns it into the tuple
        # (Centroid, ...); `map` over a tuple is compiled per descriptor type
        spectrals = fieldtypes(Sp)
        spectral_feats = isempty(spectrals) ?
            Matrix{T}(undef, size(stft_spec, 1), 0) :
            hcat(map(s -> AudioTools.get_data(s(lin)), spectrals)...)
    else
        Matrix{T}(undef, size(stft_spec, 1), 0)
    end
    
    speech_prosodic = if audio_setup.use_prosodic
        pitch = PitchTrack(
            data, sr,
            get_pitch_algo(audio_setup);
            winsize,
            winstep,
            pitchrange=get_pitchrange(audio_setup),
            get_pitch_kwargs(audio_setup)...
        )
        voiced = get_voiced(pitch)
        f0 = get_f0(pitch)[voiced]
        isempty(f0) && (f0 = zeros(T, 1))

        f0_aggr = mapreduce(vcat, aggregations) do agg
            agg(f0)
        end

        # formants: median of each track over the frames where it was found (0 if never)
        nformants = get_nformants(audio_setup)
        fmt = if nformants == 0
            T[]
        else
            fm = formants(data, pitch; nformants)
            map(1:nformants) do j
                v = filter(!isnan, view(fm, j, :))
                isempty(v) ? zero(T) : T(median(v))
            end
        end

        # voice quality: jitter, shimmer and hnr on the voiced part of the pitch track,
        # cpp on the speech (VAD) frames of the stft
        vq = voice_quality(data, pitch, get_spec(stft))

        vcat(f0_aggr, fmt, vq)
    else
        T[]
    end

    feat_aggr = mapreduce(vcat, aggregations) do agg
        vcat(
            colagg(agg, speech_coeffs),
            colagg(agg, speech_descr)
        )
    end

    return vcat(feat_aggr, speech_prosodic)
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
# column-wise aggregation; a matrix with no columns (e.g. no spectrals selected) gives no
# values, since `median(A; dims=1)` throws on zero columns
@inline colagg(agg::Function, A::AbstractMatrix{T}) where {T<:AbstractFloat} =
    size(A, 2) == 0 ? T[] : vec(agg(A; dims=1))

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