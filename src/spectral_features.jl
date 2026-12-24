# ---------------------------------------------------------------------------------------- #
#                                audio features extraction                                 #
# ---------------------------------------------------------------------------------------- #
function spectral_features(
    audio::AudioFile{T},
    audiosetup::FeatureSetup{T,S,Sc,N,Dm,W,C,R,D,E,Sp},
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
    check_args(audio, audiosetup)

    data, sr = get_data(audio), get_sr(audio)
    winsize, winstep = get_winsize(audiosetup), get_winstep(audiosetup)

    stft = Stft(
        data, sr;
        winsize,
        winstep,
        nfft=get_nfft(audiosetup)
    )

    # natural-log frame energy
    log_energy = get_data(Energy(stft; source=get_energy_source(audiosetup)))

    keep = get_vad(audiosetup) ?
        vad_mask(log_energy, get_vad_db(audiosetup), get_min_frames(audiosetup)) :
        axes(get_spec(stft), 1)

    # rebuild stft after vad
    stft_spec = get_spec(stft)[keep, :]
    stft = Stft(stft_spec, stft.freq, stft.frames, stft.setup)

    speech_coeffs = if audiosetup.use_spectrogram
        # band spectrogram (MelSpec, BarkSpec or ErbSpec)
        bands = get_spectrogram(audiosetup)(stft; fbank_kwargs(audiosetup)...)

        # cepstrum (Mfcc or Gtcc)
        cepstrum = get_cepstrum(audiosetup)(
            bands;
            ncoeffs=get_ncoeffs(audiosetup),
            rect=get_rect(audiosetup),
            dither=get_dither(audiosetup),
            dct=get_dct(audiosetup),
            lifter=get_lifter(audiosetup),
            lifter_offset=get_lifter_offset(audiosetup),
            first=get_first(audiosetup),
            top_db=get_top_db(audiosetup)
        )
        coeffs = get_data(cepstrum)

        # deltas on the full frame sequence, appended as extra columns
        get_deltas(audiosetup) > 0 && (coeffs = add_deltas(coeffs, audiosetup))

        coeffs
    else
        Matrix{T}(undef, size(stft_spec, 1), 0)
    end

    speech_descr = if audiosetup.use_spectrals
        lin = AudioTools.LinSpec(stft, freqrange=get_freqrange(audiosetup))

        # frames × descriptors, one column per type in `get_spectrals(audiosetup)`
        # `Sp` is the type Tuple{Centroid,...}: `fieldtypes` turns it into the tuple
        # (Centroid, ...); `map` over a tuple is compiled per descriptor type
        spectrals = fieldtypes(Sp)
        spectral_feats = isempty(spectrals) ?
            Matrix{T}(undef, size(stft_spec, 1), 0) :
            hcat(map(s -> AudioTools.get_data(s(lin)), spectrals)...)
        # deltas of the chosen descriptors over the frames kept by the VAD (as the
        # cepstrum deltas), appended as one block per delta order
        dsp = get_delta_spectrals(audiosetup)
        if !isempty(dsp) && get_spectral_deltas(audiosetup) > 0
            cols = [findfirst(==(s), spectrals) for s in dsp]
            d = add_deltas(spectral_feats[:, cols], audiosetup,
                get_spectral_deltas(audiosetup))
            spectral_feats = hcat(spectral_feats, d[:, length(cols)+1:end])
        end
        spectral_feats
    else
        Matrix{T}(undef, size(stft_spec, 1), 0)
    end

    speech_lpc = if audiosetup.use_lpc
        # linear-prediction coefficients of the STFT frames (same starts, so the same
        # VAD selection), pre-emphasised by the setup's `preemph`: frames × order
        frames = Frames(data, sr; winsize, winstep, preemph=get_preemph(audiosetup))
        lpc = Lpc(frames; order=get_lpc_order(audiosetup),
            method=get_lpc_method(audiosetup))
        # or their cepstrum
        coeffs = get_lpc_cepstrum(audiosetup) ?
            lpcc(lpc; ncoeffs=get_lpcc_ncoeffs(audiosetup)) : get_data(lpc)
        # deltas on the full frame sequence, before the VAD selection
        get_lpc_deltas(audiosetup) > 0 &&
            (coeffs = add_deltas(coeffs, audiosetup, get_lpc_deltas(audiosetup)))
        Matrix{T}(coeffs[keep, :])
    else
        Matrix{T}(undef, size(stft_spec, 1), 0)
    end

    pitch = if (audiosetup.use_pitch || audiosetup.use_statistics)
        Pitch(
            data, sr,
            get_pitch_algo(audiosetup);
            winsize,
            winstep,
            pitchrange=get_pitchrange(audiosetup),
            get_pitch_kwargs(audiosetup)...
        )
    end

    speech_pitch = if audiosetup.use_pitch
        voiced = get_voiced(pitch)
        f0 = get_f0(pitch)[voiced]
        strength = get_voicing(pitch)[voiced]
        # no voiced frame: aggregate two zeros for both, so that every aggregation (std
        # included, NaN on a single value) gives 0
        if isempty(f0)
            f0 = zeros(T, 2)
            strength = zeros(T, 2)
        end

        f0_aggr = mapreduce(vcat, aggregations) do agg
            agg(f0)
        end
        strength_aggr = mapreduce(vcat, aggregations) do agg
            agg(strength)
        end

        # formants: median of each track over the frames where it was found (0 if never)
        nformants = get_nformants(audiosetup)
        fmt = if nformants == 0
            T[]
        else
            fm = formants(data, pitch; nformants)
            map(1:nformants) do j
                v = filter(!isnan, view(fm, j, :))
                isempty(v) ? zero(T) : T(median(v))
            end
        end
        vcat(f0_aggr, strength_aggr, fmt)
    else
        T[]
    end
    
    # ORIGINALE
    # speech_statistics = if audiosetup.use_statistics
    #     # voice quality: jitter, shimmer and hnr on the voiced part of the pitch track,
    #     # cpp on the speech (VAD) frames of the stft
    #     # vq = voice_quality(data, pitch, get_spec(stft))
    #     jkinds, skinds = _kinds(get_jitter(audiosetup)), _kinds(get_shimmer(audiosetup))
    #     marks = period_marks(
    #         data,
    #         pitch;
    #         min_correlation=get_min_correlation(audiosetup),
    #         lag_range=get_lag_range(audiosetup)
    #     )
    #     period_range = get_period_range(audiosetup)
    #     all(iszero.(period_range)) && (period_range = track_period_range(pitch))

    #     vq = Float64[]
    #     max_period_factor = get_max_period_factor(audiosetup)
    #     min_pairs = get_min_pairs(audiosetup)
    #     not_measured = get_not_measured(audiosetup)
    #     for k in jkinds
    #         v = AudioTools.jitter(
    #             marks;
    #             kind=k,
    #             period_range,
    #             max_period_factor,
    #             min_pairs
    #         )
    #         push!(vq, _med_iqr(v, not_measured, not_measured)...)
    #     end

    #     for k in skinds
    #         v = AudioTools.shimmer(
    #             marks;
    #             kind=k,
    #             period_range,
    #             max_period_factor,
    #             max_amplitude_factor=get_max_amplitude_factor(audiosetup),
    #             min_pairs
    #         )
    #         push!(vq, _med_iqr(v, not_measured, not_measured)...)
    #     end

    #     # h = filter(isfinite, hnr(data, pitch; periods=get_hnr_periods(audiosetup)))
    #     # push!(vq, _med_iqr(h, get_hnr_not_measured(audiosetup), not_measured)...)

    #     # stft_spec = get_spec(stft)
    #     # cpp_kwargs = get_cpp_kwargs(audiosetup)
    #     # c = cpp(stft_spec, pitch.setup.sr; pitchrange=pitch.setup.pitchrange, cpp_kwargs...)
    #     # push!(vq, _med_iqr(c, get_cpp_not_measured(audiosetup), not_measured)...)

    #     vq
    # else
    #     T[]
    # end

    speech_statistics = if audiosetup.use_statistics
        # voice quality: jitter, shimmer and hnr on the voiced part of the pitch track,
        # cpp on the speech (VAD) frames of the stft
        # vq = voice_quality(data, pitch, get_spec(stft))
        # Praat's own pitch track (PraatAc, Praat's defaults, over the setup's pitch range;
        # the voice report uses 40-450 Hz), independent of the pitch algorithm of the
        # features: it gives the glottal pulses (and the voice report)
        praat_pitch = Pitch(data, sr, PraatAc; pitchrange=get_pitchrange(audiosetup))

        # Praat's jitter and shimmer: one value per kind over the whole file, on Praat's
        # glottal pulses (computed once); NaN (too few periods) becomes `not_measured`
        jkinds, skinds = _kinds(get_jitter(audiosetup)), _kinds(get_shimmer(audiosetup))
        pulses = praat_pulses(data, praat_pitch)
        period_range = get_period_range(audiosetup)
        all(iszero.(period_range)) && (period_range = praat_period_range(praat_pitch))

        vq = Float64[]
        max_period_factor = get_max_period_factor(audiosetup)
        not_measured = Float64(get_not_measured(audiosetup))
        measured(v) = isnan(v) ? not_measured : v
        for k in jkinds
            v = jitter_praat(pulses; kind=k, period_range, max_period_factor)
            push!(vq, measured(v))
        end

        for k in skinds
            v = shimmer_praat(
                data,
                sr,
                pulses;
                kind=k,
                period_range,
                max_period_factor,
                max_amplitude_factor=get_max_amplitude_factor(audiosetup)
            )
            push!(vq, measured(v))
        end

        # Praat's voice breaks: their number and degree (fraction of the file's duration)
        # vb = breaks_praat(pulses, length(data) / sr;
        #     pitch_floor=praat_pitch.setup.pitchrange[1])
        # push!(vq, vb.count, measured(vb.degree))

        # Praat's harmonicity (cc, as its voice report), with the floor of Praat's pitch
        # track: mean and standard deviation (Praat's Get mean / Get standard deviation)
        # of the HNR over the sounding frames (not -200 dB); a file shorter than the
        # analysis window (2 / floor s) is not measured
        floor = Float64(praat_pitch.setup.pitchrange[1])
        duration = length(data) / sr
        h = duration ≥ 2 / floor ?
            filter(!=(-200.0), harmonicity_praat(data, praat_pitch).hnr) : Float64[]
        push!(vq, isempty(h) ? Float64(get_hnr_not_measured(audiosetup)) : mean(h))
        push!(vq, length(h) < 2 ? not_measured : std(h))

        # Praat's long-term average spectrum of the file (100 Hz bands), in dB:
        # - its slope (energy of 1-4 kHz over 0-1 kHz) and the Hammarberg index (peak of
        #   0-2 kHz minus peak of 2-5 kHz);
        # - eGeMAPS' alpha ratio (summed energy of 50-1000 Hz over 1-5 kHz) and its
        #   regression slopes of 0-500 and 500-1500 Hz (dB/kHz);
        # - the band profile: the mean level of each octave band over the mean level of
        #   0-8 kHz.
        # A silent file, one too short for the bands, or a band above the Nyquist
        # frequency is not measured
        l = length(data) > sr / 100 ? ltas_praat(data, sr) : nothing
        if !isnothing(l) && maximum(l.ltas) > -299
            push!(vq, measured(ltas_slope_praat(l)))
            push!(vq, measured(ltas_max_praat(l, 0, 2000) - ltas_max_praat(l, 2000, 5000)))
            push!(vq, measured(10log10(950 / 4000) - ltas_slope_praat(l, 50, 1000, 1000,
                5000)))
            push!(vq, measured(ltas_regression_slope_praat(l, 0, 500)))
            push!(vq, measured(ltas_regression_slope_praat(l, 500, 1500)))
            ref = ltas_mean_praat(l, 0, 8000)
            for (lo, hi) in LTAS_BANDS
                hi ≤ l.fmax ? push!(vq, measured(ltas_mean_praat(l, lo, hi) - ref)) :
                    push!(vq, not_measured)
            end
        else
            append!(vq, fill(not_measured, 5 + length(LTAS_BANDS)))
        end

        # Praat's glottal-to-noise excitation ratio of the file (default bands, 500-4500
        # Hz); a silent file, or one shorter than two LPC windows (60 ms, with a margin
        # for the resampling to 10 kHz), is not measured
        # g = length(data) ≥ 0.061 * sr && any(!iszero, data) ? gne_praat(data, sr).gne : NaN
        # push!(vq, measured(g))

        # Praat's voice report on its pitch track: the fraction of locally unvoiced
        # frames, and the mean pitch strength of the voiced frames as an autocorrelation
        # and a noise-to-harmonics ratio; NaN (no voiced frame) becomes `not_measured`
        # vr = voice_report_praat(data, praat_pitch)
        # push!(vq, measured(vr.fraction_unvoiced))
        # push!(vq, measured(vr.mean_autocorrelation))
        # push!(vq, measured(vr.mean_nhr))

        # h = filter(isfinite, hnr(data, pitch; periods=get_hnr_periods(audiosetup)))
        # push!(vq, _med_iqr(h, get_hnr_not_measured(audiosetup), not_measured)...)

        # stft_spec = get_spec(stft)
        # cpp_kwargs = get_cpp_kwargs(audiosetup)
        # c = cpp(stft_spec, pitch.setup.sr; pitchrange=pitch.setup.pitchrange, cpp_kwargs...)
        # push!(vq, _med_iqr(c, get_cpp_not_measured(audiosetup), not_measured)...)

        vq
    else
        T[]
    end

    feat_aggr = mapreduce(vcat, aggregations) do agg
        vcat(
            colagg(agg, speech_coeffs),
            colagg(agg, speech_descr),
            colagg(agg, speech_lpc)
        )
    end

    return vcat(feat_aggr, speech_pitch, speech_statistics)
end

# ---------------------------------------------------------------------------------------- #
#                                       check args                                         #
# ---------------------------------------------------------------------------------------- #
function check_args(audio::AudioFile, audiosetup::FeatureSetup)
    get_sr(audio) === get_sr(audiosetup) || throw(
        ArgumentError("audio and setup sr mismatch"))
end

# ---------------------------------------------------------------------------------------- #
#                                audio features extraction                                 #
# ---------------------------------------------------------------------------------------- #
# column-wise aggregation; a matrix with no columns (e.g. no spectrals selected) gives no
# values, since `median(A; dims=1)` throws on zero columns
@inline colagg(agg::Function, A::AbstractMatrix{T}) where {T<:AbstractFloat} =
    size(A, 2) == 0 ? T[] : vec(agg(A; dims=1))

function add_deltas(
    coeffs::AbstractMatrix{T},
    f::FeatureSetup,
    order::Int=f.deltas
) where {T<:AbstractFloat}
    blocks = Matrix{T}[Matrix{T}(coeffs)]
    for _ in 1:order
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