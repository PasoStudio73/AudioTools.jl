using AudioTools
using JuliaPraat

using SoleDecisionTrees
using SignalEncodings

using LinearAlgebra
using Statistics
using Random
using CategoricalArrays
using DataFrames
using Serialization

include("../experiment_setup.jl")

# ---------------------------------------------------------------------------------------- #
#                            directories and file locations                                #
# ---------------------------------------------------------------------------------------- #
base_dir = joinpath(@__DIR__, "dataset")
model_dir = joinpath(@__DIR__, "models")

datasets = Dict(
    # "female" => ["Crema-D", "EmoDB", "Ravdess", "Tess"],
    # "male" => ["Crema-D", "EmoDB", "Ravdess", "Savee"]
    "female" => ["EmoDB", "Ravdess"],
    "male" => ["EmoDB", "Ravdess"]
)
classes = ["positive", "negative"]
gender = ["female", "male"]

# ---------------------------------------------------------------------------------------- #
#                                        setup                                             #
# ---------------------------------------------------------------------------------------- #
sr = 16000

setup = ExperimentSetup(sr; train_length=8)

rf_setup = RandomForestSetup(
    Classifier,
    Hellinger;
    # decision tree related
    max_depth=15,
    min_samples_leaf=1, # Breiman's default; 5 for a single tree
    min_samples_split=2, # chosen experimentally; 20 for a single tree
    min_purity_increase=0.01,
    # random forest related
    ntrees=60,
    bootstrap=0.7,
    max_features=Frac(0.5),
    balance_weights=SubSamples,
    seed=42,
    float_resolution=Float32
)

audio_setup = FeatureSetup(
    sr;
    vad=true,
    energy_source=RawEnergy, # RawEnergy, SpecEnergy
    # spectrogram
    use_spectrogram=false,
    winsize=1024,
    winstep=512,
    freqrange=(0,8000),
    nbands=26,
    spectrogram=AudioTools.Cochleagram, # AudioTools.MelSpec
    ncoeffs=13,
    cepstrum=AudioTools.Mfcc,
    deltas=0,
    # spectrals
    use_spectrals=false,
    spectrals=[
        AudioTools.BandwidthSpec,
        AudioTools.Centroid,
        AudioTools.Crest,
        AudioTools.Decrease,
        AudioTools.Entropy,
        AudioTools.Flatness,
        AudioTools.Flux,
        AudioTools.Kurtosis,
        AudioTools.Rolloff,
        AudioTools.Skewness,
        AudioTools.Slope,
        AudioTools.Spread,
        # AudioTools.Loudness
    ],
    # delta_spectrals=[AudioTools.Loudness], # descriptors of spectrals with deltas
    # spectral_deltas=2, # delta and delta-delta, over delta_length (default 9) frames
    # linear prediction
    use_lpc=false,
    lpc_order=14,
    lpc_method=:marple, # :autocorrelation :covariance, :burg, :marple
    lpc_cepstrum=true,
    lpcc_ncoeffs=18, # 1.5 × lpc_order; 0 for lpc_order
    lpc_deltas=0, # delta and delta-delta, over delta_length (default 9) frames
    # pitch
    use_pitch=true,
    pitch_algo=AudioTools.Ncf,
    pitchrange=(40, 450),
    nformants=3,
    # statistics
    use_statistics=true,
    jitter=:local,
    shimmer=:local,
    not_measured=-1.0,
    hnr_not_measured=-50.0,
    cpp_not_measured=0.0,
    period_range=(0.0,0.0),
    max_period_factor=1.3,
    max_amplitude_factor=1.6,
    min_pairs=3,
    min_correlation=0.45,
    lag_range=(0.8, 1.2),
    hnr_periods=4.5,
    cpp_kwargs=(;)
)

# spectrogram=[AudioTools.MelSpec, AudioTools.BarkSpec, AudioTools.ErbSpec]
# cepstrum=[AudioTools.Mfcc, AudioTools.Gtcc]
# spectrogram: `MelSpec`, `BarkSpec`, `ErbSpec`, `Cochleagram`
# cepstrum:   `Mfcc` (any spectrogram), `Gtcc` (only with `ErbSpec`)

# spectrals=[
#     AudioTools.BandwidthSpec, AudioTools.Centroid, AudioTools.Crest,
#     AudioTools.Decrease, AudioTools.Entropy, AudioTools.Flatness,
#     AudioTools.Flux, AudioTools.Kurtosis, AudioTools.Rolloff,
#     AudioTools.Skewness, AudioTools.Slope, AudioTools.Spread, AudioTools.Loudness
# ],

# pitch_algo: `Rapt`, `Yin`, `Ncf`, `Pef`, `SpecPeak`

aggregations = [median, minimum, maximum]

cepstrum_names = audio_setup.use_spectrogram ? get_cepstrum_names(audio_setup) : String[]
spectral_names = audio_setup.use_spectrals ? get_spectral_names(audio_setup) : String[]
lpc_names = audio_setup.use_lpc ? get_lpc_names(audio_setup) : String[]
pitch_names = audio_setup.use_pitch ? 
    vcat(
        [string(nameof(agg), "_", "f0") for agg in aggregations],
        [string(nameof(agg), "_", "strng") for agg in aggregations],
        get_formant_names(audio_setup),
    ) : String[]
statistics_names = audio_setup.use_statistics ? 
    get_voice_quality_names(audio_setup) : String[]

fnames = vcat([string(nameof(agg), "_", name) for agg in aggregations
    for name in vcat(cepstrum_names, spectral_names, lpc_names)], pitch_names,
    statistics_names)

# ---------------------------------------------------------------------------------------- #
#                                    praat features                                        #
# ---------------------------------------------------------------------------------------- #
# Every JuliaPraat analysis, appended after the AudioTools features when `use_praat` is
# true. Frame tracks are summarised with `aggregations` over their finite values, so
# unvoiced frames, missing formants and silent frames are left out; scalar measures are
# kept as they are. A value that stays undefined (no voiced frame, too few periods for
# jitter) becomes 0, so the forest never sees NaN or Inf.
use_praat = false

# Praat's advice for the formant ceiling: 5000 Hz for adult males, 5500 Hz for females
formant_ceiling = Dict("female" => 5500.0, "male" => 5000.0)

function push_feat!(names::Vector{String}, vals::Vector{Float64}, name::String, v::Real)
    push!(names, name)
    push!(vals, Float64(v))
end

function push_agg!(
    names::Vector{String},
    vals::Vector{Float64},
    name::String,
    v::AbstractVector{<:Real},
    aggregations::Vector{<:Function}
)
    finite = filter(isfinite, v)
    for agg in aggregations
        push_feat!(names, vals, string(nameof(agg), "_", name),
            isempty(finite) ? NaN : agg(finite))
    end
end

# power to dB; zero power (digital silence) is undefined rather than -Inf
@inline praat_db(p::Real) = p > 0 ? 10log10(p) : NaN

function praat_features(
    x::Vector{Float64},
    sr::Int;
    pitchrange::Tuple{<:Real,<:Real},
    maximum_formant::Float64,
    aggregations::Vector{<:Function}
)
    names = String[]
    vals = Float64[]
    pmin, pmax = pitchrange
    duration = length(x) / sr

    # pitch: autocorrelation, subharmonic summation and SPINET (SPINET has no pitch floor;
    # cross-correlation is the one inside the voice report below)
    p_ac = to_pitch(
        x, sr;
        method=:cc,
        time_step=0.0,
        pitch_floor=pmin,
        pitch_ceiling=pmax,
        max_candidates=30,
        very_accurate=false,
        silence_threshold=0.03,
        voicing_threshold=0.45,
        octave_cost=0.01,
        octave_jump_cost=0.35,
        voiced_unvoiced_cost=0.14
    )
    for (algo, p) in (
        # ("ac", p_ac),
        ("shs", to_pitch_shs(x, sr; pitch_floor=pmin, pitch_ceiling=pmax)),
        ("spinet", to_pitch_spinet(x, sr; pitch_ceiling=pmax))
    )
        f0 = pitch_values(p)
        push_agg!(names, vals, "praat_f0_$algo", f0, aggregations)
    end
    push_agg!(names, vals, "praat_f0_strength_ac",
        p_ac.strength[.!isnan.(pitch_values(p_ac))], aggregations)

    # voice report: cc pitch, glottal pulses, jitter, shimmer, voice breaks, HNR
    # r = voice_report(x, sr; pitch_floor=pmin, pitch_ceiling=pmax, pitch_method=:cc)
    # push_agg!(names, vals, "praat_f0_cc", pitch_values(r.pitch), aggregations)
    # push_feat!(names, vals, "praat_f0_cc_std", r.stdev_pitch)
    # for f in fieldnames(Jitter)
    #     push_feat!(names, vals, "praat_jitter_" * rstrip(string(f), '_'),
    #         getfield(r.jitter, f))
    # end
    # for f in fieldnames(Shimmer)
    #     push_feat!(names, vals, "praat_shimmer_" * rstrip(string(f), '_'),
    #         getfield(r.shimmer, f))
    # end
    # push_feat!(names, vals, "praat_voice_breaks_per_s", r.voice_breaks.count / duration)
    # push_feat!(names, vals, "praat_voice_breaks_degree", r.voice_breaks.degree)
    # push_feat!(names, vals, "praat_pulses_per_s", r.number_of_pulses / duration)
    # push_feat!(names, vals, "praat_unvoiced_frac", r.fraction_unvoiced_frames)
    # push_feat!(names, vals, "praat_mean_autocorrelation", r.mean_autocorrelation)
    # push_feat!(names, vals, "praat_mean_nhr", r.mean_nhr)
    # push_feat!(names, vals, "praat_mean_hnr", r.mean_hnr)

    # formants and their bandwidths (Burg)
    # fo = to_formant_burg(x, sr; maximum_formant)
    # for k in 1:fo.max_formants
    #     push_agg!(names, vals, "praat_F$k", formant_values(fo, k), aggregations)
    #     push_agg!(names, vals, "praat_B$k", bandwidth_values(fo, k), aggregations)
    # end

    # intensity
    # it = to_intensity(x, sr; pitch_floor=pmin)
    # push_agg!(names, vals, "praat_intensity", it.value, aggregations)
    # push_feat!(names, vals, "praat_intensity_mean", mean_intensity(it))

    # harmonicity: cc track over sounding frames (-200 dB marks silence), ac mean, GNE
    # h = to_harmonicity(x, sr; pitch_floor=pmin)
    # push_agg!(names, vals, "praat_hnr_cc", h.value[h.value .> -200], aggregations)
    # push_feat!(names, vals, "praat_hnr_cc_std", stdev_harmonicity(h))
    # push_feat!(names, vals, "praat_hnr_ac_mean",
    #     mean_harmonicity(to_harmonicity(x, sr; method=:ac, pitch_floor=pmin)))
    # push_feat!(names, vals, "praat_gne", to_harmonicity_gne(x, sr).value)

    # spectrum of the whole signal: moments and tilt
    # s = to_spectrum(x, sr)
    # push_feat!(names, vals, "praat_spec_cog", centre_of_gravity(s))
    # push_feat!(names, vals, "praat_spec_std", spectral_standard_deviation(s))
    # push_feat!(names, vals, "praat_spec_skewness", spectral_skewness(s))
    # push_feat!(names, vals, "praat_spec_kurtosis", spectral_kurtosis(s))
    # push_feat!(names, vals, "praat_tilt_0_500_4000", band_energy_difference(s, 0, 500, 500, 4000))
    # push_feat!(names, vals, "praat_alpha_ratio", band_energy_difference(s, 50, 1000, 1000, 5000))

    # long-term average spectrum: 1-kHz bands, and the Hammarberg index from 100-Hz bands
    # l = to_ltas(x, sr; bandwidth=1000.0)
    # for (f, v) in zip(l.frequency, l.value)
    #     push_feat!(names, vals, "praat_ltas_$(round(Int, f))Hz", v)
    # end
    # l100 = to_ltas(x, sr; bandwidth=100.0)
    # push_feat!(names, vals, "praat_hammarberg",
    #     maximum(l100.value[l100.frequency .< 2000]) -
    #     maximum(l100.value[2000 .<= l100.frequency .< 5000]))

    # spectrogram: power per 1-kHz band per frame, in dB
    # sg = to_spectrogram(x, sr)
    # for b in 0:floor(Int, sg.fmax / 1000) - 1
    #     rows = b * 1000 .<= sg.frequency .< (b + 1) * 1000
    #     push_agg!(names, vals, "praat_spgram_$(b)_$(b + 1)kHz",
    #         praat_db.(vec(sum(sg.value[rows, :]; dims=1))), aggregations)
    # end

    # mel and Bark filter banks, in dB per filter
    # for (bank, fb) in (("mel", to_mel_spectrogram(x, sr)), ("bark", to_bark_spectrogram(x, sr)))
    #     for i in axes(fb.value, 1)
    #         push_agg!(names, vals, "praat_$(bank)_$i", praat_db.(fb.value[i, :]), aggregations)
    #     end
    # end

    # MFCC: c0 and 12 coefficients
    # m = to_mfcc(x, sr)
    # push_agg!(names, vals, "praat_mfcc_0", m.c0, aggregations)
    # for i in axes(m.coefficients, 1)
    #     push_agg!(names, vals, "praat_mfcc_$i", m.coefficients[i, :], aggregations)
    # end

    # LPC (autocorrelation, order 16): a silent frame may have fewer coefficients
    # lp = to_lpc(x, sr)
    # for k in 1:lp.max_coefficients
    #     push_agg!(names, vals, "praat_lpc_$k",
    #         [length(c) >= k ? c[k] : NaN for c in lp.coefficients], aggregations)
    # end
    # push_agg!(names, vals, "praat_lpc_gain_db", praat_db.(lp.gain), aggregations)

    # cochleagram and excitation pattern, averaged into 1-Bark bands below Nyquist
    # nbark = floor(Int, hertz_to_bark(sr / 2))
    # c = to_cochleagram(x, sr)
    # e = to_excitation(x, sr)
    # for j in 1:nbark
    #     push_agg!(names, vals, "praat_cochlea_bark$j",
    #         vec(mean(c.value[j - 1 .<= c.bark .< j, :]; dims=1)), aggregations)
    # end
    # for j in 1:nbark
    #     push_feat!(names, vals, "praat_excitation_bark$j",
    #         mean(e.value[j - 1 .<= e.bark .< j]))
    # end
    # push_feat!(names, vals, "praat_loudness", loudness(e))

    replace!(v -> isfinite(v) ? v : 0.0, vals)
    return names, vals
end

# the names depend only on sr and the aggregations: take them from a 1 s test tone
praat_names = if use_praat
    t = (0:sr - 1) ./ sr
    first(praat_features(0.5 .* sin.(2π * 150 .* t), sr;
        audio_setup.pitchrange, maximum_formant=5500.0, aggregations))
else
    String[]
end

fnames = vcat(fnames, praat_names)

# ---------------------------------------------------------------------------------------- #
#                                     speakers collect                                     #
# ---------------------------------------------------------------------------------------- #
# .wav files directly inside `dir`
@inline list_wavs(dir::String) = filter!(f -> endswith(lowercase(f), ".wav"), readdir(dir))

function load_wavs(dir::String, class::String)
    X = String[]
    y = String[]

    f = list_wavs(dir)

    for i in eachindex(f)
        push!(X, joinpath(dir, f[i]))
        push!(y, class)
    end

    return X, y
end

# ---------------------------------------------------------------------------------------- #
#                                 speakers acquisition                                     #
# ---------------------------------------------------------------------------------------- #
function speech_acquisition(
    X_path::String,
    audio_setup::FeatureSetup{T},
    aggregations::Vector{F};
    praat::Bool=false,
    maximum_formant::Float64=5500.0
) where {T<:AbstractFloat,F<:Function}
    audio = AudioTools.AudioFile(
        X_path;
        audio_setup.sr,
        resolution=T,
        norm=true
    )

    feats = spectral_features(audio, audio_setup, aggregations)
    praat || return feats

    _, praat_vals = praat_features(
        Float64.(AudioTools.get_data(audio)),
        audio_setup.sr;
        audio_setup.pitchrange,
        maximum_formant,
        aggregations
    )
    return vcat(feats, T.(praat_vals))
end

function speech_acquisition(
    X_path::Vector{String},
    audio_setup::FeatureSetup{T},
    aggregations::Vector{F},
    fnames::Vector{String};
    praat::Bool=false,
    maximum_formant::Float64=5500.0
) where {T<:AbstractFloat,F<:Function}
    n = length(X_path)
    nfnames = length(fnames)

    Xaudio = Matrix{T}(undef, n, nfnames)

    nb = BLAS.get_num_threads()
    BLAS.set_num_threads(1)
    Threads.@threads for i in 1:n
        Xaudio[i, :] = speech_acquisition(X_path[i], audio_setup, aggregations;
            praat, maximum_formant)
    end
    BLAS.set_num_threads(nb)

    return Xaudio
end

# ---------------------------------------------------------------------------------------- #
#                                        results                                           #
# ---------------------------------------------------------------------------------------- #
function print_results(gender, target, positive, classes, file, train_idxs, test_idxs,
    ytrain, ytest, ypred)
    accuracy = mean(ypred .== ytest)
    # recall of each class: the share of its test segments that were classified correctly
    recalls = [mean(ypred[ytest .== c] .== c) for c in classes]
    # mean of the recalls: unlike accuracy, not inflated by the larger class
    balanced_accuracy = mean(recalls)
    # precision of the positive class: of the segments predicted positive, the share that
    # really are; 1 - precision is the false positive rate among the firings
    fired = ypred .== positive
    precision = any(fired) ? mean(ytest[fired] .== positive) : NaN

    println("\n==== $gender, $target ====")
    println("train: $(length(ytrain)) segments, $(length(unique(file[train_idxs]))) ",
        "speakers; test: $(length(ytest)) segments, ",
        "$(length(unique(file[test_idxs]))) speakers")
    println("accuracy:          ", round(accuracy; digits=4))
    println("balanced accuracy: ", round(balanced_accuracy; digits=4))
    for (c, r) in zip(classes, recalls)
        println("  recall ", rpad(c, 8), round(r; digits=4))
    end
    println("precision $positive:  ", round(precision; digits=4),
        " ($(count(fired)) segments predicted $positive)")

    # rows: true class, columns: predicted class
    confusion = [count((ytest .== t) .& (ypred .== p)) for t in classes, p in classes]
    println("\nconfusion matrix (rows = true, columns = predicted)")
    println(rpad("", 10), join(rpad.(classes, 10)))
    for (i, t) in enumerate(classes)
        println(rpad(t, 10), join(rpad.(string.(confusion[i, :]), 10)))
    end
end

# ---------------------------------------------------------------------------------------- #
#                                          main                                            #
# ---------------------------------------------------------------------------------------- #
# for g in gender
g = "female"
    accuracy_cv = Float64[]
    # for d in datasets[g]
    d = datasets[g][1]
        X_train = String[]
        y_train = String[]
        X_test = String[]
        y_test = String[]

        train_ds = datasets[g][datasets[g] .!= d]
        test_ds = d
        
        for c in classes
            dir = joinpath(base_dir, d, c, g)
            X, y = load_wavs(dir, c)
            push!(X_test, X...)
            push!(y_test, y...)

            for td in train_ds
                dir = joinpath(base_dir, td, c, g)
                X, y = load_wavs(dir, c)
                push!(X_train, X...)
                push!(y_train, y...)
            end
        end
        praat_kw = (praat=use_praat, maximum_formant=formant_ceiling[g])
        X_train_audio = speech_acquisition(X_train, audio_setup, aggregations, fnames;
            praat_kw...)
        X_test_audio = speech_acquisition(X_test, audio_setup, aggregations, fnames;
            praat_kw...)

        sdt = SoleRandomForest(rf_setup, X_train_audio, y_train; featurenames=fnames)
        y_pred = sdt.classlabels[apply(sdt, X_test_audio)]
        push!(accuracy_cv, mean(y_pred .== y_test))
    # end
    # @show mean(accuracy_cv)
# end