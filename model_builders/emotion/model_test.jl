using AudioTools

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
    "female" => ["Crema-D", "EmoDB", "Ravdess", "Tess"],
    "male" => ["Crema-D", "EmoDB", "Ravdess", "Savee"]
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
    spectrogram=AudioTools.MelSpec,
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
        AudioTools.Spread
    ],
    # prosodic
    use_prosodic=true,
    pitch_algo=AudioTools.Rapt,
    pitchrange=(40, 450),
    nformants=3
)

# spectrogram=[AudioTools.MelSpec, AudioTools.BarkSpec, AudioTools.ErbSpec]
# cepstrum=[AudioTools.Mfcc, AudioTools.Gtcc]
# spectrogram: `MelSpec`, `BarkSpec`, `ErbSpec`
# cepstrum:   `Mfcc` (any spectrogram), `Gtcc` (only with `ErbSpec`)

# spectrals=[
#     AudioTools.BandwidthSpec, AudioTools.Centroid, AudioTools.Crest,
#     AudioTools.Decrease, AudioTools.Entropy, AudioTools.Flatness,
#     AudioTools.Flux, AudioTools.Kurtosis, AudioTools.Rolloff,
#     AudioTools.Skewness, AudioTools.Slope, AudioTools.Spread
# ],

# pitch_algo: `Rapt`, `Pyin`, `Yin`, `Ncf`, `Hps`, `Lhs`, `Pef`, `SpecPeak`

aggregations = [median, minimum, maximum]

cepstrum_names = audio_setup.use_spectrogram ? get_cepstrum_names(audio_setup) : String[]
spectral_names = audio_setup.use_spectrals ? get_spectral_names(audio_setup) : String[]
prosodic_names = audio_setup.use_prosodic ? 
    vcat(
        [string(nameof(agg), "_", "f0") for agg in aggregations],
        get_formant_names(audio_setup),
        get_voice_quality_names(audio_setup)
    ) : String[]

fnames = vcat([string(nameof(agg), "_", name) for agg in aggregations
    for name in vcat(cepstrum_names, spectral_names)], prosodic_names)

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
    aggregations::Vector{F}
) where {T<:AbstractFloat,F<:Function}
    audio = AudioTools.AudioFile(
        X_path;
        audio_setup.sr,
        resolution=T,
        norm=true
    )

    return spectral_features(audio, audio_setup, aggregations)
end

function speech_acquisition(
    X_path::Vector{String},
    audio_setup::FeatureSetup{T},
    aggregations::Vector{F},
    fnames::Vector{String}
) where {T<:AbstractFloat,F<:Function}
    n = length(X_path)
    nfnames = length(fnames)

    Xaudio = Matrix{T}(undef, n, nfnames)

    nb = BLAS.get_num_threads()
    BLAS.set_num_threads(1)
    Threads.@threads for i in 1:n
        Xaudio[i, :] = speech_acquisition(X_path[i], audio_setup, aggregations)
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
for g in gender
    accuracy_cv = Float64[]
    for d in datasets[g]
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
        X_train_audio = speech_acquisition(X_train, audio_setup, aggregations, fnames)
        X_test_audio = speech_acquisition(X_test, audio_setup, aggregations, fnames)

        sdt = SoleRandomForest(rf_setup, X_train_audio, y_train; featurenames=fnames)
        y_pred = sdt.classlabels[apply(sdt, X_test_audio)]
        push!(accuracy_cv, mean(y_pred .== y_test))
    end
    @show mean(accuracy_cv)
end