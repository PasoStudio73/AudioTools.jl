using AudioTools
using AudioTools: get_cepstrum_names, get_formant_names, get_spectral_names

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

# ---------------------------------------------------------------------------------------- #
#                                        setup                                             #
# ---------------------------------------------------------------------------------------- #
sr = 16000

setup = ExperimentSetup(sr; train_length=8)

rf_setup = RandomForestSetup(
    Classifier;
    # decision tree related
    max_depth=7,
    min_samples_leaf=1, # Breiman's default; 5 for a single tree
    min_samples_split=1, # chosen experimentally; 20 for a single tree
    min_purity_increase=0.01,
    # random forest related
    ntrees=40,
    bootstrap=0.7,
    max_features=Frac(0.5),
    balance_weights=Classes,
    seed=42,
    float_resolution=Float32
)

audio_setup = FeatureSetup(
    sr;
    winsize=1024,
    winstep=512,
    freqrange=(0,4000),
    nbands=26,
    spectrogram=AudioTools.MelSpec,
    ncoeffs=20,
    cepstrum=AudioTools.Mfcc,
    preemph=0.97,
    deltas=0,
    spectrals=[AudioTools.Crest, AudioTools.Flux],
    vad=true,
    pitch_algo=AudioTools.Rapt,
    pitchrange=(40, 450),
    nformants=3
)

# spectrogram=[AudioTools.MelSpec, AudioTools.BarkSpec, AudioTools.ErbSpec]
# cepstrum=[AudioTools.Mfcc, AudioTools.Gtcc]

# spectrals=[
    # AudioTools.Bandwidth, AudioTools.Centroid, AudioTools.Crest, AudioTools.Decrease,
    # AudioTools.Entropy, AudioTools.Flatness, AudioTools.Flux, AudioTools.Kurtosis,
    # AudioTools.Rolloff, AudioTools.Skewness, AudioTools.Slope, AudioTools.Spread
# ],

# spectrogram: `MelSpec`, `BarkSpec`, `ErbSpec`
# cepstrum:   `Mfcc` (any spectrogram), `Gtcc` (only with `ErbSpec`)
# pitch_algo: `Rapt`, `Pyin`, `Yin`, `Ncf`, `Hps`, `Lhs`, `Pef`, `SpecPeak`

aggregations = [median, minimum, maximum]

cepstrum_names = get_cepstrum_names(audio_setup)
spectral_names = get_spectral_names(audio_setup)
pitch_names = ["f0"]

fnames = vcat([string(nameof(agg), "_", name) for agg in aggregations
    for name in vcat(cepstrum_names, spectral_names, pitch_names)],
    get_formant_names(audio_setup))

# ---------------------------------------------------------------------------------------- #
#                                     speakers collect                                     #
# ---------------------------------------------------------------------------------------- #
# .wav files directly inside `dir`
@inline list_wavs(dir::String) = filter!(f -> endswith(lowercase(f), ".wav"), readdir(dir))

function load_wavs(base_dir::String)
    subfolders = filter(d -> isdir(joinpath(base_dir, d)), readdir(base_dir))

    X = String[]
    y = String[]

    for sub in subfolders
        dir = joinpath(base_dir, sub)
        f = list_wavs(dir)

        for i in eachindex(f)
            push!(X, joinpath(base_dir, sub, f[i]))
            push!(y, sub)
        end
    end

    return X, y
end

# ---------------------------------------------------------------------------------------- #
#                                 speakers acquisition                                     #
# ---------------------------------------------------------------------------------------- #
function speech_acquisition(
    base_dir::String,
    setup::ExperimentSetup,
    audio_setup::FeatureSetup{T},
    rng::AbstractRNG
) where {T<:AbstractFloat}
    len = get_train_length(setup)

    X, y = load_wavs(base_dir)

    n = length(X)
    nfnames = length(fnames)

    Xaudio = Matrix{T}(undef, n, nfnames)

    nb = BLAS.get_num_threads()
    BLAS.set_num_threads(1)
    Threads.@threads for i in 1:n
        audio = AudioTools.AudioFile(
            X[i];
            sr,
            resolution=T,
            duration=len,
            norm=true
        )

        data = audio.data
        Xaudio[i, :] = spectral_features(data, sr, audio_setup, aggregations)
    end
    BLAS.set_num_threads(nb)

    return Xaudio, y
end

# ---------------------------------------------------------------------------------------- #
#                                   train / test split                                     #
# ---------------------------------------------------------------------------------------- #
# Stratified split: each class is shuffled and cut separately, so train and test keep
# the class proportions of the whole dataset (the dataset is unbalanced, about 1 female
# file every 3 male files).
function stratified_split(
    y::AbstractVector,
    train_ratio::Real,
    rng::AbstractRNG
)
    train_idxs = Int[]
    test_idxs = Int[]

    for class in unique(y)
        idxs = shuffle(rng, findall(==(class), y))
        ntrain = round(Int, train_ratio * length(idxs))
        append!(train_idxs, idxs[1:ntrain])
        append!(test_idxs, idxs[ntrain+1:end])
    end

    return sort!(train_idxs), sort!(test_idxs)
end

# ---------------------------------------------------------------------------------------- #
#                                          main                                            #
# ---------------------------------------------------------------------------------------- #
rng = Xoshiro(get_seed(setup))

Xaudio, y = speech_acquisition(base_dir, setup, audio_setup, rng)

train_idxs, test_idxs = stratified_split(y, 0.7, rng)
Xtrain, ytrain = Xaudio[train_idxs, :], y[train_idxs]
Xtest, ytest = Xaudio[test_idxs, :], y[test_idxs]

# The edges are learned on the training part only, then applied to the test part
# with `encode(X, edges)`, exactly as a new item would be encoded after training.
# Learning them on the whole dataset would let the test data leak into the model.
config = Quantile(; nbins=32, type=:linear)
Xtrain_bin, edges = encode(config, Xtrain)
Xtrain_bin = Float32.(reduce(hcat, Xtrain_bin))
Xtest_bin = Float32.(encode(Xtest, edges))

# ---------------------------------------------------------------------------------------- #
#                                    train and test                                        #
# ---------------------------------------------------------------------------------------- #
sdt = SoleRandomForest(rf_setup, Xtrain_bin, ytrain; featurenames=fnames)

ypred = sdt.classlabels[apply(sdt, Xtest_bin)]

# ---------------------------------------------------------------------------------------- #
#                                        results                                           #
# ---------------------------------------------------------------------------------------- #
classes = sdt.classlabels

accuracy = mean(ypred .== ytest)
# recall of each class: the share of its test files that were classified correctly
recalls = [mean(ypred[ytest .== c] .== c) for c in classes]
# mean of the recalls: unlike accuracy, not inflated by the larger class
balanced_accuracy = mean(recalls)

println("train: $(length(ytrain)) files, test: $(length(ytest)) files")
println("accuracy:          ", round(accuracy; digits=4))
println("balanced accuracy: ", round(balanced_accuracy; digits=4))
for (c, r) in zip(classes, recalls)
    println("  recall ", rpad(c, 8), round(r; digits=4))
end

# rows: true class, columns: predicted class
confusion = [count((ytest .== t) .& (ypred .== p)) for t in classes, p in classes]
println("\nconfusion matrix (rows = true, columns = predicted)")
println(rpad("", 10), join(rpad.(classes, 10)))
for (i, t) in enumerate(classes)
    println(rpad(t, 10), join(rpad.(string.(confusion[i, :]), 10)))
end

# reference
# https://www.kaggle.com/datasets/rohitzaman/gender-age-and-emotion-detection-from-voice
