using AudioTools
using AudioTools: get_cepstrum_names, get_formant_names, get_spectral_names,
    get_voice_quality_names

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
segment_seconds = Dict(
    "old" => 6,
    "young" => 6
)

genders = ["female", "male"]
negative = "adult"

age_classes = Dict(
    "old" => Dict(
        "teens" => "adult",
        "twenties" => "adult",
        # excluded: buffer between adult and old
        # "thirties" => "adult",
        # "fourties" => "adult",
        # "fifties" => "adult",
        "sixties" => "old",
        "seventies" => "old",
        "eighties" => "old",
        "nineties" => "old",
    ),
    # female
    # "young" => Dict(
    #     "teens" => "young",
    #     # excluded: buffer between young and adult
    #     # "twenties" => "young",
    #     # "thirties" => "adult",
    #     # "fourties" => "adult",
    #     "fifties" => "adult",
    #     "sixties" => "adult",
    #     # "seventies" => "adult",
    #     # "eighties" => "adult",
    #     # "nineties" => "adult",
    # ),
    # male
    "young" => Dict(
        "teens" => "young",
        # excluded: buffer between young and adult
        # "twenties" => "young",
        # "thirties" => "adult",
        # "fourties" => "adult",
        "fifties" => "adult",
        "sixties" => "adult",
        "seventies" => "adult",
        # "eighties" => "adult",
        # "nineties" => "adult",
    )
)

rf_setup = Dict(
    "old" => RandomForestSetup(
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
        balance_weights=None,
        seed=42,
        float_resolution=Float32
    ),
    # female
    # "young" => RandomForestSetup(
    #     Classifier,
    #     Hellinger;
    #     # decision tree related
    #     max_depth=30,
    #     min_samples_leaf=1, # Breiman's default; 5 for a single tree
    #     min_samples_split=2, # chosen experimentally; 20 for a single tree
    #     min_purity_increase=0.001,
    #     # random forest related
    #     ntrees=20,
    #     bootstrap=0.7,
    #     max_features=AllFeats,
    #     balance_weights=None,
    #     seed=42,
    #     float_resolution=Float32
    # ),
    #male
    "young" => RandomForestSetup(
        Classifier,
        Hellinger;
        # decision tree related
        max_depth=30,
        min_samples_leaf=1, # Breiman's default; 5 for a single tree
        min_samples_split=2, # chosen experimentally; 20 for a single tree
        min_purity_increase=0.0001,
        # random forest related
        ntrees=20,
        bootstrap=0.7,
        max_features=Frac(0.7),
        balance_weights=None,
        seed=42,
        float_resolution=Float32
    )
)

# audio_setup = AudioTools.FeatureSetup(
#     sr;
#     winsize=1024,
#     winstep=512,
#     freqrange=(0,4000),
#     nbands=26,
#     spectrogram=AudioTools.MelSpec,
#     ncoeffs=20,
#     cepstrum=AudioTools.Mfcc,
#     preemph=0.97,
#     deltas=0,
#     # spectrals=[AudioTools.Crest, AudioTools.Flux],
#     spectrals=[
#         AudioTools.BandwidthSpec, AudioTools.Centroid, AudioTools.Crest, AudioTools.Decrease,
#         AudioTools.Entropy, AudioTools.Flatness, AudioTools.Flux, AudioTools.Kurtosis,
#         AudioTools.Rolloff, AudioTools.Skewness, AudioTools.Slope, AudioTools.Spread
#     ],
#     nformants=3,
#     vad=true,
#     pitch_algo=AudioTools.Rapt,
#     pitchrange=(40, 450),
#     # jitter, shimmer, hnr, cpp (median and IQR each, see src/voice_quality.jl): voice
#     # ageing measures, appended after the formants
#     voice_quality=true
# )

# young only
audio_setup = AudioTools.FeatureSetup(
    sr;
    winsize=1024,
    winstep=512,
    freqrange=(0,4000),
    nbands=26,
    spectrogram=AudioTools.BarkSpec,
    ncoeffs=20,
    cepstrum=AudioTools.Mfcc,
    preemph=0.97,
    deltas=0,
    spectrals=[
        AudioTools.BandwidthSpec, AudioTools.Centroid, AudioTools.Crest,
        AudioTools.Decrease, AudioTools.Flatness, AudioTools.Flux, AudioTools.Kurtosis,
        AudioTools.Rolloff, AudioTools.Slope, AudioTools.Spread
    ],
    vad=true,
    pitch_algo=AudioTools.Rapt,
    pitchrange=(40, 450),
    nformants=3,
    # jitter, shimmer, hnr, cpp (median and IQR each, see src/voice_quality.jl): voice
    # ageing measures, appended after the formants
    voice_quality=true,
)

# spectrogram=[AudioTools.MelSpec, AudioTools.BarkSpec, AudioTools.ErbSpec]
# cepstrum=[AudioTools.Mfcc, AudioTools.Gtcc]

# spectrals=[
    # AudioTools.BandwidthSpec, AudioTools.Centroid, AudioTools.Crest, AudioTools.Decrease,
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
    get_formant_names(audio_setup), get_voice_quality_names(audio_setup))

# ---------------------------------------------------------------------------------------- #
#                                   speakers and segments                                  #
# ---------------------------------------------------------------------------------------- #
# samples of 16-bit mono PCM in the file, read from its size (the file is not opened)
@inline nsamples(path::String, offset::Int) = (filesize(path) - offset) ÷ 2

# .wav files directly inside `dir`
@inline list_wavs(dir::String) = filter!(f -> endswith(lowercase(f), ".wav"), readdir(dir))

function list_segments(
    gender_dir::String,
    classes::Dict{String,String},
    setup::ExperimentSetup,
    rng::AbstractRNG
)
    speakers = String[]
    spk_classes = String[]
    for sub in sort!(
        collect(keys(classes))), f in sort!(list_wavs(joinpath(gender_dir, sub))
    )
        push!(speakers, joinpath(sub, f))
        push!(spk_classes, classes[sub])
    end

    file = String[]
    y = String[]
    start = Int[]

    offset = get_offset(setup)
    max_segs_per_speaker = get_max_segs_per_speaker(setup)
    train_length = get_train_length(setup)

    for (spk, cls) in zip(speakers, spk_classes)
        len = nsamples(joinpath(gender_dir, spk), offset)
        starts = collect(1:(train_length):(len-train_length+1))
        isempty(starts) && continue
        if length(starts) > max_segs_per_speaker
            starts = shuffle(rng, starts)[1:max_segs_per_speaker]
        end

        append!(file, fill(spk, length(starts)))
        append!(y, fill(cls, length(starts)))
        append!(start, starts)
    end

    return file, y, start
end

# ---------------------------------------------------------------------------------------- #
#                                 speakers acquisition                                     #
# ---------------------------------------------------------------------------------------- #
# Raw features, one row per segment. They are not encoded here: the edges must be learned
# on the training part only (see `test_age_model`).
function speech_acquisition(
    gender_dir::String,
    file::Vector{String},
    start::Vector{Int},
    setup::ExperimentSetup,
    audio_setup::AudioTools.FeatureSetup{T}
) where {T<:AbstractFloat}
    len = get_train_length(setup)

    n = length(file)
    nfnames = length(fnames)

    Xaudio = Matrix{T}(undef, n, nfnames)

    nb = BLAS.get_num_threads()
    BLAS.set_num_threads(1)
    Threads.@threads for i in 1:n
        audio = AudioTools.AudioFile(
            joinpath(gender_dir, file[i]);
            sr,
            start=start[i],
            duration=len,
            resolution=T,
            norm=true
        )

        Xaudio[i, :] = spectral_features(audio, audio_setup, aggregations)
    end
    BLAS.set_num_threads(nb)

    return Xaudio
end

# ---------------------------------------------------------------------------------------- #
#                                   train / test split                                     #
# ---------------------------------------------------------------------------------------- #
# Speaker-disjoint stratified split. Each speaker gives many segments, and segments of
# the same speaker are very alike: if a speaker had segments on both sides, the test
# would measure how well the model recognises that speaker, not their age. So the
# speakers are split, each class shuffled and cut separately to keep the class
# proportions, and every segment follows its speaker.
function speaker_split(
    file::AbstractVector,
    y::AbstractVector,
    train_ratio::Real,
    rng::AbstractRNG
)
    spk_class = Dict(zip(file, y))
    train_spk = Set{eltype(file)}()

    for class in unique(y)
        spks = shuffle(rng, sort!([s for (s, c) in spk_class if c == class]))
        ntrain = round(Int, train_ratio * length(spks))
        union!(train_spk, spks[1:ntrain])
    end

    is_train = [f in train_spk for f in file]
    return findall(is_train), findall(.!is_train)
end

# ---------------------------------------------------------------------------------------- #
#                                     train and test                                       #
# ---------------------------------------------------------------------------------------- #
function test_age_model(gender::AbstractString, target::String)
    setup = ExperimentSetup(
        sr;
        train_length=segment_seconds[target],
        positive=target
    )

    rng = Xoshiro(get_seed(setup))
    positive = get_positive(setup)
    classes = age_classes[target]
    gender_dir = joinpath(base_dir, gender)

    file, y, start = list_segments(gender_dir, classes, setup, rng)
    Xaudio = speech_acquisition(gender_dir, file, start, setup, audio_setup)

    train_idxs, test_idxs = speaker_split(file, y, 0.7, rng)
    Xtrain, ytrain = Xaudio[train_idxs, :], y[train_idxs]
    Xtest, ytest = Xaudio[test_idxs, :], y[test_idxs]

    # The edges are learned on the training part only, then applied to the test part
    # with `encode(X, edges)`, exactly as a new item would be encoded after training.
    # Learning them on the whole dataset would let the test data leak into the model.
    config = Quantile(; nbins=32, type=:linear)
    Xtrain_bin, edges = encode(config, Xtrain)
    Xtrain_bin = Float32.(reduce(hcat, Xtrain_bin))
    Xtest_bin = Float32.(encode(Xtest, edges))
    w = ones(Float32, length(ytrain))

    sdt = SoleRandomForest(rf_setup[target], Xtrain_bin, ytrain; w, featurenames=fnames)

    ypred = sdt.classlabels[apply(sdt, Xtest_bin)]

    print_results(gender, target, positive, sdt.classlabels, file, train_idxs,
        test_idxs, ytrain, ytest, ypred)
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
# test_age_model("female", "young")
# ==== female, old ====
# train: 13256 segments, 1783 speakers; test: 5744 segments, 764 speakers
# accuracy:          0.8492
# balanced accuracy: 0.5202
#   recall adult   0.9994
#   recall old     0.0411
# precision old:  0.925 (40 segments predicted old)

# confusion matrix (rows = true, columns = predicted)
#           adult     old       
# adult     4841      3         
# old       863       37

test_age_model("male", "young")

