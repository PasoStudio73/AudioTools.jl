using AudioStatistics
using AudioTools
using AudioTools: get_cepstrum_names, get_formant_names, get_spectral_names

using SoleDecisionTrees
using SignalEncodings

using LinearAlgebra
using Statistics
using CategoricalArrays
using DataFrames
using Serialization

# reference
# https://www.kaggle.com/datasets/rohitzaman/gender-age-and-emotion-detection-from-voice

# ---------------------------------------------------------------------------------------- #
#                            directories and file locations                                #
# ---------------------------------------------------------------------------------------- #
base_dir = joinpath(@__DIR__, "dataset")
model_dir = joinpath(@__DIR__, "models")

# ---------------------------------------------------------------------------------------- #
#                                        setup                                             #
# ---------------------------------------------------------------------------------------- #
sr = 16000
segment_seconds = 6

setup = ExperimentSetup(sr; train_length=segment_seconds)

rfsetup = RandomForestSetup(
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
    filterbank=AudioTools.MelSpec,
    ncoeffs=20,
    cepstrum=AudioTools.Mfcc,
    preemph=0.97,
    deltas=0,
    energy_mode=:append,
    spectrals=[AudioTools.Crest, AudioTools.Flux],
    nformants=3,
    vad=true,
    pitch_algo=AudioTools.Rapt,
    pitchrange=(40, 450)
)

# filterbank=[AudioTools.MelSpec, AudioTools.BarkSpec, AudioTools.ErbSpec]
# cepstrum=[AudioTools.Mfcc, AudioTools.Gtcc]

# spectrals=[
    # AudioTools.Bandwidth, AudioTools.Centroid, AudioTools.Crest, AudioTools.Decrease,
    # AudioTools.Entropy, AudioTools.Flatness, AudioTools.Flux, AudioTools.Kurtosis,
    # AudioTools.Rolloff, AudioTools.Skewness, AudioTools.Slope, AudioTools.Spread
# ],

# filterbank: `MelSpec`, `BarkSpec`, `ErbSpec`
# cepstrum:   `Mfcc` (any filterbank), `Gtcc` (only with `ErbSpec`)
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
    audio_setup::FeatureSetup{T}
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

    config = Quantile(; nbins=32, type=:linear)
    X_bin, edges = encode(config, Xaudio)

    return X_bin, edges, y
end

# ---------------------------------------------------------------------------------------- #
#                                          main                                            #
# ---------------------------------------------------------------------------------------- #
X_bin, edges, y = speech_acquisition(base_dir, setup, audio_setup)

X_bin = Float32.(reduce(hcat, X_bin))

# ---------------------------------------------------------------------------------------- #
#                                     train and save                                       #
# ---------------------------------------------------------------------------------------- #
sdt = SoleRandomForest(rfsetup, X_bin, y)

mkpath(model_dir)
model_file = joinpath(model_dir, "gender_sdt.jls")
serialize(model_file, (; sdt, edges, fnames))
println("saved model and edges to $model_file")
