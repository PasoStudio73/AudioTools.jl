using AudioTools
using AudioTools: get_cepstrum_names, get_formant_names, get_lpc_names, get_spectral_names,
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

datasets = Dict(
    "female" => ["EmoDB", "Ravdess", "Tess"],
    "male" => ["EmoDB", "Ravdess", "Savee"]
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
    ntrees=45,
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
    spectrogram=AudioTools.MelSpec, # MelSpec Cochleagram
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
        AudioTools.Loudness
    ],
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
    cpp_kwargs=(;),

    resolution=Float64
)

# spectrogram: `MelSpec`, `BarkSpec`, `ErbSpec`, `Cochleagram`
# cepstrum:   `Mfcc` (any spectrogram), `Gtcc` (only with `ErbSpec`)
# pitch_algo: `Rapt`, `Yin`, `Ncf`, `Pef`, `SpecPeak`, `Shs`, `Spinet`

aggregations = [median, minimum, maximum]

# ---------------------------------------------------------------------------------------- #
#                                        names                                             #
# ---------------------------------------------------------------------------------------- #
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

    feats = spectral_features(audio, audio_setup, aggregations)
    return feats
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
#                                          main                                            #
# ---------------------------------------------------------------------------------------- #
for g in gender
    X_train = String[]
    y_train = String[]
    train_ds = datasets[g]

    for c in classes
        for td in train_ds
            dir = joinpath(base_dir, td, c, g)
            X, y = load_wavs(dir, c)
            push!(X_train, X...)
            push!(y_train, y...)
        end
    end

    X_train_audio = speech_acquisition(X_train, audio_setup, aggregations, fnames)
    config = SignalEncodings.Uniform(; nbins=25)
    Xtrain_bin, edges = SignalEncodings.encode(config, X_train_audio)
    edges = [Float32.(e) for e in edges]
    Xtrain_bin = Float32.(reduce(hcat, Xtrain_bin))
    sdt = SoleRandomForest(rf_setup, Xtrain_bin, y_train; featurenames=fnames)

    mkpath(model_dir)
    name = "angry_emo_$g"
    model_file = joinpath(model_dir, name * ".jls")
    serialize(model_file, (; sdt, edges))
    println("saved model to $model_file")

    name = "dataset_$g"
    ds_file = joinpath(model_dir, name * ".jls")
    serialize(ds_file, (; Xtrain_bin, y_train))
    println("saved dataset to $ds_file")
end