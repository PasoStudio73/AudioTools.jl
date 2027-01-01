using AudioStatistics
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
    "young" => 12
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

audio_gender = FeatureSetup(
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
    # spectrals=[AudioTools.Crest, AudioTools.Flux],
    spectrals=[
        AudioTools.Bandwidth, AudioTools.Centroid, AudioTools.Crest, AudioTools.Decrease,
        AudioTools.Entropy, AudioTools.Flatness, AudioTools.Flux, AudioTools.Kurtosis,
        AudioTools.Rolloff, AudioTools.Skewness, AudioTools.Slope, AudioTools.Spread
    ],
    nformants=3,
    vad=true,
    pitch_algo=AudioTools.Rapt,
    pitchrange=(40, 450),
    # jitter, shimmer, hnr, cpp (median and IQR each, see src/voice_quality.jl): voice
    # ageing measures, appended after the formants
    voice_quality=true
)

audio_age = Dict(
    "old" => FeatureSetup(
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
        spectrals=[
            AudioTools.Bandwidth, AudioTools.Centroid, AudioTools.Crest,
            AudioTools.Decrease, AudioTools.Entropy, AudioTools.Flatness, AudioTools.Flux,
            AudioTools.Kurtosis, AudioTools.Rolloff, AudioTools.Skewness, AudioTools.Slope,
            AudioTools.Spread
        ],
        nformants=3,
        vad=true,
        pitch_algo=AudioTools.Rapt,
        pitchrange=(40, 450),
        # jitter, shimmer, hnr, cpp (median and IQR each, see src/voice_quality.jl): voice
        # ageing measures, appended after the formants
        voice_quality=true
    ),
    "young" => FeatureSetup(
        sr;
        winsize=1024,
        winstep=512,
        freqrange=(0,4000),
        nbands=26,
        filterbank=AudioTools.BarkSpec,
        ncoeffs=20,
        cepstrum=AudioTools.Mfcc,
        preemph=0.97,
        deltas=0,
        energy_mode=:append,
        spectrals=[
            AudioTools.Bandwidth, AudioTools.Centroid, AudioTools.Crest,
            AudioTools.Decrease, AudioTools.Entropy, AudioTools.Flatness, AudioTools.Flux,
            AudioTools.Kurtosis, AudioTools.Rolloff, AudioTools.Skewness, AudioTools.Slope,
            AudioTools.Spread
        ],
        nformants=3,
        vad=true,
        pitch_algo=AudioTools.Rapt,
        pitchrange=(40, 450),
        # jitter, shimmer, hnr, cpp (median and IQR each, see src/voice_quality.jl): voice
        # ageing measures, appended after the formants
        voice_quality=true
    )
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
function speech_acquisition(
    gender_dir::String,
    file::Vector{String},
    start::Vector{Int},
    setup::ExperimentSetup,
    audio_setup::FeatureSetup{T}
) where {T<:AbstractFloat}
    len = get_train_length(setup)

    cepstrum_names = get_cepstrum_names(audio_setup)
    spectral_names = get_spectral_names(audio_setup)
    pitch_names = ["f0"]
    fnames = vcat([string(nameof(agg), "_", name) for agg in aggregations
        for name in vcat(cepstrum_names, spectral_names, pitch_names)],
        get_formant_names(audio_setup), get_voice_quality_names(audio_setup))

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

        data = audio.data
        Xaudio[i, :] = spectral_features(data, sr, audio_setup, aggregations)
    end
    BLAS.set_num_threads(nb)

    config = Quantile(; nbins=32, type=:linear)
    X_bin, edges = encode(config, Xaudio)

    return X_bin, edges, fnames
end

# ---------------------------------------------------------------------------------------- #
#                                     train and save                                       #
# ---------------------------------------------------------------------------------------- #
function train_age_model(gender::AbstractString, target::String)
    setup = ExperimentSetup(
        sr;
        train_length=segment_seconds[target],
        positive=target
    )

    rng = Xoshiro(get_seed(setup))
    positive = get_positive(setup)
    classes = age_classes[target]
    gender_dir = joinpath(base_dir, gender)
    name = "age_sdt_$(gender)_$(target)"

    # speakers, spk_class = list_speakers(gender_dir, classes, setup)
    file, y, start = list_segments(gender_dir, classes, setup, rng)

    truth = y .== positive
    w = fill(one(eltype(setup)), length(truth))

    audio_setup = audio_age[target]

    X_bin, edges, fnames = speech_acquisition(gender_dir, file, start, setup, audio_setup)

    X_bin = Float32.(reduce(hcat, X_bin))

    sdt = SoleRandomForest(rf_setup[target], X_bin, y; w)

    mkpath(model_dir)
    model_file = joinpath(model_dir, name * ".jls")
    serialize(model_file, (; sdt, edges, fnames))
    println("saved model and edges to $model_file")
end

# ---------------------------------------------------------------------------------------- #
#                                          main                                            #
# ---------------------------------------------------------------------------------------- #
for gender in genders, target in ("old", "young")
    train_age_model(gender, target)
end
