# Features of windows of 2 s of speech, for training and for choosing rules.
# See window_setup.jl. Threads: every one measures the recordings of one speaker.
using AudioTools
using AudioTools: get_formant_names, get_voice_quality_names

using LinearAlgebra
using Statistics
using Serialization

include("window_setup.jl")

# ---------------------------------------------------------------------------------------- #
#                                        setup                                             #
# ---------------------------------------------------------------------------------------- #
# the features of model_train.jl
audio_setup = FeatureSetup(
    SR;
    vad=true,
    use_spectrogram=false,
    use_spectrals=false,
    use_lpc=false,
    winsize=1024,
    winstep=512,
    freqrange=(0,8000),
    use_pitch=true,
    pitch_algo=AudioTools.Ncf,
    pitchrange=(40, 450),
    nformants=3,
    use_statistics=true,
    jitter=:local,
    shimmer=:local,
    resolution=Float64
)
aggregations = [median, minimum, maximum]

const FNAMES = vcat(
    [string(nameof(agg), "_f0") for agg in aggregations],
    [string(nameof(agg), "_strng") for agg in aggregations],
    get_formant_names(audio_setup),
    get_voice_quality_names(audio_setup)
)
const NEW_FNAMES = [string(n) for n in VOICE_DYNAMICS]

function measure(x::Vector{Float64})
    audio = AudioFile(x, SR; norm=true)
    old = spectral_features(audio, audio_setup, aggregations)
    length(old) == length(FNAMES) || error("$(length(old)) features, $(length(FNAMES)) names")
    return vcat(old, collect(Float64, voice_dynamics(audio.data, SR)))
end

# ---------------------------------------------------------------------------------------- #
#                                      recordings                                          #
# ---------------------------------------------------------------------------------------- #
# the speaker, from the name of the file
function speaker(ds::String, file::String)
    ds == "EmoDB" && return file[1:2]
    ds == "Ravdess" && return split(splitext(file)[1], '-')[7]
    ds == "Savee" && return file[1:2]
    ds == "Tess" && return startswith(file, "YAF") ? "YAF" : "OAF"
    return file[1:4]    # Crema-D
end

# neutral or calm acting, not another emotion
function is_neutral(ds::String, file::String)
    ds == "EmoDB" && return file[6] == 'N'
    ds == "Ravdess" && return split(file, '-')[3] in ("01", "02")
    ds == "Savee" && return occursin(r"^.._n\d", file)
    ds == "Tess" && return endswith(file, "_neutral.wav")
    return occursin("_NEU_", file)
end

# The speech of a recording as a service hears it: silences longer than 0.3 s are not there.
# A block of 32 ms is speech when its energy is within 35 dB of the loudest one.
function speech_of(path::String)
    x = AudioFile(path; sr=SR, resolution=Float64).data
    n = 512
    energy = [sum(abs2, @view x[i:i+n-1]) for i in 1:n:length(x)-n+1]
    isempty(energy) && return Float64[]
    on = findall(>(maximum(energy) * 10^-3.5), energy)
    isempty(on) && return Float64[]
    keep = falses(length(energy))
    for (a, b) in zip(on, [on[2:end]; on[end]])
        keep[a:(b - a ≤ 10 ? b : min(a + 3, length(keep)))] .= true
    end
    return reduce(vcat, [@view x[(k-1)*n+1:k*n] for k in findall(keep)])
end

# The windows of one speaker and class ("neutral", "other" for the other emotions, "angry"):
# the recordings one after the other, as one long speech.
function windows(paths::Vector{String})
    x = reduce(vcat, speech_of.(paths); init=Float64[])
    w, h = round(Int, WINDOW * SR), round(Int, HOP * SR)
    return [x[i:i+w-1] for i in 1:h:length(x)-w+1 if any(!iszero, @view x[i:i+w-1])]
end

# ---------------------------------------------------------------------------------------- #
#                                          main                                            #
# ---------------------------------------------------------------------------------------- #
groups = Dict{NTuple{4,String},Vector{String}}()    # (gender, dataset, speaker, class)
for g in GENDERS, ds in vcat(TRAIN_SETS[g], TEST_SET), folder in ("positive", "negative")
    dir = joinpath(DATASET_DIR, ds, folder, g)
    for f in filter(f -> endswith(lowercase(f), ".wav"), readdir(dir))
        # the folders call anger "negative"
        class = folder == "negative" ? "angry" : is_neutral(ds, f) ? "neutral" : "other"
        push!(get!(() -> String[], groups, (g, ds, speaker(ds, f), class)), joinpath(dir, f))
    end
end

rows = NamedTuple{(:gender, :dataset, :speaker, :class, :x),
    Tuple{String,String,String,String,Vector{Float64}}}[]
rows_lock = ReentrantLock()
BLAS.set_num_threads(1)
# the largest groups first, so that no thread is left alone with one at the end
Threads.@threads :greedy for (key, paths) in sort!(collect(groups); by=p -> -length(p[2]))
    # Tess has 1400 recordings of each speaker, 3 of every 7 are plenty
    found = map(measure, windows(key[2] == "Tess" ? paths[mod.(eachindex(paths), 7) .< 3] : paths))
    lock(() -> append!(rows, [(; gender=key[1], dataset=key[2], speaker=key[3],
        class=key[4], x) for x in found]), rows_lock)
end
sort!(rows; by=r -> (r.gender, r.dataset, r.speaker, r.class))    # stable: windows in order

mkpath(dirname(FEATURES_FILE))
serialize(FEATURES_FILE, (; fnames=vcat(FNAMES, NEW_FNAMES), new_fnames=NEW_FNAMES,
    gender=[r.gender for r in rows], dataset=[r.dataset for r in rows],
    speaker=[r.speaker for r in rows], class=[r.class for r in rows],
    X=permutedims(reduce(hcat, [r.x for r in rows]))))
println("saved $(length(rows)) windows to $FEATURES_FILE")
