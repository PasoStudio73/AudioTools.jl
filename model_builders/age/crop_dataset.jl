# ---------------------------------------------------------------------------------------- #
#      crop every sample of the age dataset to at most 30 s, overwriting the originals     #
# ---------------------------------------------------------------------------------------- #
using AudioTools
using Random

const DATASET_DIR = joinpath(@__DIR__, "dataset")
const SR = 16000
const MAX_SECONDS = 150
const MAX_LENGTH = SR * MAX_SECONDS
const SEED = 42

const DRY_RUN = "--dry-run" in ARGS

function collect_wavs(dir::String)
    files = String[]
    for (root, _, names) in walkdir(dir), name in names
        endswith(lowercase(name), ".wav") && push!(files, joinpath(root, name))
    end
    return sort!(files)   # sorted so the random crops are reproducible with SEED
end

function crop_file!(path::String, rng::AbstractRNG)
    audio = AudioTools.AudioFile(path; sr=SR)
    data = get_data(audio)
    n = length(data)

    n <= MAX_LENGTH && return false

    start = rand(rng, 1:(n-MAX_LENGTH+1))
    cropped = data[start:(start+MAX_LENGTH-1)]

    if !DRY_RUN
        # write next to the original, then rename over it: no half-written files on error
        tmp = path * ".tmp"
        try
            save(tmp, cropped, SR)
            mv(tmp, path; force=true)
        finally
            isfile(tmp) && rm(tmp)
        end
    end

    println(rpad(basename(dirname(path)), 8), " ",
        round(n / SR, digits=2), " s -> ", MAX_SECONDS, " s  (from ",
        round((start - 1) / SR, digits=2), " s)  ", basename(path))
    return true
end

function main()
    isdir(DATASET_DIR) || error("dataset not found: $DATASET_DIR")
    files = collect_wavs(DATASET_DIR)
    rng   = MersenneTwister(SEED)

    DRY_RUN && println("dry run: no file will be modified\n")

    ncropped = count(f -> crop_file!(f, rng), files)

    println("\n", length(files), " files checked, ", ncropped,
        DRY_RUN ? " would be cropped" : " cropped", " to ", MAX_SECONDS, " s")
end

main()
