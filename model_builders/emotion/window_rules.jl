# The rules a realtime service needs, chosen on windows of 2 s. See window_setup.jl.
#
# Everything is chosen on the training datasets, every dataset weighing the same whatever its
# size. TEST_SET is only measured, at the end of each line: no number comes from it.
using Statistics
using Serialization
using TOML

include("window_setup.jl")

const MIN_AUC = 0.65        # a feature below this, in the mean of the datasets, is dropped
const MOST = Dict("spectral_balance" => 5, "pitch_level" => 1, "pitch_dynamics" => 2,
    "rhythm" => 2, "hoarseness" => 1)
# Offsets that these recordings cannot give, because in them nobody speeds up half way, turns
# hoarse, or starts to jump. They come from streams of joined and altered recordings of the
# training datasets: for the two patterns that a service follows on their own, the pitch that
# jumps and the speech that speeds up, the smallest that calm speech seldom keeps for 1.5 s and
# 2.5 s; for the hoarseness, the smallest that leaves the anger found as it was. In the unit of
# the feature (jumps per second, dB), but in spreads for the speed of the speech.
const CHOSEN_ON_STREAMS = Dict(
    "pitch_jumps" => Dict("female" => 1.0, "male" => 1.0),
    "speech_change" => Dict("female" => 1.0, "male" => 1.0),
    "cpp" => Dict("female" => -2.0, "male" => -2.0)
)
# Features whose usual value depends on the microphone and its noise more than on the speaker:
# a threshold for everybody means nothing. (TEST_SET, the noisiest dataset, is what showed it.)
const SPEAKER_ONLY = ["speech_change"]
const RARE = 0.05           # share of the windows of calm speech past `rare`

data = deserialize(FEATURES_FILE)
const CALM = data.class .!= "angry"

# the values minus the usual ones of the speaker (median of the calm windows)
relative = copy(data.X)
for s in unique(zip(data.dataset, data.speaker, data.gender))
    rows = findall((data.dataset .== s[1]) .& (data.speaker .== s[2]) .& (data.gender .== s[3]))
    relative[rows, :] .-= median(data.X[filter(i -> CALM[i], rows), :]; dims=1)
end

# probability that a random window of `a` is above one of `b`, ties half
function auc(a::AbstractVector, b::AbstractVector)
    b = sort(b)
    return mean((searchsortedfirst(b, v) - 1 + searchsortedlast(b, v)) / 2 for v in a) / length(b)
end

round4(x) = round(x; sigdigits=4)

function rule(g, feature)
    j = findfirst(==(feature), data.fnames)
    j === nothing && return nothing
    # the calm and the angry windows of each training dataset, and of the test set
    split_(X, d) = (rows = findall((data.gender .== g) .& (data.dataset .== d));
        (X[filter(i -> CALM[i], rows), j], X[filter(i -> !CALM[i], rows), j]))
    absolute_, relative_ = ([split_(X, d) for d in TRAIN_SETS[g]] for X in (data.X, relative))

    aucs = [auc(angry, calm) for (calm, angry) in relative_]
    above = mean(aucs) ≥ 0.5    # angry voices have the higher values
    toward(a) = above ? a : 1 - a

    # the cut with the best mean, over the datasets, of the balanced accuracy
    function best_cut(sets)
        values = sort(reduce(vcat, [vcat(s...) for s in sets]))
        cuts = unique(quantile(values, 0.02:0.01:0.98))
        score(c) = mean(sets) do (calm, angry)
            (mean(calm .≤ c) + mean(angry .> c)) / 2
        end
        return argmax(c -> above ? score(c) : -score(c), cuts)
    end
    # the relative value calm speech passes in a share RARE of the windows
    rare = mean(quantile(calm, above ? 1 - RARE : RARE) for (calm, _) in relative_)
    # how much the feature moves in calm speech: interquartile range as a standard deviation
    spread = mean((quantile(calm, 0.75) - quantile(calm, 0.25)) / 1.349 for (calm, _) in relative_)

    threshold, offset, angry = best_cut(absolute_), best_cut(relative_), above ? "above" : "below"
    # nobody is hoarse in these recordings: the side of a hoarse voice is the low one
    if family_of(feature) == "hoarseness"
        angry, rare = "below", mean(quantile(vcat(s...), RARE) for s in relative_)
        threshold, offset = mean(median(calm) for (calm, _) in absolute_), 0.0
    end
    if haskey(CHOSEN_ON_STREAMS, feature)
        chosen = CHOSEN_ON_STREAMS[feature][g] * (feature == "speech_change" ? spread : 1)
        threshold, offset = threshold - offset + chosen, chosen
    end
    calm, angry_ = split_(relative, TEST_SET)
    return (; feature, family=family_of(feature), angry,
        speaker_only=feature in SPEAKER_ONLY, threshold=round4(threshold),
        offset=round4(offset), spread=round4(spread), rare=round4(rare),
        train_auc=round(toward(mean(aucs)); digits=3),
        worst_auc=round(minimum(toward.(aucs)); digits=3),
        test_auc=round(toward(auc(angry_, calm)); digits=3))
end

const HEADER = """
# Rules of the angry voice, for a service that measures the last $WINDOW s of speech.
# Written by AudioTools.jl/model_builders/emotion/window_rules.jl: do not edit by hand.
#
# version, window, sample_rate: of this format; seconds; Hz. The window must be peak-normalized
# for the features that are not from `voice_dynamics`, as in training.
# Then one table [[female]] or [[male]] per feature, by family, the best of a family first:
#   feature    its name: a field of AudioTools' voice_dynamics, or a name of model_train.jl
#   family     what it is evidence of. The features of one family move together, so count the
#              families that agree and not the features. "hoarseness" is not evidence of anger:
#              past its threshold the voice is hoarse, which explains "spectral_balance"
#   angry      the side of the threshold of an angry voice, "above" or "below" ("hoarseness":
#              of a hoarse one)
#   speaker_only
#              true: only to be compared with the usual value of the speaker, never with
#              `threshold`; and the offset is to be multiplied by the spread of this speaker
#              over `spread`: in a noisy recording both the changes and the spread shrink
#   threshold  for a speaker whose usual voice is not known
#   offset     the threshold minus the speaker's usual value (the median of what was heard)
#   spread     how much the feature moves in calm speech, same unit: divide margins by it to
#              compare features
#   rare       a stricter offset, for a decision that wants one: only $(round(Int, 100RARE))% of the windows of
#              calm speech pass it
#   train_auc, worst_auc, test_auc
#              how well the value relative to the speaker tells angry windows from others
#              (0.5 nothing, 1 always): mean and worst of the training datasets, and $TEST_SET,
#              from which no number of this file comes. For "hoarseness" it says how much cleaner angry
#              voices are.
"""

rules = Dict{String,Any}("version" => 1, "window" => WINDOW, "sample_rate" => SR)
for g in GENDERS
    rules[g] = []
    for (family, features) in FAMILIES
        found = filter(!isnothing, [rule(g, f) for f in features])
        good(r) = r.train_auc ≥ MIN_AUC || haskey(CHOSEN_ON_STREAMS, r.feature)
        # those chosen on streams first, so that MOST never leaves them out
        sort!(found; by=r -> (!haskey(CHOSEN_ON_STREAMS, r.feature), -r.train_auc))
        kept = first(filter(good, found), MOST[family])
        append!(rules[g], sort(kept; by=r -> -r.train_auc))
        dropped = setdiff(found, kept)
        isempty(dropped) || println("$g, $family: dropped ",
            join(["$(r.feature) ($(r.train_auc))" for r in dropped], ", "))
    end
    foreach(r -> println("  ", join(values(r), "  ")), rules[g])
end

mkpath(dirname(RULES_FILE))
open(RULES_FILE, "w") do io
    println(io, HEADER)
    order = ["version", "window", "sample_rate", "female", "male", string.(keys(rules["male"][1]))...]
    as_dict(r) = Dict(string(k) => v for (k, v) in pairs(r))
    TOML.print(io, Dict(k => v isa Vector ? as_dict.(v) : v for (k, v) in rules);
        sorted=true, by=k -> something(findfirst(==(k), order), 99))
end
println("saved to $RULES_FILE")
