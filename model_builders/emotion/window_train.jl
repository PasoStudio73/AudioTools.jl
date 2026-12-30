# The random forest of model_train.jl on windows of 2 s, without and with the features of
# `voice_dynamics`, on the values as they are and relative to the speaker. See window_setup.jl.
#   julia -t auto window_train.jl [gender]
using SoleDecisionTrees
using SignalEncodings

using Random
using Statistics
using Serialization

include("window_setup.jl")

rf_setup = RandomForestSetup(
    Classifier,
    Hellinger;
    # decision tree related
    max_depth=15,
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.01,
    # random forest related
    ntrees=45,
    bootstrap=0.7,
    max_features=Frac(0.5),
    balance_weights=SubSamples,
    seed=42,
    float_resolution=Float32
)
const ENCODING = SignalEncodings.Uniform(; nbins=25)

data = deserialize(FEATURES_FILE)
# the labels of the folders: anger is "negative", everything else "positive"
label = ifelse.(data.class .== "angry", "negative", "positive")

# The values minus the usual ones of the speaker, the medians of the calm windows: what a
# service that follows one speaker can do, and what makes different recordings comparable.
relative = copy(data.X)
for s in unique(zip(data.dataset, data.speaker, data.gender))
    rows = findall((data.dataset .== s[1]) .& (data.speaker .== s[2]) .& (data.gender .== s[3]))
    calm = filter(i -> data.class[i] != "angry", rows)
    relative[rows, :] .-= median(data.X[calm, :]; dims=1)
end

function train(X, rows, columns)
    bins, edges = SignalEncodings.encode(ENCODING, X[rows, columns])
    edges = [Float32.(e) for e in edges]
    bins = Float32.(reduce(hcat, bins))
    return SoleRandomForest(rf_setup, bins, label[rows]; featurenames=data.fnames[columns]), edges
end

# mean of the shares of the angry and of the other windows recognized: the classes are far
# from even, so the plain accuracy says little
function balanced_accuracy(sdt, bins, y)
    hit = sdt.classlabels[apply(sdt, bins)] .== y
    angry = y .== "negative"
    return (mean(hit[angry]) + mean(hit[.!angry])) / 2
end
encoded(X, rows, columns, edges) = Float32.(SignalEncodings.encode(X[rows, columns], edges))

# Permutation importance (Breiman 2001) on recordings the forest never saw: how much balanced
# accuracy is lost when the values of one feature are shuffled among the windows.
function importance(sdt, bins, y; repeats=5)
    whole = balanced_accuracy(sdt, bins, y)
    return map(axes(bins, 2)) do j
        whole - mean(1:repeats) do r
            shuffled = copy(bins)
            shuffled[:, j] = shuffle(Xoshiro(r), shuffled[:, j])
            balanced_accuracy(sdt, shuffled, y)
        end
    end
end

all_columns = collect(eachindex(data.fnames))
old_columns = findall(∉(data.new_fnames), data.fnames)

for g in (isempty(ARGS) ? GENDERS : ARGS)
    of(sets) = findall((data.gender .== g) .& in.(data.dataset, Ref(sets)))
    test = of([TEST_SET])
    for (values, X) in ("as they are" => data.X, "relative to the speaker" => relative),
        (name, columns) in ("old features" => old_columns, "with voice_dynamics" => all_columns)

        lost = zeros(length(columns))
        # every training dataset in turn as the test, so no speaker is in both
        cv = map(TRAIN_SETS[g]) do d
            sdt, edges = train(X, of(filter(!=(d), TRAIN_SETS[g])), columns)
            bins, y = encoded(X, of([d]), columns, edges), label[of([d])]
            lost .+= importance(sdt, bins, y) ./ length(TRAIN_SETS[g])
            balanced_accuracy(sdt, bins, y)
        end
        sdt, edges = train(X, of(TRAIN_SETS[g]), columns)
        final = balanced_accuracy(sdt, encoded(X, test, columns, edges), label[test])
        println("$g, $name, $values: balanced accuracy $(round(mean(cv); digits=3)), leaving out ",
            join(["$d $(round(a; digits=3))" for (d, a) in zip(TRAIN_SETS[g], cv)], ", "),
            "; $TEST_SET $(round(final; digits=3))")

        X === relative && columns === all_columns || continue
        order = sortperm(lost; rev=true)
        ranking = [(; feature=data.fnames[columns[j]], lost=lost[j]) for j in order]
        println("    accuracy lost without: ", join(["$(r.feature) $(round(100r.lost; digits=1))" for r in ranking[1:14]], ", "))
        mkpath(MODELS_DIR)
        file = joinpath(MODELS_DIR, "window_emo_$g.jls")
        serialize(file, (; sdt, edges, fnames=data.fnames[columns], ranking))
        println("    saved to $file")
    end
end
