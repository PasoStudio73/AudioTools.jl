# ---------------------------------------------------------------------------------------- #
#                         feature importance for the gender experiment                     #
# ---------------------------------------------------------------------------------------- #
# Which features help the gender classifier and which are dead weight or harmful.
# Run with threads: `julia -t auto --project feature_analysis.jl`.
#
# 1. Group ablation: CV accuracy using ONLY each feature group, and using everything
#    EXCEPT that group. "only" says how much a group knows on its own; "drop" says how
#    much the model loses without it (small drop = redundant with the other groups).
# 2. Permutation importance per feature: train on 80%, then on the held-out 20% shuffle one
#    column at a time and measure the accuracy drop (mean of `NREPEATS` shuffles). Near 0:
#    the model does not use it. Negative: shuffling it helps, i.e. it adds noise.
# 3. Top-k curve: CV accuracy using only the k most important features from (2), to see
#    how few features reach the full-set accuracy.
#
# Results are printed and saved as CSV next to this script.

include(joinpath(@__DIR__, "model_train.jl"))   # setup, cached features: Xdf, yc, fnames

using CSV

const NTREES = 100
const NFOLDS = 5
const NREPEATS = 5
const SEED = 123

RFC = @load RandomForestClassifier pkg=DecisionTree verbosity=0
forest() = RFC(; n_trees=NTREES, rng=Xoshiro(SEED))

# same folds for every configuration, so the accuracies are comparable
cv_accuracy(cols) = evaluate(forest(), Xdf[:, cols], yc;
    resampling=CV(nfolds=NFOLDS, shuffle=true, rng=SEED),
    measures=[accuracy], verbosity=0).measurement[1]

# ---------------------------------------------------------------------------------------- #
#                                       feature groups                                     #
# ---------------------------------------------------------------------------------------- #
is_prosody(n) = n in prosody_names
aggname(n) = is_prosody(n) ? "" : split(n, "_"; limit=2)[1]
basename_(n) = is_prosody(n) ? n : split(n, "_"; limit=2)[2]

function family(n)
    is_prosody(n) && return "prosody"
    b = basename_(n)
    startswith(b, "mfcc") && return "mfcc"
    startswith(b, "mel") && return "mel"
    return "descr"
end

function prosody_family(n)
    startswith(n, "f0_") && return "f0"
    n in ("F1", "F2", "F3") && return "formants"
    n in ("shimmer", "hnr_mean", "hnr_std") && return "voice quality"
    return "rhythm"
end

groups = Pair{String,Vector{String}}[]
for f in ("mel", "mfcc", "descr", "prosody")
    push!(groups, f => filter(n -> family(n) == f, fnames))
end
for f in ("f0", "formants", "voice quality", "rhythm")
    push!(groups, "prosody: $f" => filter(n -> is_prosody(n) && prosody_family(n) == f, fnames))
end
for agg in aggregations
    a = string(nameof(agg))
    push!(groups, "spectral $a" => filter(n -> aggname(n) == a, fnames))
end

# ---------------------------------------------------------------------------------------- #
#                                   1. group ablation                                      #
# ---------------------------------------------------------------------------------------- #
println("samples: $(nrow(Xdf))  features: $(length(fnames))  ",
        "classes: $(join(["$l=$(count(==(l), yc))" for l in levels(yc)], ", "))")
println("random forest, $NTREES trees, $NFOLDS-fold CV\n")

acc_all = cv_accuracy(fnames)
println(rpad("all features", 26), rpad("n=$(length(fnames))", 8), "acc ", round(acc_all; digits=4), "\n")

println(rpad("group", 26), rpad("n", 6), rpad("only", 10), rpad("all but", 10), "drop")
ablation = map(groups) do (g, cols)
    only = cv_accuracy(cols)
    rest = cv_accuracy(setdiff(fnames, cols))
    println(rpad(g, 26), rpad(length(cols), 6), rpad(round(only; digits=4), 10),
            rpad(round(rest; digits=4), 10), round(acc_all - rest; digits=4))
    (; group=g, n=length(cols), acc_only=only, acc_without=rest, drop=acc_all - rest)
end
CSV.write(joinpath(@__DIR__, "feature_groups.csv"), DataFrame(ablation))

# ---------------------------------------------------------------------------------------- #
#                               2. permutation importance                                  #
# ---------------------------------------------------------------------------------------- #
train, test = partition(eachindex(yc), 0.8; shuffle=true, rng=SEED, stratify=yc)
mach = machine(forest(), Xdf[train, :], yc[train])
fit!(mach; verbosity=0)

Xtest, ytest = Xdf[test, :], yc[test]
base = accuracy(predict_mode(mach, Xtest), ytest)
println("\nheld-out accuracy (80/20 split): ", round(base; digits=4))

rng = Xoshiro(SEED)
perm = map(fnames) do n
    orig = Xtest[!, n]
    drops = map(1:NREPEATS) do _
        Xtest[!, n] = shuffle(rng, orig)
        base - accuracy(predict_mode(mach, Xtest), ytest)
    end
    Xtest[!, n] = orig
    (; feature=n, group=family(n), importance=mean(drops), std=std(drops))
end
sort!(perm; by=r -> r.importance, rev=true)

# the forest's own impurity importance, for comparison (biased toward continuous,
# high-variance features, and split among correlated ones)
impurity = Dict(String(k) => v for (k, v) in feature_importances(mach))
perm = [(; r..., impurity=impurity[r.feature]) for r in perm]
CSV.write(joinpath(@__DIR__, "feature_importance.csv"), DataFrame(perm))

fmt(r) = string(rpad(r.feature, 22), rpad(r.group, 9),
                rpad(round(r.importance; digits=4), 10), "± ", rpad(round(r.std; digits=4), 9),
                "impurity ", round(r.impurity; digits=4))

println("\ntop 25 features (accuracy drop when shuffled):")
foreach(r -> println("  ", fmt(r)), first(perm, 25))

harmful = filter(r -> r.importance < 0, perm)
unused = filter(r -> r.importance == 0, perm)
println("\n$(length(harmful)) features with negative importance (shuffling them helps):")
foreach(r -> println("  ", fmt(r)), reverse(harmful))
println("$(length(unused)) features with exactly zero importance")

println("\nmean permutation importance by group:")
for g in ("mel", "mfcc", "descr", "prosody")
    v = [r.importance for r in perm if r.group == g]
    println("  ", rpad(g, 9), rpad("n=$(length(v))", 7), "mean ", round(mean(v); digits=5),
            "   sum ", round(sum(v); digits=4))
end

# ---------------------------------------------------------------------------------------- #
#                                      3. top-k curve                                      #
# ---------------------------------------------------------------------------------------- #
# The ranking comes from the 80/20 split whose test rows are also inside the CV folds,
# so the small-k accuracies are slightly optimistic; the shape of the curve is what counts.
ranked = [r.feature for r in perm]
println("\naccuracy using only the top-k features:")
curve = map(filter(≤(length(ranked)), [5, 10, 20, 30, 50, 75, 100, 150, 200, length(ranked)])) do k
    acc = cv_accuracy(ranked[1:k])
    println("  k=", rpad(k, 5), round(acc; digits=4))
    (; k, accuracy=acc)
end
CSV.write(joinpath(@__DIR__, "feature_topk.csv"), DataFrame(curve))
