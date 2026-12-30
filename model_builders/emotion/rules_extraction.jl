using SoleDecisionTrees
const SDT = SoleDecisionTrees
using SolePostHoc

using Random
using Serialization
using Statistics

const SHUFFLE = 200
const SEED = 42
const NBEST = 9 # features kept by `bestfeatures`

# ---------------------------------------------------------------------------------------- #
#                            directories and file locations                                #
# ---------------------------------------------------------------------------------------- #
model_dir = joinpath(@__DIR__, "models")
rules_dir = joinpath(@__DIR__, "rules")
features_dir = joinpath(@__DIR__, "features")

gender = ["female", "male"]

n = length(gender)
srf = Vector{SoleRandomForest{Hellinger,Float32}}(undef, n)
edges = Vector{Vector{Vector{Float32}}}(undef, n)

for i in eachindex(gender)
    name = "angry_emo_$(gender[i])"
    path = joinpath(model_dir, name * ".jls")
    m = deserialize(path)

    srf[i] = m.sdt
    edges[i] = m.edges
end

# ---------------------------------------------------------------------------------------- #
#                                    permutation test                                      #
# ---------------------------------------------------------------------------------------- #
# A raw score is hard to interpret because rare features score high by luck.
# Suppose a threshold appears in only two rules, one negative and one positive.
# If each rule takes a side at random, they land on opposite sides half the time, 
# and |d| is then 1, the maximum.
# A threshold used by 500 rules would almost never get there by luck.
# So 0.4 may be strong for one feature and meaningless for another.

# How it works:
# 1 - Real score: split the rules into negative and positive,
#     then compute each feature's score.
# 2 - Break the link: shuffle the negative/positive labels among the rules.
#     The rules themselves don't change, only which class each is assigned to.
# 3 - Score again: any score you get now is luck.
# 4 - Repeat 200 times: each feature gets its own distribution of "luck" scores.
# 5 - Compare: chance is the 95th percentile of that distribution.
#     If score > chance, luck alone would rarely reach it.
# For example, feature 1 in my synthetic test scored 0.194 against a chance of 0.049,
# about 4 times higher. Feature 2 had a similar score, 0.185, but its chance was 0.148.
# The labels in that test depended only on feature 1, plus noise.

# - Whole rules are shuffled, not single atoms.
#   Atoms on the same path are related, so they stay together.
# - Shuffling stays within each tree.
#   Each tree keeps its number of negative and positive rules,
#   so differences between trees don't affect the result.
#   This is called a restricted or stratified permutation.

# reference: Altmann et al. (2010),
#            "Permutation importance: a corrected feature importance measure"
function feature_scores(
    negative::Vector{A},
    positive::Vector{A}
) where {T<:AbstractFloat,A<:SDT.Atom{T}}
    # (feature, threshold) => [neg <, neg ≥, pos <, pos ≥]
    counts = Dict{Tuple{Int,T},Vector{Int}}()

    for (offset, atoms) in ((0, negative), (2, positive)), a in atoms
        c = get!(() -> zeros(Int, 4), counts, (a.feature, a.threshold))
        c[offset + (a.less ? 1 : 2)] += 1
    end

    # feature => [sum of weights, weighted sum of |d|, weighted sum of d]
    sums = Dict{Int,Vector{T}}()
    for ((feature, _), c) in counts
        s = get!(() -> zeros(3), sums, feature)
        nneg, npos = c[1] + c[2], c[3] + c[4]
        (nneg == 0 || npos == 0) && continue
        w = nneg * npos / (nneg + npos)
        d = c[4] / npos - c[2] / nneg
        s .+= (w, w * abs(d), w * d)
    end

    scores = [
        (; feature, score=w > 0 ? s / w : 0.0, trend=w > 0 ? t / w : 0.0)
        for (feature, (w, s, t)) in sums
    ]
    return sort!(scores; by=x -> (-x.score, x.feature))
end

function feature_scores(
    trees::Vector{Vector{R}},
    nshuffles::Int=200,
    seed::Int=42
) where {T<:AbstractFloat,R<:SDT.Rule{T}}
    rng = Xoshiro(seed)
    # one vector of atoms per rule, so that a mask over the rules can select them
    atoms = [SDT.atoms(r) for rules in trees for r in rules]
    # one mask per tree: the labels are shuffled within each tree
    isneg_mask = [[r.outcome == 1 for r in rules] for rules in trees]

    score(mask) = feature_scores(reduce(vcat, atoms[mask]), reduce(vcat, atoms[.!mask]))

    shuffled = Dict{Int,Vector{T}}()
    for _ in 1:nshuffles, x in score(reduce(vcat, [shuffle(rng, m) for m in isneg_mask]))
        push!(get!(() -> T[], shuffled, x.feature), x.score)
    end

    scores = [
        (; x.feature, x.score, chance=quantile(shuffled[x.feature], 0.95), x.trend)
        for x in score(reduce(vcat, isneg_mask))
    ]

    return sort!(scores; by=x -> x.chance - x.score)
end

# a single tree
feature_scores(rules::Vector{<:SDT.Rule}, args...) = feature_scores([rules], args...)

# ---------------------------------------------------------------------------------------- #
#                                        inspect                                           #
# ---------------------------------------------------------------------------------------- #
# female
f_rules = SDT.listrules(srf[1])
f_rules_negative = filter(r -> r.outcome == 1, reduce(vcat, f_rules))
f_rules_positive = filter(r -> r.outcome == 2, reduce(vcat, f_rules))
f_atoms_negative = reduce(vcat, SDT.atoms(f_rules_negative))
f_atoms_positive = reduce(vcat, SDT.atoms(f_rules_positive))
f_feats_negative = srf[1].featurenames[
    unique(a.feature for a in SDT.informative_atoms(f_atoms_negative))]
f_feats_positive = srf[1].featurenames[
    unique(a.feature for a in SDT.informative_atoms(f_atoms_positive))]
f_scores = feature_scores(f_rules, SHUFFLE, SEED)
f_feats = [srf[1].featurenames[x.feature] for x in f_scores if x.score > x.chance]

# male
m_rules = SDT.listrules(srf[2])
m_rules_negative = filter(r -> r.outcome == 1, reduce(vcat, m_rules))
m_rules_positive = filter(r -> r.outcome == 2, reduce(vcat, m_rules))
m_atoms_negative = reduce(vcat, SDT.atoms(m_rules_negative))
m_atoms_positive = reduce(vcat, SDT.atoms(m_rules_positive))
m_feats_negative = srf[2].featurenames[
    unique(a.feature for a in SDT.informative_atoms(m_atoms_negative))]
m_feats_positive = srf[2].featurenames[
    unique(a.feature for a in SDT.informative_atoms(m_atoms_positive))]
m_scores = feature_scores(m_rules, SHUFFLE, SEED)
m_feats = [srf[2].featurenames[x.feature] for x in m_scores if x.score > x.chance]

# ---------------------------------------------------------------------------------------- #
#                                  negative vs positive                                    #
# ---------------------------------------------------------------------------------------- #
# The rules cannot tell what a feature says on its own: a condition only holds together
# with the others on its path. So direction and value come from the recordings: chosen on
# `train` (the datasets the model was trained on), checked on `test` (Crema-D, never seen).

# probability that a random positive recording has a higher value than a random negative
# one: 0.5 = no information, 1 = positive always higher, 0 = always lower. Ties count half.
function auc(x::AbstractVector, ispos::AbstractVector{Bool})
    neg = sort(x[.!ispos])
    wins = sum(x[ispos]) do v
        (searchsortedfirst(neg, v) - 1 + searchsortedlast(neg, v)) / 2
    end
    return wins / (count(ispos) * length(neg))
end

# mean of the shares of positive and of negative recordings that `x > cut ⇒ positive`
# (`x ≤ cut ⇒ positive` when `high` is false) gets right: 0.5 = coin toss
function balanced_accuracy(x::AbstractVector, ispos::AbstractVector{Bool}, cut::Real, high::Bool)
    hit = (x .> cut) .== high
    return (mean(hit[ispos]) + mean(.!hit[.!ispos])) / 2
end

# One row for each of the `n` best features of `model` (`bestfeatures`), in that order:
# - `positive`: the side of `cut` that points to positive, the other points to negative;
# - `cut`: suggested value in real units, the bin edge with the best balanced accuracy on
#   `train`;
# - `train_auc`, `test_auc`: how well the feature alone separates the classes in the
#   direction seen on `train`, 0.5 = not at all, < 0.5 on `test` = direction reversed;
# - `test_acc`: balanced accuracy of `cut` on `test`.
# The features are chosen and ranked by the model alone, so `test` only checks them.
function feature_cuts(model, edges, train, test, n)
    train_pos, test_pos = train.y .== "positive", test.y .== "positive"

    return map(bestfeatures(model, n)) do feature
        j = findfirst(==(feature), model.featurenames)
        x, xt = train.X[:, j], test.X[:, j]
        a = auc(x, train_pos)
        high = a ≥ 0.5
        cut = argmax(c -> balanced_accuracy(x, train_pos, c, high), edges[j][1:end-1])
        at = auc(xt, test_pos)
        (;
            feature, positive=high ? '>' : '≤', cut,
            train_auc=high ? a : 1 - a, test_auc=high ? at : 1 - at,
            test_acc=balanced_accuracy(xt, test_pos, cut, high)
        )
    end
end

features = deserialize(joinpath(features_dir, "angry_emo_features.jls"))

f_cuts = feature_cuts(srf[1], edges[1], features.data["female"]..., NBEST)
m_cuts = feature_cuts(srf[2], edges[2], features.data["male"]..., NBEST)

# informative: separates the classes on both the training datasets and Crema-D
f_informative = filter(c -> min(c.train_auc, c.test_auc) ≥ 0.65, f_cuts)
# "ltas_0_500"
# "alpha_ratio"
# "ltas_slope"
# "ltas_2000_4000"
# "median_f0"
# "ltas_500_1000"
# "ltas_1000_2000"
m_informative = filter(c -> min(c.train_auc, c.test_auc) ≥ 0.65, m_cuts)
# "ltas_slope"
# "alpha_ratio"
# "median_f0"
# "ltas_2000_4000"
# "ltas_slope_0_500"
# "hammarberg"

# ---------------------------------------------------------------------------------------- #
#                                       extraction                                         #
# ---------------------------------------------------------------------------------------- #
# cfg = LumenConfig(; float_resolution=Float32)
# female_rules = lumen_shannon(cfg, srf[1])
# male_rules = lumen_shannon(cfg, srf[2])

mkpath(rules_dir)
name = "angry_rules_scored"
rules_file = joinpath(rules_dir, name * ".jls")
serialize(rules_file, (; f_informative, m_informative))
println("saved model to $rules_file")
