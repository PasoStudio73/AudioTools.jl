using SoleDecisionTrees
using SolePostHoc

using Random
using Serialization
using Statistics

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
#                                         atoms                                            #
# ---------------------------------------------------------------------------------------- #
# one condition of a rule, e.g. `ltas_0_500 < 23.5`; `op` is '<' or '≥'
struct RuleAtom
    feature::String
    op::Char
    threshold::Float32
end

Base.show(io::IO, a::RuleAtom) = print(io, a.feature, " ", a.op, " ", a.threshold)

# the names of the features present in `atoms`, in order of first appearance
Base.unique(atoms::Vector{RuleAtom}) = unique(a.feature for a in atoms)

# the same condition with the other operator: `x < 10` ↔ `x ≥ 10`
opposite(a::RuleAtom) = RuleAtom(a.feature, a.op == '<' ? '≥' : '<', a.threshold)

# drop the atoms whose opposite is also in `atoms`: together they cover every value,
# so they say nothing. A feature with no atom left is uninformative.
function informative_atoms(atoms::Vector{RuleAtom})
    present = Set(atoms)
    return filter(a -> opposite(a) ∉ present, atoms)
end

# Score how differently the negative and the positive rules use each feature, best first.
# At every threshold `t`, `d` is the share of `≥ t` atoms among the positive rules minus
# the same share among the negative ones. Per feature, over its thresholds:
# - `score`: weighted mean of `|d|`, from 0 (both classes use the same sides) to 1
#   (opposite sides);
# - `trend`: weighted mean of `d`; > 0 when high values point to positive, < 0 when they
#   point to negative, near 0 with a high `score` when it depends on the threshold.
# The weight `nneg * npos / (nneg + npos)` keeps rarely used thresholds from dominating;
# a threshold used by one class only has weight 0.
function feature_scores(negative::Vector{RuleAtom}, positive::Vector{RuleAtom})
    # (feature, threshold) => [neg <, neg ≥, pos <, pos ≥]
    counts = Dict{Tuple{String,Float32},Vector{Int}}()
    for (offset, atoms) in ((0, negative), (2, positive)), a in atoms
        c = get!(() -> zeros(Int, 4), counts, (a.feature, a.threshold))
        c[offset + (a.op == '<' ? 1 : 2)] += 1
    end

    # feature => [sum of weights, weighted sum of |d|, weighted sum of d]
    sums = Dict{String,Vector{Float64}}()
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

# the atoms of a rule, root first
rule_atoms(rule) = [
    RuleAtom(c.featurename, c.less ? '<' : '≥', c.threshold)
    for c in rule.conditions
]

# Score the features of a forest, given its rules tree by tree (`listrules(forest)`), and
# compare each score with chance. Sparse features score high by luck alone, so raw scores
# are not comparable between features: `chance` is the 95th percentile of the feature's
# score when the labels are shuffled among the rules of each tree. Only `score > chance`
# is evidence that the feature separates the classes. Sorted by `score - chance`.
function feature_scores(trees::Vector{<:Vector}; nshuffles::Int=200, seed::Int=42)
    rng = Xoshiro(seed)
    atoms = rule_atoms.(reduce(vcat, trees))
    labels = [[r.label == "negative" for r in rules] for rules in trees]

    score(isneg) = feature_scores(reduce(vcat, atoms[isneg]), reduce(vcat, atoms[.!isneg]))

    shuffled = Dict{String,Vector{Float64}}()
    for _ in 1:nshuffles, x in score(reduce(vcat, shuffle.(Ref(rng), labels)))
        push!(get!(() -> Float64[], shuffled, x.feature), x.score)
    end

    scores = [
        (; x.feature, x.score, chance=quantile(shuffled[x.feature], 0.95), x.trend)
        for x in score(reduce(vcat, labels))
    ]
    return sort!(scores; by=x -> x.chance - x.score)
end

# ---------------------------------------------------------------------------------------- #
#                                        inspect                                           #
# ---------------------------------------------------------------------------------------- #
# female
f_rules = listrules(srf[1])
f_rules_negative = filter(r -> r.label == "negative", reduce(vcat, f_rules))
f_rules_positive = filter(r -> r.label == "positive", reduce(vcat, f_rules))
f_atoms_negative = reduce(vcat, rule_atoms.(f_rules_negative))
f_atoms_positive = reduce(vcat, rule_atoms.(f_rules_positive))
f_feats_negative = unique(informative_atoms(f_atoms_negative))
f_feats_positive = unique(informative_atoms(f_atoms_positive))
f_scores = feature_scores(f_rules)
f_feats = [x.feature for x in f_scores if x.score > x.chance]

# male
m_rules = listrules(srf[2])
m_rules_negative = filter(r -> r.label == "negative", reduce(vcat, m_rules))
m_rules_positive = filter(r -> r.label == "positive", reduce(vcat, m_rules))
m_atoms_negative = reduce(vcat, rule_atoms.(m_rules_negative))
m_atoms_positive = reduce(vcat, rule_atoms.(m_rules_positive))
m_feats_negative = unique(informative_atoms(m_atoms_negative))
m_feats_positive = unique(informative_atoms(m_atoms_positive))
m_scores = feature_scores(m_rules)
m_feats = [x.feature for x in m_scores if x.score > x.chance]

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

# One row per feature, most informative first:
# - `positive`: the side of `cut` that points to positive, the other points to negative;
# - `cut`: suggested value in real units, the bin edge with the best balanced accuracy on
#   `train`;
# - `train_auc`, `test_auc`: how well the feature alone separates the classes in the
#   direction seen on `train`, 0.5 = not at all, < 0.5 on `test` = direction reversed;
# - `test_acc`: balanced accuracy of `cut` on `test`.
# Sorted by the worse of the two AUCs, so a feature must work on both to rank high.
function feature_cuts(featurenames, edges, train, test)
    train_pos, test_pos = train.y .== "positive", test.y .== "positive"

    cuts = map(eachindex(featurenames)) do j
        x, xt = train.X[:, j], test.X[:, j]
        a = auc(x, train_pos)
        high = a ≥ 0.5
        cut = argmax(c -> balanced_accuracy(x, train_pos, c, high), edges[j][1:end-1])
        at = auc(xt, test_pos)
        (;
            feature=featurenames[j], positive=high ? '>' : '≤', cut,
            train_auc=high ? a : 1 - a, test_auc=high ? at : 1 - at,
            test_acc=balanced_accuracy(xt, test_pos, cut, high)
        )
    end
    return sort!(cuts; by=c -> -min(c.train_auc, c.test_auc))
end

features = deserialize(joinpath(features_dir, "angry_emo_features.jls"))
for i in eachindex(gender)
    # the features must be the ones the model was trained on
    @assert features.featurenames == srf[i].featurenames
    @assert Float32.(vec(maximum(features.data[gender[i]].train.X; dims=1))) ≈ last.(edges[i])
end

f_cuts = feature_cuts(srf[1].featurenames, edges[1], features.data["female"]...)
m_cuts = feature_cuts(srf[2].featurenames, edges[2], features.data["male"]...)

# informative: separates the classes on both the training datasets and Crema-D
f_informative = filter(c -> min(c.train_auc, c.test_auc) ≥ 0.65, f_cuts)
m_informative = filter(c -> min(c.train_auc, c.test_auc) ≥ 0.65, m_cuts)

# ---------------------------------------------------------------------------------------- #
#                                       extraction                                         #
# ---------------------------------------------------------------------------------------- #
# cfg = LumenConfig(; float_resolution=Float32)
# female_rules = lumen_shannon(cfg, srf[1])
# male_rules = lumen_shannon(cfg, srf[2])

# mkpath(rules_dir)
# name = "angry_emo_rules"
# rules_file = joinpath(rules_dir, name * ".jls")
# serialize(rules_file, (; female_rules, male_rules))
# println("saved model to $rules_file")