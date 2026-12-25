using SoleDecisionTrees
using SolePostHoc

using Serialization

# ---------------------------------------------------------------------------------------- #
#                            directories and file locations                                #
# ---------------------------------------------------------------------------------------- #
model_dir = joinpath(@__DIR__, "models")
rules_dir = joinpath(@__DIR__, "rules")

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
#                                       extraction                                         #
# ---------------------------------------------------------------------------------------- #
cfg = LumenConfig(; float_resolution=Float32)
female_rules = lumen_shannon(cfg, srf[1])
male_rules = lumen_shannon(cfg, srf[2])

mkpath(rules_dir)
name = "angry_emo_rules"
rules_file = joinpath(rules_dir, name * ".jls")
serialize(rules_file, (; female_rules, male_rules))
println("saved model to $rules_file")