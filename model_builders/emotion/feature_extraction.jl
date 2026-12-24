using SoleDecisionTrees
using SolePostHoc

using Serialization

# ---------------------------------------------------------------------------------------- #
#                            directories and file locations                                #
# ---------------------------------------------------------------------------------------- #
model_dir = joinpath(@__DIR__, "models")

gender = ["female", "male"]

n = length(gender)
sdt = Vector{SoleRandomForest{Hellinger,Float32}}(undef, n)
edges = Vector{Vector{Vector{Float32}}}(undef, n)

for i in eachindex(gender)
    name = "angry_emo_$(gender[i])"
    path = joinpath(model_dir, name * ".jls")
    m = deserialize(path)

    sdt[i] = m.sdt
    edges[i] = m.edges
end