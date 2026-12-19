# ---------------------------------------------------------------------------------------- #
#                                   experiment setup                                       #
# ---------------------------------------------------------------------------------------- #
struct ExperimentSetup{T<:AbstractFloat}
    sr::Int
    offset::Int
    seed::Int
    train_length::Int
    max_segs_per_speaker::Int
    positive::String
    neg_ratio::Float64

    function ExperimentSetup(
        sr::Int;
        offset::Int=44,
        seed::Int=42,
        train_length::Int=4,
        max_segs_per_speaker::Int=10,
        positive::String="",
        neg_ratio::Real=1.0,
        resolution::Type=Float32
    )
        # TODO check arguments
        neg_ratio > 0 || throw(ArgumentError("neg_ratio must be positive, got $neg_ratio"))

        new{resolution}(
            sr,
            offset,
            seed,
            sr * train_length,
            max_segs_per_speaker,
            positive,
            Float64(neg_ratio)
        )
    end
end

Base.eltype(::ExperimentSetup{T}) where {T} = T

@inline get_sr(s::ExperimentSetup) = s.sr
@inline get_offset(s::ExperimentSetup) = s.offset
@inline get_seed(s::ExperimentSetup) = s.seed
@inline get_train_length(s::ExperimentSetup) = s.train_length
@inline get_train_duration(s::ExperimentSetup) = s.train_length / s.sr
@inline get_max_segs_per_speaker(s::ExperimentSetup) = s.max_segs_per_speaker
@inline get_positive(s::ExperimentSetup) = s.positive
@inline get_neg_ratio(s::ExperimentSetup) = s.neg_ratio

function Base.show(io::IO, s::ExperimentSetup{T}) where T
    print(io, "ExperimentSetup{$T}(sr=$(s.sr) Hz, offset=$(s.offset), seed=$(s.seed), " *
        "train_length=$(s.train_length), max_segs_per_speaker=$(s.max_segs_per_speaker), " *
        "positive=\"$(s.positive)\", neg_ratio=$(s.neg_ratio))")
end

function Base.show(io::IO, ::MIME"text/plain", s::ExperimentSetup{T}) where T
    println(io, "ExperimentSetup{$T}")
    println(io, "    Sample rate:  $(s.sr) Hz")
    println(io, "    Offset:       $(s.offset)")
    println(io, "    Seed:         $(s.seed)")
    println(io, "    Train length: $(s.train_length) samples " *
        "($(round(get_train_duration(s), digits=3)) s)")
    println(io, "    Max segs/spk: $(s.max_segs_per_speaker == 0 ? "unlimited" :
        s.max_segs_per_speaker)")
    println(io, "    Positive:     $(isempty(s.positive) ? "none" : s.positive)")
    print(io,   "    Neg ratio:    $(s.neg_ratio) negatives per positive")
end
