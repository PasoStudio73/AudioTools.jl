# ---------------------------------------------------------------------------------------- #
#            emotion on windows: what window_features, _train and _rules have in common    #
# ---------------------------------------------------------------------------------------- #
# model_train.jl and rules_extraction.jl measure whole recordings, once each. A service that
# listens in realtime measures the last 2 s, over and over: the window_* scripts train and
# choose rules on that, and add how the voice moves (`voice_dynamics`): sudden changes of
# pitch, speed of the speech, how clean the voice is. Run them in this order:
#
#   julia -t auto window_features.jl     features/window_features.jls
#   julia -t auto window_train.jl        models/window_emo_{female,male}.jls
#   julia window_rules.jl                rules/angry_rules_windows.toml
#
# EMOTION_DATASET: the folder of the recordings, `dataset` next to this file by default.
# EMOTION_OUT: where features/, models/ and rules/ are written, this folder by default.

const DATASET_DIR = get(ENV, "EMOTION_DATASET", joinpath(@__DIR__, "dataset"))
const OUT_DIR = get(ENV, "EMOTION_OUT", @__DIR__)
const FEATURES_FILE = joinpath(OUT_DIR, "features", "window_features.jls")
const MODELS_DIR = joinpath(OUT_DIR, "models")
const RULES_FILE = joinpath(OUT_DIR, "rules", "angry_rules_windows.toml")

const SR = 16000
const WINDOW = 2.0      # seconds of speech of one window, as in the service
const HOP = 1.0         # seconds between two windows

const GENDERS = ["female", "male"]
const TRAIN_SETS = Dict(
    "female" => ["EmoDB", "Ravdess", "Tess"],
    "male" => ["EmoDB", "Ravdess", "Savee"]
)
const TEST_SET = "Crema-D"      # no model is trained and no number is chosen on it

# Families of evidence: features that say the same thing in different ways. A service should
# count the families that agree, not the features: the five of the spectral balance move
# together whenever the high frequencies get louder, whatever the reason.
const FAMILIES = [
    "spectral_balance" => ["ltas_slope", "hammarberg", "alpha_ratio", "ltas_slope_0_500",
        "ltas_slope_500_1500", "ltas_0_500", "ltas_500_1000", "ltas_1000_2000",
        "ltas_2000_4000"],
    "pitch_level" => ["median_f0"],
    "pitch_dynamics" => ["pitch_jumps", "pitch_speed", "pitch_range"],
    "rhythm" => ["speech_change", "intensity_change"],
    # not evidence of anger: evidence that the spectral balance has another explanation
    "hoarseness" => ["cpp"],
]
family_of(feature) = (i = findfirst(f -> feature in last(f), FAMILIES);
    i === nothing ? "" : first(FAMILIES[i]))
