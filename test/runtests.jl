using AudioTools
using Test

println("Julia version: ", VERSION)

test_suites = [
    ("Audio I/O", "audio.jl"),
    ("Spectral", ["spectral.jl"]),
    ("Windows", "windows.jl"),
    ("Scales", "utils/scale.jl"),
    ("Normalization", "utils/norm.jl"),
    ("Domain", "utils/domain.jl"),
    ("Frames", "frames.jl"),
    ("STFT", "stft.jl"),
    ("Interface", "interface.jl"),
    ("FilterBanks", ["utils/scale.jl"]),
    ("Lin Spec", "lin_spec.jl"),
    ("Loudness", "loudness.jl"),
    ("Pitch", ["prosody/pitch_timedomain.jl", "prosody/pitch_spectral.jl", 
        "prosody/rapt.jl", "prosody/voice.jl", "prosody/rhythm.jl",
        "prosody/pitch_praat.jl", "prosody/pitch_dynamics.jl",
        "prosody/voice_dynamics.jl"]),
    ("Voice quality", ["statistics/period_marks.jl", "statistics/jitter.jl",
        "statistics/shimmer.jl", "statistics/praat_perturbation.jl",
        "statistics/formants_praat.jl", "statistics/harmonicity_praat.jl",
        "statistics/intensity_praat.jl", "statistics/ltas_praat.jl",
        "statistics/gne_praat.jl", "statistics/lpc_praat.jl",
        "statistics/cpp.jl",
        "statistics/voice_quality.jl"]),
    # ("Mel Spec", ["mel_spec.jl",]),
    # ("Bark Spec", ["bark_spec.jl",]),
    # ("Erb Spec", ["erb_spec.jl",]),
    ("Mfcc", ["utils/dct.jl", "utils/energy.jl", "utils/rectifier.jl", "mfcc.jl",]),
    # ("Gtcc", ["gtcc.jl",]),
    # ("Pipeline", ["pipeline.jl"]),
    # ("Mfcc variants", ["mfcc_variants.jl"]),
    # ("Features", ["features.jl"]),
    # ("Signal utils", ["signal.jl"]),
    # ("Plots", ["plots.jl"]),
    # ("Allocations", ["allocations.jl"]),
    # ("audioFlux filterbanks", ["af_fbank.jl"]),
    # ("CQT", ["cqt.jl"]),
    # ("Transforms", ["transforms.jl"]),
    # ("Complex STFT and reassignment", ["reassign.jl"]),
    # ("Wavelets and synchrosqueezing", ["cwt_af.jl"]),
    # ("Discrete wavelets", ["dwt.jl"]),
    # ("Cohen class and adaptive decompositions", ["adaptive.jl"]),
    # ("audioFlux spectral descriptors", ["spectral_af.jl"]),
    # ("audioFlux features", ["af_features.jl"]),
    # ("Pitch estimators", ["pitch_af.jl"]),
    # ("Novelty onsets", ["onset_af.jl"]),
    # ("HPSS signals", ["hpss_af.jl"]),
    # ("NMF", ["nmf_af.jl"]),
    # ("HMM and Viterbi", ["hmm_af.jl"]),
    # ("Harmonic count", ["harmonic_af.jl"]),
    # ("Time stretch and pitch shift", ["stretch_af.jl"]),
    # ("DSP utilities", ["dsp_af.jl"]),
]

@testset "Audio911.jl" begin
    for test in test_suites
        name = test[1]
        list = test[2]
        println("\n" * ("#"^50))
        foreach(include, list isa AbstractString ? [list] : list)
    end
    println()
end
