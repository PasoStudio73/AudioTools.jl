# cepstral column names, prefixed by the cepstrum type, base coefficients first then each
# delta order: mfcc1..mfccN, dmfcc1..dmfccN, ddmfcc1..ddmfccN, ... (gtcc1.. for Gtcc)
@inline function get_cepstrum_names(f::FeatureSetup)
    c = lowercase(string(nameof(get_cepstrum(f))))
    String[repeat("d", k) * "$c$i" for k in 0:f.deltas for i in 1:f.ncoeffs]
end

# column name of a spectral descriptor: `AudioTools.Centroid` -> "centroid"
@inline spectral_name(s::Type{<:AudioTools.AbstractSpectral}) = lowercase(string(nameof(s)))

@inline get_spectral_names(f::FeatureSetup) = 
    String[spectral_name(S) for S in get_spectrals(f)]

@inline get_formant_names(f::FeatureSetup) = String["f$i" for i in 1:f.nformants]

@inline get_voice_quality_names(f::FeatureSetup) =
    f.voice_quality ? copy(VOICE_QUALITY_NAMES) : String[]