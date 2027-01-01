# ---------------------------------------------------------------------------------------- #
#                                    spectrum interface                                    #
# ---------------------------------------------------------------------------------------- #
# What generic code may ask of an `AbstractAudioSpectrum` without knowing its type. All of it
# is internal. Code that knows the concrete type reads the fields instead.
#
# The fallbacks below read the usual fields `setup`, `spec` and `parent`; a type that stores
# them elsewhere adds its own method next to its struct. Two functions have no fallback,
# because the answer depends on the type:
# - `get_data(s)`: the values with one row per frame, or a vector with one value per frame
# - `get_freq(s)`: the frequency of every bin or band, in Hz

# parameters the spectrum was computed with
@inline get_setup(s::AbstractAudioSpectrum) = s.setup
# sample rate of the source audio, in Hz
@inline get_sr(s::AbstractAudioSpectrum) = get_setup(s).sr
# values as stored, not a copy: `frames × bins` for `Stft` and `LinSpec`, `bands × frames`
# for the others
@inline get_spec(s::AbstractAudioSpectrum) = s.spec
# what the spectrum was computed from
@inline get_parent(s::AbstractAudioSpectrum) = s.parent
# raw energy of every frame, asked up the parent chain to the `Frames`
@inline get_energy(s::AbstractAudioSpectrum) = get_energy(get_parent(s))
# normalization (`Power` or `Magnitude`) of the front end
@inline get_spectrum(s::AbstractAudioSpectrum) = get_spectrum(get_parent(s))

# The same for a filterbank: weights (`bands × bins`) and band centres in Hz.
@inline get_data(f::AbstractFBank) = f.fbank
@inline get_freq(f::AbstractFBank) = f.freq
