using Test
using AudioTools
const AT = AudioTools

using BenchmarkTools
using InteractiveUtils

test_files_dir() = joinpath(dirname(@__FILE__), "..", "test_files")
test_file(filename) = joinpath(test_files_dir(), filename)

wav_file = test_file("test.wav")

audiofile = AT.AudioFile(wav_file; sr=8000, norm=false)
x32 = get_data(audiofile)
sr = get_sr(audiofile)

AT.PitchTrack(x32, sr, Rapt; n_cands=10)

# ---------------------------------------------------------------------------------------- #
#                                     type stability                                       #
# ---------------------------------------------------------------------------------------- #
# Run in the REPL: non-concrete types are highlighted in red (Any, abstract types) or
# yellow (small Unions, usually harmless: iteration protocol, `findfirst`).
T = eltype(x32)

# same analysis geometry as `_calc_pitch` with its default keyword arguments
fmin, fmax = 50, 400
winstep    = round(Int, 0.01 * sr)
window     = round(Int, 0.0075 * sr)
corrsize   = max(4, window)
kmax       = ceil(Int, sr / fmin)
decim      = max(1, round(Int, sr / (4 * fmax)))
nds        = max(4, round(Int, corrsize / decim))
order      = min(40, round(Int, 2 + sr * 0.001))
statsize   = round(Int, 0.030 * sr)
span       = corrsize + kmax + 2
pad        = 2 * (span + statsize + round(Int, 0.020 * sr)) + 20decim

# inputs for the helpers, built like inside `_calc_pitch`
xpad   = AT._padded(x32, length(x32), pad)
xds    = AT._digitalfilter(xpad, decim)
y      = zeros(T, span)
cs     = zeros(T, span + 1)
start  = pad + 1 - corrsize ÷ 2
efloor = floatmin(T)
hwin   = T.(AT.hanning(statsize))
r, _   = AT._win_autocorr(xpad, start, statsize, hwin, order, T(0.4))
lpc_b, err = AT._levinson(r, order)

# entry point: only shows the keyword-sorting wrapper
@code_warntype AT.PitchTrack(x32, sr, Rapt; n_cands=10)

# the real body of `_calc_pitch` (where all the work happens)
calc_pitch_body = Base.bodyfunction(which(AT._calc_pitch, (Type{Rapt}, typeof(x32), Int)))
@code_warntype calc_pitch_body(
    fmin, fmax, winstep, window,
    0.3, 0.3, 0.02, 0.005, 0.5, 0.5, 0.0, 0.35, 20,   # cand_thresh … n_cands (defaults)
    AT._calc_pitch, Rapt, x32, sr
)

# helpers
@code_warntype AT._check_args(sr, fmin, fmax, winstep, window, T(0.3), 20)
@code_warntype AT._padded(x32, length(x32), pad)
@code_warntype AT._digitalfilter(xpad, decim)
@code_warntype AT._load_span!(y, cs, xpad, start, span, corrsize)
@code_warntype AT._nccf(y, cs, corrsize, kmax ÷ 2, efloor)
@code_warntype AT._parabolic(T(0.2), T(0.9), T(0.3))
@code_warntype AT._win_autocorr(xpad, start, statsize, hwin, order, T(0.4))
@code_warntype AT._levinson(r, order)
@code_warntype AT._itakura_ratio(lpc_b, r, err)
@code_warntype AT.PitchTrack(zeros(T, 3), falses(3) |> Vector{Bool}, zeros(T, 3))