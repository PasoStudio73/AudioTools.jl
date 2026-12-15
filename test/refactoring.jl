using Test
using AudioTools

using BenchmarkTools

sr = 16000
base_dir = joinpath(@__DIR__, "test_files")
file = "spectral_test.wav"

audio = AudioTools.AudioFile(joinpath(base_dir, file); sr, resolution=Float32, norm=true)
pitch = PitchTrack(audio, Rapt; winsize=512, winstep=256)
stft = Stft(audio; winsize=512, winstep=256, nfft=512)

min_correlation = 0.45
lag_range = (0.8, 1.2)

data = get_data(audio)

f0 = get_f0(pitch)
voiced = get_voiced(pitch)

f0_voiced = @view f0[voiced]
winstep = get_winstep(pitch.setup)
frames = AudioTools._voiced_stretches(voiced)

function _next_period(
    y::AbstractVector,
    t::Int,
    P::Float64,
    dir::Int,
    lag_lo::Float64,
    lag_hi::Float64,
    min_corr::Float64,
    r::Vector{Float64}
)
    h = max(1, round(Int, P / 2))
    Lmin = max(2, ceil(Int, lag_lo * P))
    Lmax = max(Lmin, floor(Int, lag_hi * P))
    far = t + dir * (Lmax + 1)
    (t - h >= 1 && t + h <= length(y) && far - h >= 1 && far + h <= length(y)) ||
        return nothing
    # lags Lmin-1 .. Lmax+1, so that the best one in Lmin..Lmax has both neighbours
    resize!(r, Lmax - Lmin + 3)
    for (i, L) in enumerate(Lmin-1:Lmax+1)
        r[i] = _window_correlation(y, t, t + dir * L, h)
    end
    j = argmax(view(r, 2:length(r)-1)) + 1
    r[j] >= min_corr || return nothing
    a, b, c = r[j-1], r[j], r[j+1]
    d = a - 2b + c
    L = Lmin - 2 + j
    return L, d < 0 ? L + 0.5 * (a - c) / d : Float64(L)
end