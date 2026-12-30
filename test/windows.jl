using Test
using AudioTools
const AT = AudioTools
const DSP = AT.DSP # a dependency of AudioTools, not of the test target

# ---------------------------------------------------------------------------------------- #
#                                   reference formulas                                     #
# ---------------------------------------------------------------------------------------- #
# Closed forms of the symmetric windows of length n, written out independently of
# windows.jl, with x = k/(n-1) for k = 0 … n-1 (MATLAB / textbook definitions).
xs(n) = (0:n-1) ./ (n - 1)

# modified Bessel function of the first kind, order 0 (power series), for the Kaiser window
besseli0(x) = sum((x / 2)^(2k) / factorial(big(k))^2 for k in 0:60) |> Float64

const REFERENCES = Dict(
    Rect => n -> ones(n),
    Hanning => n -> (x=xs(n); @. 0.5 - 0.5cospi(2x)),
    Hamming => n -> (x=xs(n); @. 0.54 - 0.46cospi(2x)),
    Cosine => n -> (x=xs(n); @. sinpi(x)),
    Lanczos => n -> (x=xs(n); @. sinc(2x - 1)),
    Bartlett => n -> (x=xs(n); @. 1 - abs(2x - 1)),
    BartlettHann => n -> (x=xs(n); @. 0.62 - 0.48abs(x - 0.5) - 0.38cospi(2x)),
    Blackman => n -> (x=xs(n); @. 0.42 - 0.5cospi(2x) + 0.08cospi(4x)),
    Povey => n -> (x=xs(n); @. (0.5 - 0.5cospi(2x))^0.85),
    Bohman => n -> [(1 - abs(v)) * cospi(abs(v)) + sinpi(abs(v)) / π for v in 2xs(n) .- 1],
    # MATLAB triang: the ends do not reach zero
    Triang       => n -> isodd(n) ?
        [1 - abs(2k - (n - 1)) / (n + 1) for k in 0:n-1] :
        [1 - abs(2k - (n - 1)) / n for k in 0:n-1],
)
kaiser_ref(n, β) = [besseli0(β * sqrt(1 - v^2)) / besseli0(β) for v in 2xs(n) .- 1]
gauss_ref(n, α) = [exp(-0.5 * (α * (k - (n - 1) / 2) / ((n - 1) / 2))^2) for k in 0:n-1]

const ALL_WINDOWS = (Rect, Hanning, Hamming, Cosine, Lanczos, Triang, Bartlett,
    BartlettHann, Blackman, Povey, Point, Bohman, Kaiser, Gauss, Kaiser{8.0}, Gauss{4.0})

# ---------------------------------------------------------------------------------------- #
#                                          tests                                           #
# ---------------------------------------------------------------------------------------- #
@testset "windows" begin
    @testset "window types" begin
        for W in ALL_WINDOWS
            @test W <: AT.AbstractWindow
        end
        @test Kaiser{8.0} <: Kaiser
        @test Gauss{4.0} <: Gauss
    end

    @testset "closed forms, n = $n" for n in (7, 8, 64, 65)
        for (W, ref) in REFERENCES
            @test AT.make_window(Float64, W, n, false) ≈ ref(n) atol = 1e-12
        end
        @test AT.make_window(Float64, Kaiser, n, false) ≈ kaiser_ref(n, 5) atol = 1e-12
        @test AT.make_window(Float64, Kaiser{8.0}, n, false) ≈ kaiser_ref(n, 8) atol = 1e-12
        @test AT.make_window(Float64, Gauss, n, false) ≈ gauss_ref(n, 2.5) atol = 1e-12
        @test AT.make_window(Float64, Gauss{4.0}, n, false) ≈ gauss_ref(n, 4) atol = 1e-12
    end

    @testset "matches DSP.jl" begin
        n = 33
        for (W, f) in (
            (Rect, DSP.rect), (Hanning, DSP.hanning), (Hamming, DSP.hamming),
            (Cosine, DSP.cosine), (Lanczos, DSP.lanczos), (Triang, DSP.triang),
            (Bartlett, DSP.bartlett), (BartlettHann, DSP.bartlett_hann),
            (Blackman, DSP.blackman)
        )
            @test AT.make_window(Float64, W, n, false) == f(n)
        end
        # DSP's shape parameters differ: α = β/π for kaiser, σ = 1/(2α) for gaussian
        @test AT.make_window(Float64, Kaiser{8.0}, n, false) ≈ DSP.kaiser(n, 8 / π)
        @test AT.make_window(Float64, Gauss{4.0}, n, false) ≈ DSP.gaussian(n, 1 / 8)
    end

    @testset "default shape parameters" begin
        n = 101
        @test AT.make_window(Float64, Kaiser, n, true) ==
            AT.make_window(Float64, Kaiser{5.0}, n, true)
        @test AT.make_window(Float64, Gauss, n, true) ==
            AT.make_window(Float64, Gauss{2.5}, n, true)
        # an integer parameter gives the same window
        @test AT.make_window(Float64, Kaiser{5}, n, true) ≈
            AT.make_window(Float64, Kaiser, n, true)
        # a larger α gives a narrower Gaussian, a larger β a narrower Kaiser
        @test sum(AT.make_window(Float64, Gauss{4.0}, n, false)) <
            sum(AT.make_window(Float64, Gauss{2.5}, n, false))
        @test sum(AT.make_window(Float64, Kaiser{8.0}, n, false)) <
            sum(AT.make_window(Float64, Kaiser{5.0}, n, false))
    end

    @testset "point and bohman" begin
        @test AT.make_window(Float64, Point, 5, false) == [0, 0, 1, 0, 0]
        @test AT.make_window(Float64, Point, 4, false) == [0, 1, 0, 0] # left of the centre
        b = AT.make_window(Float64, Bohman, 9, false)
        @test b[1] ≈ 0 atol = 1e-15
        @test b[end] ≈ 0 atol = 1e-15
        @test b[5] ≈ 1
    end

    @testset "symmetric (periodic=false)" begin
        for W in ALL_WINDOWS, n in (16, 17)
            # centre sample of an even length is not mirrored
            W === Point && iseven(n) && continue
            w = AT.make_window(Float64, W, n, false)
            @test w ≈ reverse(w)
        end
    end

    @testset "periodic (periodic=true)" begin
        for W in ALL_WINDOWS, n in (16, 17)
            @test AT.make_window(Float64, W, n, true) ==
                AT.make_window(Float64, W, n + 1, false)[1:n]
        end
        # a periodic Hann window sums to a constant over frames overlapping by half
        n = 64
        w = AT.make_window(Float64, Hanning, n, true)
        @test all(≈(1), w[1:n÷2] .+ w[n÷2+1:end])
        # the symmetric one does not
        ws = AT.make_window(Float64, Hanning, n, false)
        @test !all(≈(1), ws[1:n÷2] .+ ws[n÷2+1:end])
    end

    @testset "peak at the centre" begin
        for W in ALL_WINDOWS
            W === Rect && continue
            w = AT.make_window(Float64, W, 33, false)
            @test argmax(w) == 17
            @test w[17] ≈ 1
            @test all(≤(1 + 1e-12), w)
        end
    end

    @testset "length 1" begin
        # Povey and Bohman divide by n - 1: no NaN for a single sample
        for W in ALL_WINDOWS, periodic in (false, true)
            w = AT.make_window(Float64, W, 1, periodic)
            @test length(w) == 1
            @test all(isfinite, w)
        end
        @test AT.make_window(Float64, Povey, 1, false) == [1.0]
        @test AT.make_window(Float64, Bohman, 1, false) == [1.0]
    end

    @testset "element type" begin
        for W in ALL_WINDOWS, T in (Float32, Float64)
            w = @inferred AT.make_window(T, W, 32, true)
            @test w isa Vector{T}
            @test length(w) == 32
        end
        @test AT.make_window(Float32, Hamming, 32, true) ≈
            AT.make_window(Float64, Hamming, 32, true)
    end

    @testset "errors" begin
        @test_throws ArgumentError AT.make_window(Float32, Hanning, 0, true)
        @test_throws ArgumentError AT.make_window(Float32, Hanning, -4, false)
        @test_throws MethodError AT.make_window(Float32, DSP.hanning, 32, true)
        @test_throws MethodError AT.make_window(Float32, Float64, 32, true)
        @test_throws MethodError AT.make_window(Int, Hanning, 32, true)
    end
end
