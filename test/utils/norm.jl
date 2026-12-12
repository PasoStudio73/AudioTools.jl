using Test
using AudioTools
const AT = AudioTools

const ALL_NORMS = (Bandwidth, Area, NoNorm)

# triangular filterbank written out by hand: band k rises from edges[k] to a peak of 1
# at edges[k+1] and falls to edges[k+2], sampled on `grid` (Hz); bw = upper - lower edge
function triangles(::Type{T}, edges, grid) where T
    nb = length(edges) - 2
    fb = zeros(T, nb, length(grid))
    for k in 1:nb, (j, f) in enumerate(grid)
        lo, c, hi = edges[k], edges[k+1], edges[k+2]
        fb[k, j] = lo ≤ f ≤ c ? (f - lo) / (c - lo) : c < f ≤ hi ? (hi - f) / (hi - c) : 0
    end
    bw = T[edges[k+2] - edges[k] for k in 1:nb]
    return fb, bw
end

# a small filterbank with known weights; band 3 is empty
const FB0 = [0.0 1.0 0.0 0.0
             0.0 0.5 1.0 0.5
             0.0 0.0 0.0 0.0]
const BW0 = [200.0, 400.0, 100.0]

@testset "norm" begin
    @testset "norm types" begin
        for N in ALL_NORMS
            @test N <: AT.AbstractNormalization
        end
        # the spectral bandwidth descriptor is BandwidthSpec: no clash with Bandwidth
        @test !(BandwidthSpec <: AT.AbstractNormalization)
        @test AT.FBankSetup{Float64}(16000).norm === Bandwidth
    end

    @testset "weights" begin
        @test AT.norm_weights(Bandwidth, FB0, BW0) == [100.0, 200.0, 50.0]
        @test AT.norm_weights(Area, FB0, BW0) == [1.0, 2.0, 0.0]
        @test AT.norm_weights(Area, FB0, BW0) isa Vector{Float64} # not a nbands x 1 matrix
    end

    @testset "Bandwidth" begin
        fb = copy(FB0)
        @test AT.normalize!(Bandwidth, fb, BW0) === fb # in place, returns its input
        @test fb == FB0 ./ [100, 200, 50]
    end

    @testset "Area" begin
        fb = copy(FB0)
        @test AT.normalize!(Area, fb, BW0) === fb
        @test fb[1, :] == FB0[1, :]
        @test fb[2, :] == FB0[2, :] ./ 2
        @test sum(fb[1:2, :]; dims=2) ≈ [1, 1]
    end

    @testset "NoNorm" begin
        fb = copy(FB0)
        @test AT.normalize!(NoNorm, fb, BW0) === fb
        @test fb == FB0
    end

    @testset "empty band stays zero, $N" for N in ALL_NORMS
        fb = AT.normalize!(N, copy(FB0), BW0)
        @test all(isfinite, fb)
        @test all(iszero, fb[3, :])
        # a zero bandwidth does not give Inf or NaN either
        fb = AT.normalize!(N, copy(FB0), [200.0, 400.0, 0.0])
        @test all(isfinite, fb)
    end

    @testset "triangular filterbank, $T" for T in (Float32, Float64)
        df = 10
        grid = 0:df:4000
        edges = [100, 300, 600, 1000, 1500, 2100, 2800, 3600]
        fb0, bw = triangles(T, edges, grid)

        # a triangle of peak 1 and base bw has area bw/2 in Hz:
        # after Bandwidth every band has unit area in Hz
        fb = AT.normalize!(Bandwidth, copy(fb0), bw)
        @test vec(sum(fb; dims=2)) .* df ≈ ones(T, length(bw)) rtol = 1e-3
        # the peaks scale as 2/bw: narrow low bands are taller than wide high ones
        @test vec(maximum(fb; dims=2)) ≈ 2 ./ bw
        @test issorted(vec(maximum(fb; dims=2)); rev=true)

        # after Area every band sums to 1 over the grid bins
        fb = AT.normalize!(Area, copy(fb0), bw)
        @test vec(sum(fb; dims=2)) ≈ ones(T, length(bw))

        # the shape of every band is unchanged, only its scale
        for N in ALL_NORMS
            fb = AT.normalize!(N, copy(fb0), bw)
            @test fb isa Matrix{T}
            @test fb ./ maximum(fb; dims=2) ≈ fb0
        end
    end

    @testset "views and other matrices" begin
        # works on any AbstractMatrix, e.g. a view, and writes through it
        big = vcat(copy(FB0), ones(1, 4))
        v = @view big[1:3, :]
        AT.normalize!(Area, v, BW0)
        @test big[2, :] == FB0[2, :] ./ 2
        @test big[4, :] == ones(4) # untouched
    end

    @testset "errors" begin
        # one bandwidth per band
        @test_throws DimensionMismatch AT.normalize!(Bandwidth, copy(FB0), [1.0, 2.0])
        @test_throws DimensionMismatch AT.normalize!(Area, copy(FB0), [1.0, 2.0, 3.0, 4.0])
        # filterbank and bandwidths must share the element type
        @test_throws MethodError AT.normalize!(Area, Float32.(FB0), BW0)
        # not a normalization type
        @test_throws MethodError AT.normalize!(Hanning, copy(FB0), BW0)
        @test_throws MethodError AT.normalize!(BandwidthSpec, copy(FB0), BW0)
    end
end
