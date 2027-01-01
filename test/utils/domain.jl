using Test
using AudioTools
using AudioTools: get_data, get_freq
const AT = AudioTools

const ALL_DOMAINS = (Linear, Warped, Bins)
const BIN_WINDOWS = (Bartlett, Hanning, Hamming, Blackman, Bohman, Kaiser, Kaiser{8.0},
    Gauss, Gauss{4.0}, Rect, Point)

# hand-built design: a 100 Hz grid and edges on its bins
const GRID = collect(0.0:100.0:1500.0)
const EDGES = [100.0, 300.0, 500.0, 700.0, 900.0, 1100.0] # 4 bands
bin(f) = findfirst(==(f), GRID)

@testset "domain" begin
    @testset "domain types" begin
        for D in ALL_DOMAINS
            @test D <: AT.AbstractDomain
        end
        @test AT.FBankSetup{Float64}(16000).domain === Linear
    end

    # ------------------------------------------------------------------------------------ #
    #                                     design_axis                                      #
    # ------------------------------------------------------------------------------------ #
    @testset "design_axis" begin
        f = collect(range(20.0, 8000.0; length=200))
        for S in (Htk, Slaney, Bark, Erb, LinSpace, LogSpace, Octave)
            # Linear: the frequencies themselves, not a copy
            @test AT.design_axis(Linear, S, f) === f
            # Warped: the frequencies in scale units
            @test AT.design_axis(Warped, S, f) == AT.warp.(S, f)
        end
        @test AT.design_axis(Warped, Htk, Float32.(f)) isa Vector{Float32}
        # Bins does not design on an axis
        @test_throws MethodError AT.design_axis(Bins, Htk, f)
    end

    # ------------------------------------------------------------------------------------ #
    #                                  Linear and Warped                                   #
    # ------------------------------------------------------------------------------------ #
    @testset "Linear: triangles in Hz" begin
        fb = AT.design_bands(Linear, Htk, Bartlett, EDGES, GRID)
        @test size(fb) == (4, length(GRID))
        # band 1: 100 → 300 → 500 Hz, straight in Hz
        @test fb[1, bin.(100.0:100.0:500.0)] ≈ [0, 0.5, 1, 0.5, 0]
        @test all(iszero, fb[1, bin(600.0):end])
        # every band peaks at 1 on its centre
        for k in 1:4
            @test fb[k, bin(EDGES[k+1])] == 1
            @test argmax(fb[k, :]) == bin(EDGES[k+1])
        end
        # neighbouring triangles cross at half height and sum to 1 between centres
        @test vec(sum(fb[:, bin(300.0):bin(900.0)]; dims=1)) ≈ ones(7)
    end

    @testset "Warped: triangles in scale units" begin
        S = Htk
        grid = collect(0.0:10.0:4000.0)
        edges = AT.band_edges(S, Float64, (0, 3000), 6)
        fb = AT.design_bands(Warped, S, Bartlett, edges, grid)
        # straight in mel:
        # on the rise of band 2, weight = (mel(f) - mel(lo)) / (mel(c) - mel(lo))
        m, me = AT.warp.(S, grid), AT.warp.(S, edges)
        rise = findall(f -> edges[2] < f < edges[3], grid)
        @test fb[2, rise] ≈ (m[rise] .- me[2]) ./ (me[3] - me[2])
        fall = findall(f -> edges[3] ≤ f < edges[4], grid)
        @test fb[2, fall] ≈ (me[4] .- m[fall]) ./ (me[4] - me[3])
        # same support as Linear, different slopes: in Hz the warped sides are curved
        lin = AT.design_bands(Linear, S, Bartlett, edges, grid)
        @test (fb .> 0) == (lin .> 0)
        @test !(fb ≈ lin)
        # mel is concave in Hz: the warped rise lies above the straight one
        @test all(fb[2, rise] .≥ lin[2, rise] .- 1e-12)
        # with a linear scale, Warped is Linear
        @test AT.design_bands(Warped, LinSpace, Bartlett, EDGES, GRID) ≈
              AT.design_bands(Linear, LinSpace, Bartlett, EDGES, GRID)
    end

    @testset "Linear and Warped take triangles only" begin
        for D in (Linear, Warped), W in BIN_WINDOWS
            W === Bartlett && continue
            @test_throws ArgumentError AT.design_bands(D, Htk, W, EDGES, GRID)
        end
    end

    # ------------------------------------------------------------------------------------ #
    #                                         Bins                                         #
    # ------------------------------------------------------------------------------------ #
    @testset "Bins: windows on the nearest bins" begin
        # Bartlett (audioFlux ETSI) with the edges on the bins is the Linear triangle
        @test AT.design_bands(Bins, Htk, Bartlett, EDGES, GRID) ≈
              AT.design_bands(Linear, Htk, Bartlett, EDGES, GRID)
        # Rect fills every bin from the lower to the upper edge
        fb = AT.design_bands(Bins, Htk, Rect, EDGES, GRID)
        @test fb[1, :] == [100 ≤ f ≤ 500 ? 1.0 : 0.0 for f in GRID]
        # Point keeps the centre bin only
        fb = AT.design_bands(Bins, Htk, Point, EDGES, GRID)
        for k in 1:4
            @test fb[k, :] == [f == EDGES[k+1] ? 1.0 : 0.0 for f in GRID]
        end
        # every window: peak 1 on the centre bin, zero outside the edge bins, the
        # window's halves on either side
        for W in BIN_WINDOWS
            fb = AT.design_bands(Bins, Htk, W, EDGES, GRID)
            for k in 1:4
                lo, c, hi = bin.(EDGES[k:k+2])
                @test fb[k, c] ≈ 1
                @test all(iszero, fb[k, 1:lo-1]) && all(iszero, fb[k, hi+1:end])
                w = AT.make_window(Float64, W, 2(c - lo) + 1, false)
                @test fb[k, lo:c] ≈ w[1:c-lo+1]
            end
        end
    end

    @testset "Bins: edges between bins" begin
        # edges off the grid are rounded to the nearest bin
        edges = [120.0, 290.0, 540.0, 660.0]
        fb = AT.design_bands(Bins, Htk, Rect, edges, GRID)
        @test findall(!iszero, fb[1, :]) == bin(100.0):bin(500.0)
        @test findall(!iszero, fb[2, :]) == bin(300.0):bin(700.0)
        # a coarse grid: a band whose lower edge and centre share a bin still peaks at 1
        edges = [100.0, 120.0, 300.0, 500.0]
        fb = AT.design_bands(Bins, Htk, Hanning, edges, GRID)
        @test fb[1, bin(100.0)] == 1
        @test all(isfinite, fb)
    end

    # ------------------------------------------------------------------------------------ #
    #                                   auditory_fbank                                     #
    # ------------------------------------------------------------------------------------ #
    @testset "auditory_fbank, $D" for D in ALL_DOMAINS
        for T in (Float32, Float64)
            fb = AT.auditory_fbank(16000; nbands=26, domain=D, norm=NoNorm, T)
            @test fb.setup.domain === D
            @test get_data(fb) isa Matrix{T}
            @test all(isfinite, get_data(fb))
            @test maximum(get_data(fb)) ≤ 1
        end
    end

    @testset "same edges in every domain" begin
        fbs = [AT.auditory_fbank(16000; nbands=26, domain=D) for D in ALL_DOMAINS]
        for fb in fbs[2:end]
            @test get_freq(fb) == get_freq(fbs[1])
            @test fb.bw == fbs[1].bw
        end
        # but different band shapes
        @test get_data(fbs[1]) != get_data(fbs[2]) != get_data(fbs[3])
    end

    @testset "Warped with every scale" begin
        for S in (Htk, Slaney, Bark, Erb, LinSpace, LogSpace, Octave)
            fr = S <: Union{LinSpace,LogSpace,Octave} ? (100, 6000) : (0, 8000)
            # semitone bands near 100 Hz are ~6 Hz wide: a 4 Hz grid keeps a bin in each
            fb = AT.auditory_fbank(
                16000;
                nbands=20,
                scale=S,
                domain=Warped,
                freqrange=fr,
                nfft=4096
            )
            @test all(isfinite, get_data(fb))
            @test all(>(0), maximum(get_data(fb); dims=2)) # no empty band
        end
    end

    @testset "Bins with every window" begin
        for W in BIN_WINDOWS
            fb = AT.auditory_fbank(16000; nbands=26, domain=Bins, window=W)
            @test fb.setup.window === W
            @test all(isfinite, get_data(fb))
        end
        @test_throws ArgumentError AT.auditory_fbank(16000; window=Hanning) # Linear default
        @test_throws ArgumentError AT.auditory_fbank(16000; window=Hanning, domain=Warped)
    end

    @testset "errors" begin
        @test_throws TypeError AT.auditory_fbank(16000; domain=:linear)
        @test_throws TypeError AT.auditory_fbank(16000; domain=Htk)
        @test_throws MethodError AT.design_bands(Htk, Htk, Bartlett, EDGES, GRID)
    end
end
