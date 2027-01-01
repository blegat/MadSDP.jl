module TestNTScaling
using Test, LinearAlgebra
import MadSDP

@testset "NT scaling near the cone boundary" begin
    algorithm = MadSDP.PrimalDual(
        MadSDP.NT(; svd = true),
        MadSDP.EigenStep(),
        MadSDP.Mehrotra(),
    )
    for T in (Float32, Float64)
        b = MadSDP.SDPBlock{T}(algorithm, 2)
        tiny = T == Float32 ? T(1e-3) : T(1e-8)
        Q = T[cos(0.2) -sin(0.2); sin(0.2) cos(0.2)]
        b.X .= Diagonal(T[tiny, 1])
        b.S .= Q*Diagonal(T[tiny, 1])*Q'
        @test MadSDP.prepare_block!(b)
        @test MadSDP.prepare_direction!(b.work.dir, b)
        w = b.work.dir
        @test all(>(0), w.D)
        tolerance = T == Float32 ? T(1e-4) : T(1e-7)
        @test w.Gi*b.X*w.Gi' ≈ Diagonal(w.D) rtol=tolerance
        @test w.G'*b.S*w.G ≈ Diagonal(w.D) rtol=tolerance
        @test w.W*b.S*w.W ≈ b.X rtol=tolerance
    end
end

@testset "NT scaling with svd = $svd" for svd in (true, false)
    algorithm = MadSDP.PrimalDual(
        MadSDP.NT(; svd),
        MadSDP.EigenStep(),
        MadSDP.Mehrotra(),
    )
    @test algorithm.direction isa MadSDP.NT{svd}
    b = MadSDP.SDPBlock{Float64}(algorithm, 3)
    b.X .= [2 1 0; 1 2 1; 0 1 2]
    b.S .= [3 0 1; 0 2 0; 1 0 3]
    @test MadSDP.prepare_block!(b)
    @test MadSDP.prepare_direction!(b.work.dir, b)
    w = b.work.dir
    @test w.W*b.S*w.W ≈ b.X
    @test w.G'*b.S*w.G ≈ Diagonal(w.D)
end

@testset "Small and operator eigenvalue steps" begin
    for n in (3, 4, 12), dense_size in (0, 8, 20)
        L = Matrix(Diagonal(collect(1.0:n)))
        delta = L*Diagonal(vcat(-3.0, ones(n-1)))*L'
        step = MadSDP.EigenStep(; dense_size)
        @test step.dense_size == dense_size
        workspace = MadSDP.step_workspace(step, Float64, n)
        alpha = MadSDP._eigen_step(workspace, L, delta, 0.95, dense_size)
        @test alpha ≈ 0.95/3
        @test isposdef(Symmetric(L*L'+alpha*delta))
        @test eigmin(Symmetric(L*L'+(1.01/3)*delta)) < 0
    end
end

@testset "Fraction of the corrector step" begin
    step = MadSDP.EigenStep(0.99; τ_min = 0.9, dense_size = 8)
    @test MadSDP.corrector_step(step, 0.0).τ ≈ 0.9
    @test MadSDP.corrector_step(step, 0.5).τ ≈ 0.945
    @test MadSDP.corrector_step(step, 1.0).τ ≈ 0.99
    @test MadSDP.corrector_step(step, 0.5).dense_size == 8
    for step in (MadSDP.EigenStep(0.98), MadSDP.CholeskyBacktrack())
        @test MadSDP.corrector_step(step, 0.5) == step
    end
end

# The eigenvalue is only computed for the blocks restricting the step.
@testset "Screened steps with $(nameof(typeof(schur)))" for schur in (
    MadSDP.AugmentedKKT(),
    MadSDP.RootKKT(),
)
    step = MadSDP.EigenStep()
    b = MadSDP.SDPBlock{Float64}(
        MadSDP.PrimalDual(MadSDP.NT(), step, MadSDP.Mehrotra()),
        3,
    )
    b.X .= [2 1 0; 1 2 1; 0 1 2]
    b.S .= [3 0 1; 0 2 0; 1 0 3]
    b.work.delX .= [-3 1 0; 1 0 2; 0 2 -1]
    b.work.delS .= [1 0 0; 0 -4 1; 0 1 1]
    @test MadSDP.prepare_block!(b)
    @test MadSDP.prepare_direction!(b.work.dir, b)
    @test MadSDP.prepare_step!(step, b)
    dir = b.work.dir
    workspace = if schur isa MadSDP.RootKKT
        # Directions in the NT coordinates
        dir.M .= dir.Gi * b.work.delX * dir.Gi'
        dir.tmp .= dir.G' * b.work.delS * dir.G
        MadSDP.RootKKTWorkspace(
            nothing,
            MadSDP.RootCone[],
            MadSDP.RootCone[],
            Matrix{Float64}[],
            Matrix{Float64}[],
            0,
            Int[],
            Int[],
        )
    end
    α = -0.95 / minimum(eigvals(b.work.delX, b.X))
    β = -0.95 / minimum(eigvals(b.work.delS, b.S))
    @test α < 1 && β < 1
    steps(α, β) = MadSDP.block_step_lengths(step, b, workspace, α, β)
    @test all(steps(1.0, 1.0) .≈ (α, β))
    # Not restricted further than the given bounds
    @test steps(0.9α, 0.9β) == (0.9α, 0.9β)
    @test all(steps(1.1α, 0.9β) .≈ (α, 0.9β))
end
end
