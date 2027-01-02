module TestNativeAlgorithms

using Test
using LinearAlgebra
using SparseArrays
import LowRankOpt as LRO
import NLPModels
import MadNLP
using MadSDP

primal_obj(solver) = MadSDP.primal_objective(solver)

# Build min -b'y with the native PSD constraint C - sum(Aj*yj) ⪰ 0.
# Its positive cone multiplier is the matrix X used by the algorithms.
function build_sdp(
    C::AbstractMatrix{T},
    As::Vector{<:AbstractMatrix{T}},
    b::Vector{T},
) where {T}
    n = LinearAlgebra.checksquare(C)
    m = length(As)
    @assert m == length(b)
    Amat = Matrix{SparseMatrixCSC{T,Int64}}(undef, 1, m)
    for j in 1:m
        Amat[1, j] = sparse(As[j])
    end
    d_lin = SparseVector{T,Int64}(0, Int64[], T[])
    C_lin = SparseMatrixCSC{T,Int64}(m, 0, Int64[1], Int64[], T[])
    return LRO.Model([sparse(C)], Amat, b, d_lin, C_lin, [n])
end

# Mixed model with one PSD block + an LP block of size n_scalar.
function build_mixed(
    C::AbstractMatrix{T},
    As::Vector{<:AbstractMatrix{T}},
    d_lin_vec::Vector{T},
    C_lin_mat::AbstractMatrix{T},
    b::Vector{T},
) where {T}
    n = LinearAlgebra.checksquare(C)
    m = length(As)
    @assert m == length(b) == size(C_lin_mat, 1)
    @assert size(C_lin_mat, 2) == length(d_lin_vec)
    Amat = Matrix{SparseMatrixCSC{T,Int64}}(undef, 1, m)
    for j in 1:m
        Amat[1, j] = sparse(As[j])
    end
    nz = findall(!iszero, d_lin_vec)
    d_lin = SparseVector{T,Int64}(
        length(d_lin_vec),
        Int64.(nz),
        T[d_lin_vec[i] for i in nz],
    )
    C_lin = SparseMatrixCSC{T,Int64}(sparse(C_lin_mat))
    return LRO.Model([sparse(C)], Amat, b, d_lin, C_lin, [n])
end

# Tiny SDP: min -y with diag(2-y, 1) ⪰ 0.
# Optimal y = 2, X = e_1 e_1^T, objective -2.
@testset "trivial 2×2 SDP" begin
    C = Matrix{Float64}([2.0 0.0; 0.0 1.0])
    A1 = Matrix{Float64}([1.0 0.0; 0.0 0.0])
    model = build_sdp(C, [A1], [1.0])

    solver = MadSDPSolver(model; tol = 1e-8, max_iter = 60)
    solve!(solver; verbose = false)
    @test solver.status == MadNLP.SOLVE_SUCCEEDED
    @test isapprox(primal_obj(solver), -2.0; atol = 1e-5)
end

# Asymmetric 4-node weighted maxcut from the LRO README (known SDP value ≈ 18).
@testset "maxcut LRO example" begin
    W = Float64[
        0 5 7 6;
        5 0 0 1;
        7 0 0 1;
        6 1 1 0
    ]
    D = Diagonal(vec(sum(W, dims = 2)))
    L = Matrix(D - W)
    C = -L / 4
    n = 4
    As = [
        Matrix{Float64}([
            k1 == k && k2 == k ? 1.0 : 0.0 for k1 in 1:n, k2 in 1:n
        ]) for k in 1:n
    ]
    b = ones(n)
    model = build_sdp(C, As, b)

    solver = MadSDPSolver(model; tol = 1e-7, max_iter = 80)
    solve!(solver; verbose = false)
    @test solver.status == MadNLP.SOLVE_SUCCEEDED
    @test isapprox(primal_obj(solver), 18.0; atol = 1e-4)
end

# The workspace owns numerical buffers while retaining the native model.
@testset "Separate native workspace" begin
    C = Matrix{Float64}([3.0 0.0; 0.0 2.0])
    A1 = Matrix{Float64}([1.0 0.0; 0.0 1.0])
    model = build_sdp(C, [A1], [1.0])
    solver = MadSDPSolver(model; tol = 1e-8, max_iter = 60)
    solve!(solver; verbose = false)
    @test solver.status == MadNLP.SOLVE_SUCCEEDED
    @test solver.model === model
    @test solver.workspace isa LRO.ModelWorkspace
    # min -y with C - y*I ⪰ 0; optimum = -λ_min(C) = -2.
    @test isapprox(primal_obj(solver), -2.0; atol = 1e-5)
end

# Same problem, but pre-wrap in ModelWorkspace to exercise that path.
@testset "ModelWorkspace input" begin
    C = Matrix{Float64}([3.0 0.0; 0.0 2.0])
    A1 = Matrix{Float64}([1.0 0.0; 0.0 1.0])
    model = build_sdp(C, [A1], [1.0])
    # Every nonzero constraint matrix uses dense Schur products.
    buffered = LRO.ModelWorkspace(model; dense_condition = LRO.MinNonzeros(0))
    solver = MadSDPSolver(
        buffered;
        schur = MadSDP.DenseCholesky(),
        tol = 1e-8,
        max_iter = 60,
    )
    solve!(solver; verbose = false)
    @test solver.status == MadNLP.SOLVE_SUCCEEDED
    @test solver.model === model
    @test solver.workspace === buffered
    @test isapprox(primal_obj(solver), -2.0; atol = 1e-5)
end

# Mixed LP: min -y₁-y₂ with 1-y₁-y₂ ≥ 0, 2-y₁ ≥ 0, 1-y₂ ≥ 0.
# A PSD block of size one represents the first constraint. At the optimum,
# its multiplier is one and the scalar multipliers vanish; objective -1.
@testset "mixed LP + 1×1 SDP" begin
    Cmat = reshape([1.0], 1, 1)                  # cost on t : ⟨[1], [t]⟩ = t
    A1 = reshape([1.0], 1, 1)                  # constraint 1 picks up t
    A2 = reshape([1.0], 1, 1)                  # constraint 2 picks up t
    d_lin = [2.0, 1.0]                           # scalar costs
    C_lin = Float64[1 0; 0 1]                    # constraint 1 ↔ x₁, constraint 2 ↔ x₂
    b = [1.0, 1.0]
    model = build_mixed(Cmat, [A1, A2], d_lin, C_lin, b)

    solver = MadSDPSolver(model; tol = 1e-7, max_iter = 60)
    solve!(solver; verbose = false)
    @test solver.status == MadNLP.SOLVE_SUCCEEDED
    @test isapprox(primal_obj(solver), -1.0; atol = 1e-5)
    # Optimum is at the vertex t = 1, x = 0.
    @test isapprox(solver.blocks[1].X[1, 1], 1.0; atol = 1e-3)
    @test all(<(1e-3), solver.x)
end

# The native 4-cycle maxcut bound has optimal objective 4.
@testset "maxcut 4-cycle" begin
    W = Float64[
        0 1 0 1;
        1 0 1 0;
        0 1 0 1;
        1 0 1 0
    ]
    D = Diagonal(vec(sum(W, dims = 2)))
    L = Matrix(D - W)
    C = -L / 4
    n = 4
    As = [
        Matrix{Float64}([
            k1 == k && k2 == k ? 1.0 : 0.0 for k1 in 1:n, k2 in 1:n
        ]) for k in 1:n
    ]
    b = ones(n)
    model = build_sdp(C, As, b)

    solver = MadSDPSolver(model; tol = 1e-7, max_iter = 80)
    solve!(solver; verbose = false)
    @test solver.status == MadNLP.SOLVE_SUCCEEDED
    @test isapprox(primal_obj(solver), 4.0; atol = 1e-4)
end

const CENTERINGS = (
    Mehrotra(),
    Mehrotra(; corrections = 2),
    Mehrotra(2; scale_residuals = true),
    AdaptiveMu(),
    AdaptiveMu(; mehrotra_below = 0.9),
)

# Every combination of the components on the problems above.
@testset "components" begin
    W = Float64[
        0 5 7 6;
        5 0 0 1;
        7 0 0 1;
        6 1 1 0
    ]
    L = Matrix(Diagonal(vec(sum(W, dims = 2))) - W)
    As =
        [Matrix{Float64}([k1 == k == k2 for k1 in 1:4, k2 in 1:4]) for k in 1:4]
    maxcut = build_sdp(-L / 4, As, ones(4))
    mixed = build_mixed(
        reshape([1.0], 1, 1),
        [reshape([1.0], 1, 1), reshape([1.0], 1, 1)],
        [2.0, 1.0],
        Float64[1 0; 0 1],
        [1.0, 1.0],
    )
    @testset "$direction $step $centering" for direction in (NT(), HKM()),
        step in
        (EigenStep(), EigenStep(0.99; τ_min = 0.9), CholeskyBacktrack()),
        centering in CENTERINGS

        for (model, expected) in ((maxcut, 18.0), (mixed, -1.0))
            solver =
                MadSDPSolver(model; direction, step, centering, max_iter = 100)
            solve!(solver; verbose = false)
            @test solver.status == MadNLP.SOLVE_SUCCEEDED
            @test isapprox(primal_obj(solver), expected; atol = 1e-4)
        end
    end
    # Dual feasible start of `mc_psd` for `min ⟨-L / 4, X⟩, diag(X) = 1`.
    maxcut.meta.x0 .= -(1 .+ vec(sum(abs, L / 4, dims = 1)))
    @testset "$schur" for schur in (DenseCholesky(), MadNLPSchur())
        solver = MadSDPSolver(
            maxcut;
            direction = HKM(),
            step = CholeskyBacktrack(),
            centering = AdaptiveMu(),
            schur,
        )
        solve!(solver; verbose = false)
        @test solver.status == MadNLP.SOLVE_SUCCEEDED
        @test isapprox(primal_obj(solver), 18.0; atol = 1e-4)
        # The native primal iterates stay feasible.
        @test solver.inf_pr < 1e-12
    end
    maxcut.meta.x0 .= 0
    @testset "Starting values with scalars" begin
        mixed.meta.x0 .= -1
        mixed.meta.y0 .= [-0.5, -0.5, -1]
        solver = MadSDPSolver(mixed; direction = HKM())
        MadSDP.initialize!(solver)
        @test solver.y == [-1, -1]
        @test solver.x == [0.5, 0.5]
        @test only(solver.blocks).X == ones(1, 1)
        solve!(solver; verbose = false)
        @test solver.status == MadNLP.SOLVE_SUCCEEDED
        @test isapprox(primal_obj(solver), -1.0; atol = 1e-5)
        mixed.meta.x0 .= 0
        mixed.meta.y0 .= 0
    end
    @testset "Mehrotra after a short step: $short" for short in (false, true)
        centering = AdaptiveMu(; mehrotra_below = 0.5)
        solver = MadSDPSolver(maxcut; centering)
        MadSDP.initialize!(solver)
        MadSDP.iterate!(solver)
        solver.alpha = solver.beta = short ? 0.4 : 0.6
        # Only set by `Mehrotra`
        solver.sigma = NaN
        MadSDP.iterate!(solver)
        @test isnan(solver.sigma) == !short
    end
    @testset "Direction restored after a rejected correction" begin
        centering = Mehrotra(; corrections = 1)
        solver = MadSDPSolver(mixed; centering)
        MadSDP.initialize!(solver)
        MadSDP.iterate!(solver)
        b = only(solver.blocks)
        directions =
            (b.work.delX, b.work.delS, solver.dely, solver.delx, solver.delz)
        expected = map(copy, directions)
        @test all(!iszero, expected)
        MadSDP._foldl_directions(MadSDP._save!, solver)
        foreach(v -> fill!(v, 0), directions)
        MadSDP._foldl_directions(MadSDP._restore!, solver)
        @test directions == expected
    end
    # Measured in a function as `@allocated` at global scope also counts the
    # boxing of the global variables.
    function iteration_allocations(solver)
        return @allocated begin
            MadSDP.iterate!(solver)
            MadSDP.update_termination!(solver)
        end
    end
    @testset "no allocation per iteration" begin
        @testset "$direction $step $centering $schur" for direction in
                                                          (NT(), HKM()),
            step in
            (EigenStep(), EigenStep(0.99; τ_min = 0.9), CholeskyBacktrack()),
            centering in CENTERINGS,
            schur in (DenseCholesky(), MadNLPSchur())

            for model in (maxcut, mixed)
                solver = MadSDPSolver(model; direction, step, centering, schur)
                MadSDP.initialize!(solver)
                # Compile, then measure an iteration that is not the first one.
                iteration_allocations(solver)
                @test solver.status == MadNLP.REGULAR
                @test iteration_allocations(solver) == 0
            end
        end
        @testset "$schur DualCentering" for schur in
                                            (DenseCholesky(), MadNLPSchur())
            solver = MadSDPSolver(maxcut; algorithm = DualCentering(), schur)
            MadSDP.initialize!(solver)
            # Both the damped Newton steps and the predictor steps.
            for _ in 1:6
                iteration_allocations(solver)
                @test solver.status == MadNLP.REGULAR
                @test iteration_allocations(solver) == 0
            end
            @test solver.state.n_newton > 0
            @test solver.state.n_predictor > 0
        end
    end
end

end
