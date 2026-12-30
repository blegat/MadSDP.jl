module TestIdentityScale

using Test, LinearAlgebra, SparseArrays
import LowRankOpt as LRO
import MadNLP
import MadSDP

function example(; scalars = 0, T = Float64)
    C = sparse(T[3 0.1 0; 0.1 2 0.2; 0 0.2 1])
    A = [sparse(T[i == j == k for i in 1:3, j in 1:3]) for _ in 1:1, k in 1:3]
    d = sparse(ones(T, scalars))
    L = sparse(reshape(T.(1:3scalars), 3, scalars))
    return LRO.Model([C], A, ones(T, 3), d, L, [3])
end

@testset "Explicit identity scale" begin
    for scale in (1, 0.2, 10.0)
        s = MadSDP.MadSDPSolver(
            example(; scalars = 2);
            initial_point = MadSDP.ScaledIdentity(scale),
        )
        MadSDP.initialize!(s)
        @test s.blocks[1].X == scale * I(3)
        @test s.blocks[1].S == scale * I(3)
        @test s.x == s.z == fill(scale, 2)
        @test iszero(s.y)
    end
    for scale in (0, -1.0, Inf, NaN)
        @test_throws ArgumentError MadSDP.ScaledIdentity(scale)
    end
end

@testset "Automatic identity scale is preserved" begin
    model = example(; scalars = 2)
    model.b .*= 1000
    solver = MadSDP.MadSDPSolver(model)
    MadSDP.initialize!(solver)
    expected = sqrt(15000.0)
    @test solver.blocks[1].X ≈ expected * I(3)
    @test solver.blocks[1].S ≈ expected * I(3)
    @test solver.x ≈ fill(expected, 2)
    @test solver.z ≈ fill(expected, 2)
end

@testset "Least squares point with $(nameof(typeof(schur)))" for schur in (
    MadSDP.RootKKT(),
    MadSDP.AugmentedKKT(),
    MadSDP.DenseCholesky(),
    MadSDP.QRSchur(),
)
    model = example(; scalars = 2)
    margin = 0.5
    solver = MadSDP.MadSDPSolver(
        model;
        schur,
        initial_point = MadSDP.LeastSquaresPoint(margin),
    )
    MadSDP.initialize!(solver)
    # The columns are the constraints, `A[i, j]` being the unit matrices.
    J = [kron(I(3), I(3))[:, [1, 5, 9]]; Matrix(model.C_lin)']
    c = [vec(Matrix(model.C[1])); Vector(model.d_lin)]
    y = J \ c
    @test solver.y ≈ y
    function shifted(v)
        λ = [eigvals(Symmetric(reshape(v[1:9], 3, 3))); v[10:end]]
        target = max(margin, sum(max.(λ, 0)) / 50)
        return v + max(target - minimum(λ), 0) * [vec(I(3)); ones(2)]
    end
    b = solver.blocks[1]
    @test [vec(b.S); solver.z] ≈ shifted(c - J * y)
    @test [vec(b.X); solver.x] ≈ shifted(pinv(J') * model.b)
    MadSDP.solve!(solver; verbose = false)
    @test solver.status == MadNLP.SOLVE_SUCCEEDED
end

@testset "Least squares point arguments" begin
    for margin in (0, -1.0, Inf, NaN)
        @test_throws ArgumentError MadSDP.LeastSquaresPoint(margin)
    end
    solver = MadSDP.MadSDPSolver(
        example();
        algorithm = MadSDP.DualCentering(),
        initial_point = MadSDP.LeastSquaresPoint(),
    )
    @test_throws ArgumentError MadSDP.initialize!(solver)
end

end
