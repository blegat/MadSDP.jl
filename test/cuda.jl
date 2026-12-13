module TestCUDA

using Test, LinearAlgebra, SparseArrays
import CUDA
import JuMP
import LowRankOpt as LRO
import MadNLP
import MadSDP

function cycle_model(n)
    A = [spdiagm(ones(n))] # trace constraint
    for i in 1:n
        j = mod1(i + 1, n)
        push!(A, sparse([i, j], [j, i], ones(2), n, n))
    end
    b = [1.0; zeros(n)]
    return LRO.Model(
        [sparse(-ones(n, n))],
        reshape(A, 1, :),
        b,
        spzeros(0),
        spzeros(length(b), 0),
        [n],
    )
end

function test_cuda()
    CUDA.allowscalar(false)
    csc = CUDA.cuSPARSE.CuSparseMatrixCSC
    @testset "Lovász theta beyond order 32" for (schur, coefficient_type) in (
        (MadSDP.QRSchur(), CUDA.CuArray),
        (MadSDP.QRSchur(), csc),
        (MadSDP.DenseCholesky(), csc),
    )
        n = 41
        model = cycle_model(n)
        solver = MadSDP.MadSDPSolver(
            model;
            array_type = CUDA.CuArray,
            coefficient_type,
            schur,
            tol = 1e-8,
        )
        MadSDP.solve!(solver; verbose = false)
        @test solver.status == MadNLP.SOLVE_SUCCEEDED
        block = only(solver.blocks)
        @test LRO.buffer_for_coefficients(solver.model, LRO.MatrixIndex(1)) isa
              coefficient_type
        if schur isa MadSDP.DenseCholesky
            @test solver.schur.H isa CUDA.CuMatrix
            @test size(solver.schur.H) == (n + 1, n + 1)
        end
        @test block.X isa CUDA.CuMatrix
        @test solver.y isa CUDA.CuVector
        X, S, y = Array(block.X), Array(block.S), Array(solver.y)
        θ = n * cospi(1 / n) / (1 + cospi(1 / n))
        @test sum(X) ≈ θ rtol = 1e-8
        @test -dot(model.b, y) ≈ θ rtol = 1e-8
        @test tr(X) ≈ 1 atol = 1e-8
        @test maximum(abs(X[i, mod1(i + 1, n)]) for i in 1:n) < 1e-8
        @test eigmin(Symmetric(X)) >= -1e-8
        @test eigmin(Symmetric(S)) >= -1e-8
        @test norm(vec(S) - model.constant - model.jacobian * y, Inf) < 1e-7
        @test_throws ArgumentError MadSDP.MadSDPSolver(
            model;
            array_type = CUDA.CuArray,
            direction = MadSDP.HKM(),
        )
    end
    @testset "Sparse scaling with an empty column and a block offset" begin
        ext = Base.get_extension(MadSDP, :MadSDPCUDAExt)
        G = [1.0 2.0; -3.0 4.0]
        A = [1.0 -2.0; -2.0 0.0]
        columns = sparse(hcat(vec(A), zeros(4)))
        B = CUDA.ones(Float64, 5, 2)
        ext.scaled_columns!(
            B,
            1,
            CUDA.cuSPARSE.CuSparseMatrixCSC(columns),
            CUDA.CuArray(G),
        )
        @test Array(B) == [ones(1, 2); hcat(vec(G' * A * G), zeros(4))]
        @test_throws ArgumentError MadSDP.MadSDPSolver(
            cycle_model(5);
            coefficient_type = CUDA.cuSPARSE.CuSparseMatrixCSC,
        )
        @test_throws ArgumentError MadSDP.MadSDPSolver(
            cycle_model(5);
            array_type = CUDA.CuArray,
            coefficient_type = SparseMatrixCSC,
        )
    end
    @testset "GPU Cholesky requires sparse coefficients" begin
        @test_throws ArgumentError MadSDP.MadSDPSolver(
            cycle_model(5);
            array_type = CUDA.CuArray,
            coefficient_type = CUDA.CuArray,
            schur = MadSDP.DenseCholesky(),
        )
    end
    @testset "Rank-deficient QR" begin
        c = spdiagm(ones(2))
        for columns in ([zero(c)], [c, c], [c, c, c, c])
            m = length(columns)
            model = LRO.Model(
                [c],
                reshape(columns, 1, m),
                ones(m),
                spzeros(0),
                spzeros(m, 0),
                [2],
            )
            solver = MadSDP.MadSDPSolver(model; array_type = CUDA.CuArray)
            MadSDP.solve!(solver; verbose = false)
            @test solver.status == MadNLP.ERROR_IN_STEP_COMPUTATION
        end
        lp = LRO.Model(
            [c],
            reshape([c], 1, 1),
            ones(1),
            sparsevec([1.0]),
            sparse(ones(1, 1)),
            [2],
        )
        @test_throws ArgumentError MadSDP.MadSDPSolver(
            lp;
            array_type = CUDA.CuArray,
        )
    end
    @testset "JuMP with two PSD blocks" for (schur, use_sparse) in (
        (MadSDP.QRSchur(), false),
        (MadSDP.QRSchur(), true),
        (MadSDP.DenseCholesky(), true),
    )
        model = JuMP.Model(MadSDP.Optimizer)
        JuMP.set_silent(model)
        JuMP.set_attribute(model, "array_type", CUDA.CuArray)
        JuMP.set_attribute(model, "schur", schur)
        if use_sparse && schur isa MadSDP.QRSchur
            JuMP.set_attribute(
                model,
                "coefficient_type",
                CUDA.cuSPARSE.CuSparseMatrixCSC,
            )
        end
        JuMP.@variable(model, t)
        c = JuMP.@constraint(model, [t 2; 2 t] in JuMP.PSDCone())
        JuMP.@constraint(model, [t 1 0; 1 t 0; 0 0 t] in JuMP.PSDCone())
        JuMP.@objective(model, Min, t)
        JuMP.optimize!(model)
        workspace = JuMP.unsafe_backend(model).solver.inner.model
        coefficients =
            LRO.buffer_for_coefficients(workspace, LRO.MatrixIndex(1))
        @test (coefficients isa CUDA.cuSPARSE.CuSparseMatrixCSC) == use_sparse
        @test JuMP.is_solved_and_feasible(model; dual = true)
        @test JuMP.objective_value(model) ≈ 2 atol = 1e-6
        @test JuMP.value(t) ≈ 2 atol = 1e-6
        @test tr(JuMP.dual(c)) ≈ 1 atol = 1e-6
    end
end

@testset "CUDA" begin
    if CUDA.functional()
        test_cuda()
    else
        @test_skip CUDA.functional()
    end
end

end
