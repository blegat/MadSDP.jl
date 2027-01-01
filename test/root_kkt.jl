module TestRootKKT
using Test, LinearAlgebra, SparseArrays
import JuMP
import LowRankOpt as LRO
import MadSDP
import MadNLP
import NLPModels
import MathOptInterface as MOI

@testset "Root KKT linear solver modules" begin
    for schur in (
        MadSDP.RootKKT(),
        MadSDP.RootKKT(linear_solver = MadNLP.UmfpackSolver),
        MadSDP.RootKKT(linear_solver = MadNLP.LDLSolver),
        MadSDP.RootKKT(cone_hessian = true),
        MadSDP.RootKKT(mumps_pivtol = 1e-8),
        MadSDP.RootKKT(
            linear_solver = MadNLP.UmfpackSolver,
            cone_hessian = true,
        ),
    )
        model = JuMP.Model(MadSDP.Optimizer)
        JuMP.set_silent(model)
        JuMP.set_attribute(model, "schur", schur)
        JuMP.@variable(model, t)
        JuMP.@variable(model, x)
        JuMP.@variable(model, -2 <= y <= 3)
        JuMP.@constraint(model, x == 1)
        JuMP.@constraint(model, [t, x, y] in JuMP.SecondOrderCone())
        JuMP.@constraint(model, [t x; x 2] in JuMP.PSDCone())
        JuMP.@objective(model, Min, t + 0.1y)
        JuMP.optimize!(model)
        @test JuMP.termination_status(model) == MOI.OPTIMAL
        @test JuMP.objective_value(model) ≈ sqrt(0.99) atol=1e-6
        @test JuMP.value(x) ≈ 1 atol=1e-7
        optimizer=JuMP.unsafe_backend(model)
        stats=optimizer.solver.stats
        @test norm(
            NLPModels.grad(optimizer.model, stats.solution) + NLPModels.jtprod(
                optimizer.model,
                stats.solution,
                stats.multipliers,
            ),
            Inf,
        ) < 1e-6
        @test optimizer.solver.inner.schur.system.linear_solver isa
              MadNLP.solver_type(schur.linear_solver)
        for (key, value) in pairs(schur.options)
            @test getproperty(
                optimizer.solver.inner.schur.system.linear_solver.opt,
                key,
            ) == value
        end
    end
end
@testset "Equilibration" begin
    # The free variable 2 is only in the equalities 3 and 4.
    for T in (Float32, Float64)
        sys = MadSDP.SparseKKTSystem{T}(
            [3, 3, 4, 5],
            [1, 2, 2, 1],
            5,
            2,
            4,
            0,
            0,
            MadNLP.LapackCPUSolver,
            NamedTuple(),
        )
        K = sparse([3, 3, 4, 5, 5], [1, 2, 2, 1, 5], T[1, -1, 1, 1e6, -1], 5, 5)
        fill!(sys.matrix.nzval, 0)
        for (i, j, v) in zip(findnz(K)...)
            sys.matrix.nzval[MadSDP.position(sys, i, j)] = v
        end
        MadSDP.equilibrate!(sys)
        D = Diagonal(sys.scale)
        @test Matrix(sys.matrix) ≈ D * K * D
        scaled = Symmetric(Matrix(sys.matrix), :L)
        @test all(x -> 1 / 2 <= x <= 2, maximum(abs, scaled, dims = 2))
    end
end
@testset "Regularization" begin
    for S in (MadSDP.RootKKT, MadSDP.AugmentedKKT), T in (Float32, Float64)
        model = LRO.Model(
            [sparse(Matrix{T}(I, 2, 2))],
            reshape([sparse(T[0 1; 1 0])], 1, 1),
            T[1],
            spzeros(T, 0),
            spzeros(T, 1, 0),
            [2];
            d_eq = sparsevec(T[0]),
            C_eq = sparse(ones(T, 1, 1)),
        )
        function regularization(; kws...)
            workspace =
                LRO.ModelWorkspace(model; schur = false, dense_columns = true)
            sys = MadSDP.schur_workspace(S(; kws...), T, 1, workspace).system
            return sys.initial_regularization, sys.hessian_regularization
        end
        if S == MadSDP.RootKKT
            @test regularization() == (sqrt(eps(T)), sqrt(eps(T)))
            @test regularization(regularization = 0.5) == (0.5, 0.5)
        else
            @test regularization() == (sqrt(eps(T)), eps(T))
            @test regularization(regularization = 0.5) == (0.5, eps(T))
            @test regularization(hessian_regularization = 0.5) ==
                  (sqrt(eps(T)), 0.5)
        end
        for value in (-1, Inf, NaN)
            @test_throws ArgumentError S(regularization = value)
        end
    end
    for value in (-1, Inf, NaN)
        @test_throws ArgumentError MadSDP.AugmentedKKT(
            hessian_regularization = value,
        )
    end
    # The free variable 2 and the equality 3 have a zero diagonal.
    sys = MadSDP.SparseKKTSystem{Float64}(
        [3, 3],
        [1, 2],
        3,
        2,
        3,
        1e-4,
        1e-6,
        MadNLP.LapackCPUSolver,
        NamedTuple(),
    )
    fill!(sys.matrix.nzval, 0)
    sys.matrix.nzval[MadSDP.position(sys, 1, 1)] = 1
    sys.matrix.nzval[MadSDP.position(sys, 3, 2)] = 1
    @test MadSDP.factorize!(sys, MadSDP.MadSDPOptions{Float64}())
    @test sys.regularization == [1e-6, 1e-4, 1e-4]
    @test diag(sys.matrix) == [1 + 1e-6, 1e-4, -1e-4]
    # The matrix is singular so the regularization grows from zero to `eps`.
    sys = MadSDP.SparseKKTSystem{Float64}(
        [2],
        [1],
        2,
        1,
        2,
        0,
        0,
        MadNLP.LapackCPUSolver,
        NamedTuple(),
    )
    fill!(sys.matrix.nzval, 0)
    @test MadSDP.factorize!(sys, MadSDP.MadSDPOptions{Float64}())
    @test sys.regularization == [eps(), eps()]
    @test diag(sys.matrix) == [eps(), -eps()]
end
@testset "Dependent equalities" begin
    for cone_hessian in (false, true)
        model = JuMP.Model(MadSDP.Optimizer)
        JuMP.set_silent(model)
        schur = MadSDP.RootKKT(; cone_hessian)
        JuMP.set_attribute(model, "schur", schur)
        JuMP.@variable(model, x[1:3])
        JuMP.@constraint(model, x[1] + x[2] == 1)
        JuMP.@constraint(model, x[2] + x[3] == 1)
        JuMP.@constraint(model, x[1] - x[3] == 0)
        JuMP.@constraint(model, [x[1] 0.25; 0.25 x[2]] in JuMP.PSDCone())
        JuMP.@objective(model, Min, x[1])
        JuMP.optimize!(model)
        @test JuMP.termination_status(model) == MOI.OPTIMAL
        @test JuMP.objective_value(model) ≈ (2 - sqrt(3)) / 4 atol = 1e-6
    end
end
@testset "Ignored linear solver option" begin
    model = JuMP.Model(MadSDP.Optimizer)
    JuMP.set_silent(model)
    JuMP.set_attribute(model, "schur", MadSDP.RootKKT(mumps_pivtl = 1e-8))
    JuMP.@variable(model, x)
    JuMP.@constraint(model, [1 x; x 1] in JuMP.PSDCone())
    JuMP.@objective(model, Min, x)
    @test_logs(
        (:warn, r"mumps_pivtl"),
        match_mode = :any,
        JuMP.optimize!(model),
    )
    @test JuMP.termination_status(model) == MOI.OPTIMAL
end
@testset "Cone Hessian triangular coordinates" begin
    for T in (Float32, Float64), n in (3, 4)
        H=T[1/(i+j-1) for i in 1:n, j in 1:n]+Matrix{T}(I, n, n)
        k=n*(n+1)÷2
        matrix=sparse(tril(ones(T, k, k)))
        indices=zeros(Int, k, k)
        for j in 1:k, p in nzrange(matrix, j)
            indices[matrix.rowval[p], j]=p
        end
        MadSDP._set_psd_hessian!(matrix, indices, H)
        vector=T.(sin.(1:k))
        X=zeros(T, n, n)
        row=0
        for q in 1:n, p in 1:q
            row+=1
            X[p, q]=X[q, p]=vector[row]/(p==q ? one(T) : sqrt(T(2)))
        end
        product=H*X*H
        expected=T[]
        for q in 1:n, p in 1:q
            push!(expected, product[p, q]*(p==q ? one(T) : sqrt(T(2))))
        end
        @test -Symmetric(matrix, :L)*vector ≈ expected
    end
end

# `num_blocks` PSD blocks of side dimension 2 with `x[i]` on the diagonal of two
# consecutive blocks.
function _chain(num_blocks)
    model = JuMP.Model(MadSDP.Optimizer)
    JuMP.set_silent(model)
    JuMP.@variable(model, x[1:(num_blocks+1)])
    for i in 1:num_blocks
        JuMP.@constraint(
            model,
            Symmetric([x[i] 1; 1 x[i+1]]) in JuMP.PSDCone(),
        )
    end
    JuMP.@objective(model, Min, sum(x))
    return model
end

_schur(model) = JuMP.unsafe_backend(model).solver.inner.schur
_direction(model) = JuMP.unsafe_backend(model).solver.inner.algorithm.direction

@testset "Default Schur component" begin
    # One dense block
    model = _chain(1)
    JuMP.optimize!(model)
    @test JuMP.termination_status(model) == MOI.OPTIMAL
    @test JuMP.objective_value(model) ≈ 2 atol=1e-6
    @test _schur(model) isa MadSDP.DenseCholeskyWorkspace
    @test _direction(model) isa MadSDP.HKM
    lro = JuMP.unsafe_backend(model).model
    @test MadSDP._dense_cost(lro) ≈ 2^3 / 3
    # 2 variables in a block of side dimension 2
    @test MadSDP._root_cost(lro) ≈ 2^2 * 3 + 4 * 2 * 2^3
    # The options that are set are kept
    for (name, value, schur, direction) in (
        ("direction", MadSDP.NT(), MadSDP.DenseCholeskyWorkspace, MadSDP.NT),
        ("direction", MadSDP.HKM(), MadSDP.DenseCholeskyWorkspace, MadSDP.HKM),
        (
            "schur",
            MadSDP.DenseCholesky(),
            MadSDP.DenseCholeskyWorkspace,
            MadSDP.NT,
        ),
        ("schur", MadSDP.RootKKT(), MadSDP.RootKKTWorkspace, MadSDP.NT),
    )
        JuMP.set_attribute(model, name, value)
        JuMP.optimize!(model)
        @test JuMP.termination_status(model) == MOI.OPTIMAL
        @test _schur(model) isa schur
        @test _direction(model) isa direction
        JuMP.set_optimizer(model, MadSDP.Optimizer)
        JuMP.set_silent(model)
    end
    # `HKM` with a sparse Schur complement
    sparse_model = _chain(40)
    JuMP.set_attribute(sparse_model, "direction", MadSDP.HKM())
    JuMP.optimize!(sparse_model)
    @test JuMP.termination_status(sparse_model) == MOI.OPTIMAL
    @test _schur(sparse_model) isa MadSDP.AugmentedKKTWorkspace
    # The number of variables is large compared to the number in each block
    model = _chain(40)
    JuMP.@constraint(model, JuMP.all_variables(model)[1:2] .>= 0)
    JuMP.@constraint(model, sum(JuMP.all_variables(model)[1:3]) >= 0)
    JuMP.optimize!(model)
    @test JuMP.termination_status(model) == MOI.OPTIMAL
    @test _schur(model) isa MadSDP.RootKKTWorkspace
    @test _direction(model) isa MadSDP.NT
    lro = JuMP.unsafe_backend(model).model
    @test MadSDP._root_cost(lro) ≈ 1 + 1 + 3^2 + 40 * (2^2 * 3 + 4 * 2 * 2^3)
    # `DenseCholesky` does not support equalities and second-order cones
    model = _chain(1)
    JuMP.@constraint(model, sum(JuMP.all_variables(model)) == 3)
    JuMP.optimize!(model)
    @test JuMP.termination_status(model) == MOI.OPTIMAL
    @test _schur(model) isa MadSDP.RootKKTWorkspace
    @test _direction(model) isa MadSDP.NT
    model = _chain(1)
    JuMP.@constraint(
        model,
        [3; JuMP.all_variables(model)] in JuMP.SecondOrderCone(),
    )
    JuMP.optimize!(model)
    @test JuMP.termination_status(model) == MOI.OPTIMAL
    @test _schur(model) isa MadSDP.RootKKTWorkspace
    @test _direction(model) isa MadSDP.NT
end

end
