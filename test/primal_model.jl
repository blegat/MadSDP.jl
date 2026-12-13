module TestPrimalInterface

using Test, LinearAlgebra
import JuMP
import MadSDP
import LowRankOpt as LRO
import NLPModels
import SparseArrays
import MathOptInterface as MOI

@testset "Primal solver statistics and objective constants" begin
    for maximize in (false, true), shift in (7.0, 1e20, -1e20)
        model = JuMP.Model(MadSDP.Optimizer)
        JuMP.set_silent(model)
        JuMP.@variable(model, x)
        if maximize
            JuMP.@constraint(model, x <= 2)
            JuMP.@objective(model, Max, 3x + shift)
        else
            JuMP.@constraint(model, x >= 1)
            JuMP.@objective(model, Min, 3x + shift)
        end
        JuMP.optimize!(model)
        optimizer = JuMP.unsafe_backend(model)
        @test optimizer.model isa LRO.Model
        @test optimizer.solver.inner.model === optimizer.model
        @test optimizer.model.meta.nvar == 1
        @test JuMP.termination_status(model) == MOI.OPTIMAL
        @test JuMP.value(x) ≈ (maximize ? 2 : 1) atol = 1e-5
        @test JuMP.objective_value(model) ≈ (maximize ? 6 : 3) + shift atol =
            1e-5
        @test MOI.get(optimizer, LRO.DualObjective()) ≈ (maximize ? -6 : 3) atol =
            1e-5
        @test MOI.get(optimizer, MOI.DualObjectiveValue()) ≈
              JuMP.objective_value(model) atol = 1e-5
        @test optimizer.solver.stats.solution ≈ [JuMP.value(x)]
        expected =
            maximize ? -JuMP.objective_value(model) :
            JuMP.objective_value(model)
        @test NLPModels.obj(optimizer.model, optimizer.solver.stats.solution) ≈
              expected
        @test optimizer.solver.stats.objective ≈ expected
        @test MadSDP.primal_objective(optimizer.solver.inner) ≈ expected
        @test MadSDP.dual_objective(optimizer.solver.inner) ≈ expected atol =
            1e-5
    end
end

@testset "PSD constraint blocks use ordinary primal variables" for schur in (
    MadSDP.DenseCholesky(),
    MadSDP.QRSchur(),
    MadSDP.AugmentedKKT(),
    MadSDP.RootKKT(),
)
    model = JuMP.Model(MadSDP.Optimizer)
    JuMP.set_silent(model)
    policy = LRO.MinNonzeros(0)
    JuMP.set_attribute(model, "dense_condition", policy)
    JuMP.set_attribute(model, "schur", schur)
    JuMP.@variable(model, t)
    JuMP.@constraint(model, [t 1; 1 t] in JuMP.PSDCone())
    JuMP.@objective(model, Min, t + 5)
    JuMP.optimize!(model)
    optimizer = JuMP.unsafe_backend(model)
    @test optimizer.solver.dense_condition === policy
    @test optimizer.model.meta.nvar == 1
    @test optimizer.model.meta.ncon == 4
    @test JuMP.objective_value(model) ≈ 6 atol = 1e-5
    @test MadSDP.primal_objective(optimizer.solver.inner) ≈ 6 atol = 1e-5
    @test MadSDP.dual_objective(optimizer.solver.inner) ≈ 6 atol = 1e-5
    primal = optimizer.solver.stats.solution
    multipliers = optimizer.solver.stats.multipliers
    @test norm(
        NLPModels.grad(optimizer.model, primal) +
        NLPModels.jtprod(optimizer.model, primal, multipliers),
        Inf,
    ) < 1e-5
    @test optimizer.solver.inner.workspace isa LRO.ModelWorkspace
    @test optimizer.solver.inner.model === optimizer.model
    @test MOI.get(optimizer, LRO.DualSolution()) isa LRO.AbstractConeVector
end

@testset "Dense condition from the optimizer" begin
    model = JuMP.Model(MadSDP.Optimizer)
    JuMP.set_silent(model)
    condition = LRO.MinNonzeros(0)
    JuMP.set_attribute(model, "dense_condition", condition)
    JuMP.@variable(model, t)
    JuMP.@constraint(model, [t 1; 1 t] in JuMP.PSDCone())
    JuMP.@objective(model, Min, t)
    JuMP.optimize!(model)
    @test JuMP.objective_value(model) ≈ 1 atol = 1e-5
    @test JuMP.unsafe_backend(model).solver.dense_condition === condition
end

@testset "Unsupported models" begin
    one = SparseArrays.sparse(ones(1, 1))
    data = ([one], reshape([one], 1, 1), [1.0], SparseArrays.spzeros(0))
    model = LRO.Model(
        data...,
        SparseArrays.spzeros(1, 0),
        [1];
        d_eq = SparseArrays.sparsevec([1.0]),
        C_eq = one,
    )
    # Only the KKT components keep the equality block.
    @test_throws ArgumentError MadSDP.MadSDPSolver(
        model;
        schur = MadSDP.DenseCholesky(),
    )
    parent = LRO.Model(data..., SparseArrays.spzeros(1, 0), [1])
    dual = LRO.DualModel(
        parent,
        [copy(one)],
        parent.A,
        parent.d_lin,
        parent.C_lin,
        [1],
    )
    @test_throws ArgumentError MadSDP.MadSDPSolver(dual)
end

end
