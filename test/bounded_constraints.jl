module TestBoundedConstraints
using Test, LinearAlgebra, SparseArrays
import JuMP
import MadSDP
import MadNLP
import LowRankOpt as LRO
import NLPModels
import MathOptInterface as MOI

@testset "Bridged scalar inequalities" begin
    for upper in (false, true),
        interval in (false, true),
        schur in (MadSDP.RootKKT(), MadSDP.DenseCholesky())

        m = JuMP.Model(MadSDP.Optimizer)
        JuMP.set_silent(m)
        JuMP.set_attribute(m, "schur", schur)
        JuMP.@variable(m, x)
        c = if interval
            JuMP.@constraint(m, 1 <= 2x+3 <= 7)
        elseif upper
            JuMP.@constraint(m, 2x+3 <= 7)
        else
            JuMP.@constraint(m, 2x+3 >= 1)
        end
        if upper
            JuMP.@objective(m, Max, 3x+2)
        else
            JuMP.@objective(m, Min, 3x+2)
        end
        JuMP.optimize!(m)
        opt = JuMP.unsafe_backend(m)
        @test JuMP.termination_status(m) == MOI.OPTIMAL
        @test JuMP.value(x) ≈ (upper ? 2 : -1) atol=1e-5
        @test JuMP.dual(c) ≈ (upper ? -1.5 : 1.5) atol=1e-5
        @test opt.model.meta.nvar == 1
        @test opt.model.meta.ncon == (interval ? 2 : 1)
        @test all(iszero, opt.model.meta.lcon)
        @test all(==(Inf), opt.model.meta.ucon)
        @test norm(
            NLPModels.grad(opt.model, opt.solver.stats.solution) +
            NLPModels.jtprod(
                opt.model,
                opt.solver.stats.solution,
                opt.solver.stats.multipliers,
            ),
            Inf,
        ) < 1e-5
        @test MOI.get(opt, MOI.DualObjectiveValue()) ≈ JuMP.objective_value(m) atol=1e-5
    end
end

@testset "Equality support follows the KKT component" begin
    F, S = MOI.VectorAffineFunction{Float64}, MOI.Zeros
    @test LRO.support_cone(MadSDP.Solver, S)
    @test LRO.support_cone(MadSDP.RootKKT, S)
    @test !LRO.support_cone(MadSDP.DenseCholesky, S)
    for (attribute, value, native) in (
        ("direction", MadSDP.HKM(), true),
        ("schur", MadSDP.RootKKT(cone_hessian = true), true),
        ("schur", MadSDP.DenseCholesky(), false),
        ("algorithm", MadSDP.DualCentering(), false),
    )
        model = JuMP.Model(
            JuMP.optimizer_with_attributes(
                MadSDP.Optimizer,
                attribute => value,
            ),
        )
        opt = JuMP.unsafe_backend(model)
        @test MOI.supports_constraint(opt, F, S) == native
        @test MOI.supports_constraint(opt, F, MOI.Nonnegatives) ==
              !(value isa MadSDP.DualCentering)
        if MOI.supports_constraint(JuMP.backend(model), F, S)
            bridges = sprint(
                JuMP.print_active_bridges,
                model,
                Vector{JuMP.AffExpr},
                S,
            )
            @test occursin("bridged by:", bridges) == !native
        else
            @test !native
        end
    end
end

@testset "Dense Schur receives only constraint types it accepts" begin
    model = JuMP.Model(
        JuMP.optimizer_with_attributes(
            MadSDP.Optimizer,
            "schur" => MadSDP.DenseCholesky(),
        ),
    )
    JuMP.set_silent(model)
    JuMP.@variable(model, x)
    eq = JuMP.@constraint(model, 2x == 4)
    JuMP.@objective(model, Min, x)
    JuMP.optimize!(model)
    opt = JuMP.unsafe_backend(model)
    @test isempty(opt.model.d_eq)
    @test isempty(opt.model.meta.jfix)
    @test JuMP.termination_status(model) == MOI.OPTIMAL
    @test JuMP.value(x) ≈ 2 atol=1e-5
    @test JuMP.dual(eq) ≈ 0.5 atol=1e-5
end

@testset "Equality with and without PSD blocks" begin
    for psd in (false, true)
        m = JuMP.Model(MadSDP.Optimizer)
        JuMP.set_silent(m)
        JuMP.@variable(m, x)
        c = JuMP.@constraint(m, 2x+3 == 7)
        if psd
            JuMP.@variable(m, t)
            JuMP.@constraint(m, [t x; x t] in JuMP.PSDCone())
            JuMP.@objective(m, Min, t+1)
        else
            JuMP.@objective(m, Min, x+1)
        end
        JuMP.optimize!(m)
        opt = JuMP.unsafe_backend(m)
        @test JuMP.termination_status(m) == MOI.OPTIMAL
        @test JuMP.value(x) ≈ 2 atol=1e-5
        @test JuMP.objective_value(m) ≈ 3 atol=1e-5
        @test JuMP.dual(c) ≈ 0.5 atol=1e-5
        @test length(opt.solver.inner.equality.eta) == 1
        @test opt.solver.inner.n_scalar == 0
        @test norm(
            NLPModels.grad(opt.model, opt.solver.stats.solution) +
            NLPModels.jtprod(
                opt.model,
                opt.solver.stats.solution,
                opt.solver.stats.multipliers,
            ),
            Inf,
        ) < 1e-5
        @test MOI.get(opt, MOI.DualObjectiveValue()) ≈ 3 atol=1e-5
    end
end
@testset "Scalar and vector equalities share one KKT block" begin
    model = JuMP.Model(MadSDP.Optimizer)
    JuMP.set_silent(model)
    JuMP.set_attribute(model, "tol", 1e-9)
    JuMP.@variable(model, x[1:4])
    scalar = JuMP.@constraint(model, 2x[1] == 4)
    lower = JuMP.@constraint(model, x[1] + x[2] >= 0)
    active = JuMP.@constraint(model, 2x[4] >= 6)
    vector = JuMP.@constraint(model, [3x[2] - 9, x[3] + 1] in MOI.Zeros(2))
    JuMP.@objective(model, Min, 2x[1] - 6x[2] + 3x[3] + x[4])
    JuMP.optimize!(model)
    opt = JuMP.unsafe_backend(model)
    @test JuMP.termination_status(model) == MOI.OPTIMAL
    @test JuMP.value.(x) ≈ [2, 3, -1, 3] atol=1e-6
    @test JuMP.dual(scalar) ≈ 1 atol=1e-6
    @test JuMP.dual(vector) ≈ [-2, 3] atol=1e-6
    @test JuMP.dual(lower) ≈ 0 atol=1e-6
    @test JuMP.dual(active) ≈ 0.5 atol=1e-6
    @test size(opt.model.C_lin) == (4, 2)
    @test size(opt.model.C_eq) == (4, 3)
    schur = MOI.RawOptimizerAttribute("schur")
    @test_throws MOI.SetAttributeNotAllowed MOI.set(
        opt,
        schur,
        MadSDP.DenseCholesky(),
    )
    MOI.set(opt, schur, MadSDP.RootKKT())
    @test MOI.get(opt, schur) isa MadSDP.RootKKT
end

@testset "Direct dense Schur rejects the equality block" begin
    model = LRO.Model(
        Matrix{Float64}[],
        (),
        zeros(1),
        spzeros(0),
        spzeros(1, 0),
        Int[];
        d_eq = sparsevec([2.0]),
        C_eq = sparse(ones(1, 1)),
    )
    @test_throws ArgumentError MadSDP.MadSDPSolver(
        model;
        schur = MadSDP.DenseCholesky(),
    )
end

@testset "Equalities fixing a bounded variable" begin
    m = JuMP.Model(MadSDP.Optimizer)
    JuMP.set_silent(m)
    JuMP.@variable(m, 0 <= x <= 1)
    JuMP.@variable(m, y)
    JuMP.@constraint(m, y == 0)
    JuMP.@constraint(m, x+y == 1)
    JuMP.@objective(m, Min, x+2y)
    JuMP.optimize!(m)
    o = JuMP.unsafe_backend(m)
    @test JuMP.termination_status(m) == MOI.OPTIMAL
    @test JuMP.value(x) ≈ 1 atol=1e-7
    @test JuMP.value(y) ≈ 0 atol=1e-7
    @test norm(
        NLPModels.grad(o.model, o.solver.stats.solution) + NLPModels.jtprod(
            o.model,
            o.solver.stats.solution,
            o.solver.stats.multipliers,
        ),
        Inf,
    ) < 1e-7
end

@testset "Dependent equalities" begin
    m = JuMP.Model(MadSDP.Optimizer)
    JuMP.set_silent(m)
    JuMP.set_attribute(m, "schur", MadSDP.RootKKT())
    JuMP.@variable(m, x)
    JuMP.@constraint(m, x == 1)
    JuMP.@constraint(m, 2x == 2)
    JuMP.@objective(m, Min, x)
    JuMP.optimize!(m)
    o = JuMP.unsafe_backend(m)
    @test JuMP.termination_status(m) == MOI.OPTIMAL
    @test JuMP.value(x) ≈ 1 atol=1e-7
    @test norm(
        NLPModels.grad(o.model, o.solver.stats.solution) + NLPModels.jtprod(
            o.model,
            o.solver.stats.solution,
            o.solver.stats.multipliers,
        ),
        Inf,
    ) < 1e-7
end

end
