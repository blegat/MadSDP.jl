module TestSOC
using Test, LinearAlgebra, SparseArrays
import MadSDP
import LowRankOpt as LRO
import NLPModels
import JuMP
import MathOptInterface as MOI

@testset "Lorentz Jordan algebra and NT scaling" begin
    x, y = [3.0, 1, 0.5], [4.0, -1, 1]
    out, tmp = zeros(3), zeros(3)
    MadSDP._soc_product!(tmp, x, y)
    MadSDP._soc_ldiv!(out, x, tmp)
    @test out ≈ y
    MadSDP._soc_inverse!(out, x)
    MadSDP._soc_product!(tmp, x, out)
    @test tmp ≈ [1, 0, 0]
    MadSDP._soc_sqrt!(out, x, sqrt(MadSDP._soc_det(x)))
    MadSDP._soc_product!(tmp, out, out)
    @test tmp ≈ x
    model = LRO.Model(
        Matrix{Float64}[],
        (),
        [-1.0],
        spzeros(0),
        spzeros(1, 0),
        Int[],
    )
    LRO.append_second_order_constraints!(
        model,
        sparse(reshape([1.0, 0, 0], 3, 1)),
        zeros(3),
        [3],
    )
    b = MadSDP.SOCBlock(model, LRO.SOCIndex(1))
    b.X .= x
    b.S .= y
    @test MadSDP.prepare_soc!(b)
    @test b.G*b.G*b.S ≈ b.X
    @test b.F*b.X ≈ b.G*b.S
    @test b.G*b.F' ≈ I(3)
    @test dot(b.lambda, b.lambda) ≈ dot(b.X, b.S)
    b = MadSDP.SOCBlock(model, LRO.SOCIndex(1), MadSDP.HKM())
    b.X .= x
    b.S .= y
    @test MadSDP.prepare_soc!(b)
    J = Diagonal([1, -1, -1])
    Si = J * y / MadSDP._soc_det(y)
    @test b.G' * b.G ≈ x * Si' + Si * x' - dot(x, y) / MadSDP._soc_det(y) * J
    @test b.G' * b.G * y ≈ x
    @test b.G' * MadSDP._soc_target!(out, b, 0.1, false) ≈ 0.2Si - x
    b.X .= [1, 2, 0]
    @test !MadSDP.prepare_soc!(b)
    b = MadSDP.SOCBlock(model, LRO.SOCIndex(1))
    # Roundoff puts `λ` out of the cone for these interior points.
    b.X .= [1.0000000000001, 1, 0]
    b.S .= [1000.0000000010001, -600, 800]
    @test MadSDP._soc_interior(b.X) && MadSDP._soc_interior(b.S)
    @test !MadSDP.prepare_soc!(b) || MadSDP._soc_interior(b.lambda)
    for (state, direction) in (
        (x, [-4.0, 1, 0]),
        (x, [-1.0, 0, 0]),
        (x, [1.0, 0, 0]),
        (x, [0.0, 1, 0]),
        (x, [-1.0, 1, 0]),
        (x, [1.0, 1, 0]),
    )
        bound = MadSDP._soc_max_step(state, direction)
        @test bound > 0
        if isfinite(bound)
            @test MadSDP._soc_interior(state+0.999bound*direction)
            @test !MadSDP._soc_interior(state+1.001bound*direction)
        end
    end
end

function _rotated_block(direction, dimension = 3)
    model = LRO.Model(
        Matrix{Float64}[],
        (),
        [-1.0],
        spzeros(0),
        spzeros(1, 0),
        Int[],
    )
    LRO.append_second_order_constraints!(
        model,
        sparse(ones(dimension, 1)),
        zeros(dimension),
        [dimension],
        [true],
    )
    standard = LRO.Model(
        Matrix{Float64}[],
        (),
        [-1.0],
        spzeros(0),
        spzeros(1, 0),
        Int[],
    )
    LRO.append_second_order_constraints!(
        standard,
        sparse(ones(dimension, 1)),
        zeros(dimension),
        [dimension],
    )
    return MadSDP.SOCBlock.((model, standard), LRO.SOCIndex(1), direction)
end

@testset "Rotated scaling: $direction" for direction in
                                           (MadSDP.NT(), MadSDP.HKM())
    b, s = _rotated_block(Ref(direction), 4)
    @test b.rotated && !s.rotated
    b.X .= [3, 1, 0.5, -1]
    b.S .= [1, 2, 1, 0.5]
    b.delX .= [-1, 2, 1, 3]
    b.delS .= [2, -1, 0.5, 1]
    for f in (:X, :S, :delX, :delS)
        getfield(s, f) .= LRO.rotate_soc(getfield(b, f))
    end
    @test MadSDP._soc_det(b.X, true) ≈ MadSDP._soc_det(s.X)
    for (x, dx) in ((:X, :delX), (:S, :delS)), sign in (-1, 1)
        @test MadSDP._soc_max_step(
            getfield(b, x),
            sign * getfield(b, dx),
            true,
        ) ≈ MadSDP._soc_max_step(getfield(s, x), sign * getfield(s, dx))
    end
    @test MadSDP.prepare_soc!(b)
    @test MadSDP.prepare_soc!(s)
    @test b.lambda ≈ s.lambda
    @test b.G * b.S ≈ s.G * s.S
    @test b.G' * b.G * b.S ≈ b.X
    MadSDP.soc_correction!.((b, s))
    @test b.correction ≈ s.correction
    @test MadSDP._soc_target!(zeros(4), b, 0.1, true) ≈
          MadSDP._soc_target!(zeros(4), s, 0.1, true)
    b.X .= [1, 1, 2, 0]
    @test !MadSDP.prepare_soc!(b)
end

# The smallest entries are lost to roundoff in standard coordinates.
@testset "Rotated cone near the boundary: $direction" for direction in (
    MadSDP.NT(),
    MadSDP.HKM(),
)
    b, s = _rotated_block(Ref(direction))
    b.X .= [1e-14, 1e6, 0]
    b.S .= [1, 1e-20, 0]
    s.S .= LRO.rotate_soc(b.S)
    @test !MadSDP._soc_interior(s.S)
    @test MadSDP.prepare_soc!(b)
    @test b.G' * (b.G * b.S) ≈ b.X rtol = 1e-12
    @test (b.G'*(b.G*b.S))[1] ≈ b.X[1] rtol = 1e-12
end

# With `[a b; b c] ↔ ((a + c) / √2, (a - c) / √2, √2 b)`, the PSD and
# second-order cones and their inner products are the same. In rotated
# coordinates, it is `(a, c, √2 b)`.
@testset "Same iterates as the isometric 2 × 2 PSD block: $direction" for direction in
                                                                          (
    MadSDP.NT(),
    MadSDP.HKM(),
)
    solutions = map((nothing, false, true)) do rotated
        m = JuMP.Model(MadSDP.Optimizer)
        JuMP.set_silent(m)
        JuMP.set_attribute(m, "direction", direction)
        JuMP.set_attribute(m, "max_iter", 3)
        JuMP.set_attribute(m, "initial_point", MadSDP.ScaledIdentity(10.0))
        # The second-order cones always use NT
        JuMP.set_attribute(m, "direction", MadSDP.NT())
        JuMP.@variable(m, x[1:2])
        r = sqrt(2)
        if rotated === true
            JuMP.@constraint(m, [x[1], x[2], r] in MOI.RotatedSecondOrderCone(3))
        elseif rotated === false
            JuMP.@constraint(
                m,
                [(x[1] + x[2]) / r, (x[1] - x[2]) / r, r] in
                MOI.SecondOrderCone(3)
            )
        else
            JuMP.@constraint(m, [x[1] 1; 1 x[2]] in JuMP.PSDCone())
        end
        JuMP.@constraint(m, x[1] >= 0.1)
        JuMP.@objective(m, Min, x[1] + 2x[2])
        JuMP.optimize!(m)
        solver = JuMP.unsafe_backend(m).solver.inner
        @test length(solver.soc) == Int(!isnothing(rotated))
        @test all(b -> b.rotated == rotated, solver.soc)
        @test solver.iter == 3
        return [solver.y; solver.x; solver.z; solver.mu]
    end
    @test solutions[1] ≈ solutions[2] rtol = 1e-8
    @test solutions[1] ≈ solutions[3] rtol = 1e-8
end

@testset "Native SOC and rotated SOC solves" begin
    for rotated in (false, true),
        step in (MadSDP.EigenStep(), MadSDP.CholeskyBacktrack()),
        centering in (
            MadSDP.Mehrotra(),
            MadSDP.Mehrotra(; corrections = 2, scale_residuals = true),
        )

        m = JuMP.Model(MadSDP.Optimizer)
        JuMP.set_silent(m)
        JuMP.set_attribute(m, "step", step)
        JuMP.set_attribute(m, "centering", centering)
        JuMP.set_attribute(m, "tol", 1e-10)
        JuMP.@variable(m, t)
        constraint = if rotated
            JuMP.@constraint(m, [t, 0.5, 3, 4] in MOI.RotatedSecondOrderCone(4))
        else
            JuMP.@constraint(m, [t, 3, 4] in MOI.SecondOrderCone(3))
        end
        JuMP.@objective(m, Min, t+2)
        JuMP.optimize!(m)
        opt = JuMP.unsafe_backend(m)
        @test JuMP.termination_status(m) == MOI.OPTIMAL
        @test JuMP.value(t) ≈ (rotated ? 25 : 5) atol=1e-5
        @test JuMP.dual(constraint) ≈
              (rotated ? [1, 50, -6, -8] : [1, -0.6, -0.8]) atol=1e-4
        @test LRO.num_second_order_cones(opt.model) == 1
        @test LRO.num_matrices(opt.model) == 0
        @test MOI.supports_constraint(
            opt,
            MOI.VectorAffineFunction{Float64},
            MOI.SecondOrderCone,
        )
        @test LRO.is_rotated(opt.model, LRO.SOCIndex(1)) == rotated
        @test !occursin("Bridge", sprint(JuMP.print_active_bridges, m))
        @test isempty(opt.solver.inner.blocks)
        @test opt.model.meta.nvar == 1
        @test norm(
            NLPModels.grad(opt.model, opt.solver.stats.solution)+NLPModels.jtprod(
                opt.model,
                opt.solver.stats.solution,
                opt.solver.stats.multipliers,
            ),
            Inf,
        ) < 1e-6
        @test MOI.get(opt, MOI.DualObjectiveValue()) ≈ JuMP.objective_value(m) atol=1e-5
    end
end

@testset "Equalities, interval, SOC and PSD together" begin
    m = JuMP.Model(MadSDP.Optimizer)
    JuMP.set_silent(m)
    JuMP.@variable(m, x)
    JuMP.@variable(m, t)
    JuMP.@variable(m, u)
    JuMP.@constraint(m, x == 1)
    JuMP.@constraint(m, 0 <= x <= 3)
    JuMP.@constraint(m, [t, x, 2] in MOI.SecondOrderCone(3))
    JuMP.@constraint(m, [u 1; 1 u] in JuMP.PSDCone())
    JuMP.@objective(m, Min, t+u)
    JuMP.optimize!(m)
    o = JuMP.unsafe_backend(m)
    @test JuMP.termination_status(m) == MOI.OPTIMAL
    @test JuMP.objective_value(m) ≈ sqrt(5)+1 atol=1e-5
    @test o.model.meta.nvar == 3
    @test o.model.meta.ncon == 10
    @test o.model.dim.num_scalars == 3
    @test o.model.dim.second_order_dimensions == [3]
    @test o.model.dim.side_dimensions == [2]
    @test norm(
        NLPModels.grad(o.model, o.solver.stats.solution)+NLPModels.jtprod(
            o.model,
            o.solver.stats.solution,
            o.solver.stats.multipliers,
        ),
        Inf,
    ) < 1e-6
end
@testset "Native SOC for AugmentedKKT" begin
    for direction in (MadSDP.NT(), MadSDP.HKM()), psd in (false, true)
        m = JuMP.Model(MadSDP.Optimizer)
        JuMP.set_silent(m)
        JuMP.set_attribute(m, "tol", 1e-10)
        JuMP.set_attribute(m, "direction", direction)
        JuMP.set_attribute(m, "schur", MadSDP.AugmentedKKT())
        JuMP.@variable(m, x)
        JuMP.@variable(m, t)
        JuMP.@constraint(m, x == 3)
        soc = JuMP.@constraint(m, [t, x, 4] in MOI.SecondOrderCone(3))
        objective = t + 2
        if psd
            JuMP.@variable(m, u)
            JuMP.@constraint(m, [u 1; 1 u] in JuMP.PSDCone())
            objective += u
        end
        JuMP.@objective(m, Min, objective)
        JuMP.optimize!(m)
        o = JuMP.unsafe_backend(m)
        @test JuMP.termination_status(m) == MOI.OPTIMAL
        @test JuMP.value(x) ≈ 3 atol=1e-6
        @test JuMP.value(t) ≈ 5 atol=1e-6
        @test JuMP.objective_value(m) ≈ (psd ? 8 : 7) atol=1e-6
        @test MOI.get(o, MOI.DualObjectiveValue()) ≈ JuMP.objective_value(m) atol=1e-6
        @test LRO.primal_model(o.solver.inner.model) === o.model
        @test MOI.supports_constraint(
            o,
            MOI.VectorAffineFunction{Float64},
            MOI.SecondOrderCone,
        )
        @test JuMP.dual(soc) ≈ [1, -0.6, -0.8] atol=1e-4
        @test LRO.num_second_order_cones(o.model) == 1
        @test LRO.num_matrices(o.model) == Int(psd)
        @test length(o.solver.inner.blocks) == Int(psd)
        @test length(o.solver.inner.equality.eta) == 1
        @test o.solver.inner.n_scalar == 0
        @test norm(
            NLPModels.grad(o.model, o.solver.stats.solution)+NLPModels.jtprod(
                o.model,
                o.solver.stats.solution,
                o.solver.stats.multipliers,
            ),
            Inf,
        ) < 1e-6
    end
end

@testset "SOC support follows the KKT component" begin
    model = LRO.Model(
        Matrix{Float64}[],
        (),
        [-1.0],
        spzeros(0),
        spzeros(1, 0),
        Int[],
    )
    LRO.append_second_order_constraints!(
        model,
        sparse([1.0; 0; 0;;]),
        [0.0, 3, 4],
        [3],
    )
    F = MOI.VectorAffineFunction{Float64}
    for options in (
        (; schur = MadSDP.RootKKT()),
        (; schur = MadSDP.RootKKT(cone_hessian = true)),
        (; schur = MadSDP.AugmentedKKT()),
        (; direction = MadSDP.HKM()),
    )
        opt = MadSDP.Optimizer()
        for (key, value) in pairs(options)
            MOI.set(opt, MOI.RawOptimizerAttribute(string(key)), value)
        end
        @test MOI.supports_constraint(opt, F, MOI.SecondOrderCone)
        @test length(MadSDP.MadSDPSolver(model; options...).soc) == 1
    end
    for options in (
        (; schur = MadSDP.DenseCholesky()),
        (; schur = MadSDP.MadNLPSchur()),
        (; schur = MadSDP.QRSchur()),
        (; algorithm = MadSDP.DualCentering()),
    )
        opt = MadSDP.Optimizer()
        for (key, value) in pairs(options)
            MOI.set(opt, MOI.RawOptimizerAttribute(string(key)), value)
        end
        @test !MOI.supports_constraint(opt, F, MOI.SecondOrderCone)
        @test_throws "does not support second-order cones" MadSDP.MadSDPSolver(
            model;
            options...,
        )
    end
end

@testset "Explicit MOI bridge for PSD-only dual centering" begin
    model = JuMP.Model(
        JuMP.optimizer_with_attributes(
            MadSDP.Optimizer,
            "algorithm" => MadSDP.DualCentering(),
        ),
    )
    JuMP.set_silent(model)
    JuMP.add_bridge(model, MOI.Bridges.Constraint.SOCtoPSDBridge)
    JuMP.@variable(model, t)
    soc = JuMP.@constraint(model, [t + 10, 3, 4] in MOI.SecondOrderCone(3))
    JuMP.@objective(model, Min, t)
    JuMP.optimize!(model)
    @test JuMP.termination_status(model) == MOI.OPTIMAL
    @test JuMP.value(t) ≈ -5 atol=1e-5
    @test JuMP.dual(soc) ≈ [1, -0.6, -0.8] atol=1e-4
    @test occursin("SOCtoPSDBridge", sprint(JuMP.print_active_bridges, model))
    @test JuMP.unsafe_backend(model).model.msizes == [3]
end

end
