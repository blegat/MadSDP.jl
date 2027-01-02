module TestStartingValues

using Test, LinearAlgebra
import JuMP
import MadNLP
import MadSDP
import MathOptInterface as MOI

function build()
    model = JuMP.Model(MadSDP.Optimizer)
    JuMP.set_silent(model)
    JuMP.@variable(model, x[1:3])
    JuMP.@variable(model, t)
    c = (
        lower = JuMP.@constraint(model, x[1] >= 1),
        eq = JuMP.@constraint(model, x[1] + x[2] == 3),
        soc = JuMP.@constraint(
            model,
            [t, x[1], x[2]] in JuMP.SecondOrderCone()
        ),
        psd = JuMP.@constraint(model, [x[3] x[1]; x[1] 1] in JuMP.PSDCone()),
    )
    JuMP.@objective(model, Min, x[2] + x[3] + t)
    return model, [x; t], c
end

inner(model) = JuMP.unsafe_backend(model).solver.inner

# The iterates at the start are the ones given in the constraints of the user.
@testset "Starting values of every cone" begin
    model, x, c = build()
    JuMP.set_start_value.(x, [2, 1, 5, 3])
    JuMP.set_dual_start_value(c.lower, 2)
    JuMP.set_dual_start_value(c.eq, -3)
    JuMP.set_dual_start_value(c.soc, [2, 1, 0])
    JuMP.set_dual_start_value(c.psd, [2 1; 1 3])
    JuMP.set_attribute(model, "max_iter", 0)
    JuMP.optimize!(model)
    solver = inner(model)
    @test solver.y == [2, 1, 5, 3]
    @test solver.z == [1]
    @test solver.x == [2]
    @test only(solver.soc).S == [3, 2, 1]
    @test only(solver.soc).X == [2, 1, 0]
    @test only(solver.blocks).S == [5 2; 2 1]
    @test only(solver.blocks).X == [2 1; 1 3]
    # Same residuals and objective values as from the values of the user
    @test JuMP.dual(c.eq) == -3
    @test JuMP.dual(c.lower) == 2
    JuMP.set_attribute(model, "max_iter", 100)
    JuMP.optimize!(model)
    @test JuMP.termination_status(model) == MOI.OPTIMAL
end

# These are in the rotated cone but not in the second-order cone
@testset "Starting values of a rotated cone" begin
    model = JuMP.Model(MadSDP.Optimizer)
    JuMP.set_silent(model)
    JuMP.@variable(model, x[1:2])
    JuMP.@constraint(model, c, [x; 1] in JuMP.RotatedSecondOrderCone())
    JuMP.@objective(model, Min, x[1] + 2x[2])
    JuMP.set_start_value.(x, [1, 2])
    JuMP.set_dual_start_value(c, [1, 2, -1])
    JuMP.set_attribute(model, "max_iter", 0)
    JuMP.optimize!(model)
    cone = only(inner(model).soc)
    @test cone.rotated
    @test cone.S == [1, 2, 1]
    @test cone.X == [1, 2, -1]
    JuMP.set_attribute(model, "max_iter", 100)
    JuMP.optimize!(model)
    @test JuMP.termination_status(model) == MOI.OPTIMAL
    @test JuMP.objective_value(model) ≈ 2 rtol = 1e-6
end

@testset "Identity without dual start" begin
    model, x, _ = build()
    JuMP.set_start_value.(x, [2, 1, 5, 3])
    JuMP.set_attribute(model, "max_iter", 0)
    JuMP.optimize!(model)
    solver = inner(model)
    @test solver.y == [2, 1, 5, 3]
    @test solver.x == [1]
    @test only(solver.soc).X == [sqrt(2), 0, 0]
    @test only(solver.blocks).X == I(2)
    @test iszero(solver.equality.eta)
end

# The constraints are violated at `x = 0` so the slacks are needed
@testset "Same iterates as ScaledIdentity" begin
    iterates = map((false, true)) do start
        model, _, c = build()
        if start
            for set_start in (JuMP.set_start_value, JuMP.set_dual_start_value)
                # The start of the value of `x[1] >= 1` includes the constant
                shift = set_start === JuMP.set_start_value ? 1 : 0
                set_start(c.lower, 10 + shift)
                set_start(c.soc, [10sqrt(2), 0, 0])
                set_start(c.psd, 10 * Matrix(I, 2, 2))
            end
        else
            initial_point = MadSDP.ScaledIdentity(10.0)
            JuMP.set_attribute(model, "initial_point", initial_point)
        end
        JuMP.set_attribute(model, "max_iter", 3)
        JuMP.optimize!(model)
        solver = inner(model)
        @test solver.iter == 3
        return [solver.y; solver.x; solver.z; vec(only(solver.blocks).X)]
    end
    @test iterates[1] == iterates[2]
end

@testset "Starting values outside the cones: $cone" for cone in
                                                        (:lower, :soc, :psd)
    model, x, c = build()
    JuMP.optimize!(model)
    expected = JuMP.objective_value(model)
    iterations = inner(model).iter
    JuMP.set_start_value.(x, [2, 1, 5, 3])
    bad = (lower = -1, soc = [1, 1, 0], psd = [1 1; 1 1])
    JuMP.set_dual_start_value(c[cone], bad[cone])
    @test_logs (:warn,) JuMP.optimize!(model)
    @test JuMP.termination_status(model) == MOI.OPTIMAL
    @test JuMP.objective_value(model) ≈ expected
    @test inner(model).iter == iterations
end

end
