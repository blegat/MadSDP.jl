module TestTermination

using Test
using SparseArrays
import LowRankOpt as LRO
import MadNLP
import MadSDP
import MathOptInterface as MOI

function scalar_solver(; kws...)
    one = sparse(ones(1, 1))
    model = LRO.Model(
        [one],
        reshape([one], 1, 1),
        [1.0],
        spzeros(0),
        spzeros(1, 0),
        [1],
    )
    return MadSDP.MadSDPSolver(model; kws...)
end

@testset "Small barrier parameter does not certify optimality" begin
    for (x, s, y) in ((2.0, 0.0, 1.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0))
        solver = scalar_solver()
        MadSDP.initialize!(solver)
        solver.blocks[1].X[1, 1] = x
        solver.blocks[1].S[1, 1] = s
        solver.y[1] = y
        solver.mu = 0.0
        MadSDP.update_residuals!(solver)
        MadSDP.update_termination!(solver)
        @test solver.status == MadNLP.SEARCH_DIRECTION_BECOMES_TOO_SMALL
        @test max(solver.inf_pr, solver.inf_du, solver.inf_compl) >
              solver.opt.tol
    end
    solver = scalar_solver()
    MadSDP.initialize!(solver)
    solver.blocks[1].X[1, 1] = 1.0
    solver.blocks[1].S[1, 1] = 0.0
    solver.y[1] = 1.0
    solver.mu = 0.0
    MadSDP.update_residuals!(solver)
    MadSDP.update_termination!(solver)
    @test solver.status == MadNLP.SOLVE_SUCCEEDED
    @test max(solver.inf_pr, solver.inf_du, solver.inf_compl) == 0
    @test MadSDP._solvercore_status(
        MadNLP.SEARCH_DIRECTION_BECOMES_TOO_SMALL,
    ) == :small_step
end

@testset "Primal feasibility uses the original constraint units" begin
    source=MOI.Utilities.Model{Float64}()
    x=MOI.add_variable(source)
    MOI.add_constraint(
        source,
        MOI.VectorAffineFunction(
            [MOI.VectorAffineTerm(1, MOI.ScalarAffineTerm(1.0, x))],
            [-1e6],
        ),
        MOI.Zeros(1),
    )
    optimizer=MadSDP.Optimizer()
    MOI.copy_to(optimizer, source)
    solver=MadSDP.MadSDPSolver(
        optimizer.model;
        schur = MadSDP.RootKKT(cone_hessian = true),
    )
    MadSDP.initialize!(solver)
    solver.y[1]=1e6+1e-4
    MadSDP.update_residuals!(solver)
    MadSDP.update_termination!(solver)
    @test solver.inf_pr ≈ 1e-4 rtol=1e-5
    @test solver.status != MadNLP.SOLVE_SUCCEEDED
    solver.y[1]=1e6
    MadSDP.update_residuals!(solver)
    MadSDP.update_termination!(solver)
    @test solver.status == MadNLP.SOLVE_SUCCEEDED
end
@testset "Objective shifts preserve convergence" begin
    for algorithm in (
        MadSDP.PrimalDual(MadSDP.NT(), MadSDP.EigenStep(), MadSDP.Mehrotra()),
        MadSDP.DualCentering(),
    )
        solver = scalar_solver(;
            algorithm,
            initial_point = MadSDP.ScaledIdentity(1.0),
        )
        for shift in (0.0, 1e20, -1e20)
            solver.model.objective_constant = shift
            MadSDP.initialize!(solver)
            MadSDP.update_termination!(solver)
            @test solver.inf_compl ≈ 1
            @test solver.status == MadNLP.REGULAR
            @test solver.obj_val == shift
            @test MadSDP.primal_objective(solver) == shift
            @test MadSDP.dual_objective(solver) == shift - 1
        end
    end
end

end
