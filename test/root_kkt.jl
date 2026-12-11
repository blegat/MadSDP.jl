module TestRootKKT
using Test, LinearAlgebra, SparseArrays
import JuMP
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
@testset "Ignored linear solver option" begin
    model = JuMP.Model(MadSDP.Optimizer)
    JuMP.set_silent(model)
    JuMP.set_attribute(model, "schur", MadSDP.RootKKT(mumps_pivtl = 1e-8))
    JuMP.@variable(model, x)
    JuMP.@constraint(model, [1 x; x 1] in JuMP.PSDCone())
    JuMP.@objective(model, Min, x)
    output = mktemp() do path, io
        redirect_stdout(() -> JuMP.optimize!(model), io)
        close(io)
        return read(path, String)
    end
    @test occursin("mumps_pivtl", output)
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
end
