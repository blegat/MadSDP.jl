# Runs an option set of `options.jl` on SDPLIB and updates its results:
#
#     julia --project=benchmark/sdplib benchmark/sdplib/run.jl default
#
# Give problems after the option set to only run these. The problems whose
# status, iterations or time changed are printed; see also `git diff`.

import LinearAlgebra
using Printf

include("common.jl")
include("options.jl")
include("models.jl")

const TIME_LIMIT = 30.0

LinearAlgebra.BLAS.set_num_threads(1)

problem_options(options::NamedTuple, model) = options
problem_options(options::Function, model) = options(model)

# `RootKKT` stores the coefficients of each block in a dense matrix.
function too_large(options, problem)
    if !(get(options, :schur, nothing) isa MadSDP.RootKKT)
        return false
    end
    m, side = parse(Int, problem["m"]), parse(Int, problem["largest_side"])
    return m * side^2 > 5 * 10^7
end

function residual(madsdp, name)
    return @sprintf("%.1e", MOI.get(madsdp, LRO.RawStatus(name)))
end

# Relative difference between the primal and dual objective values.
function gap(model)
    primal, dual = JuMP.objective_value(model), JuMP.dual_objective_value(model)
    return abs(primal - dual) / (1 + abs(primal) + abs(dual))
end

# The first solve includes the bridges and any other MOI layer. Its time is not
# counted: only MadSDP is then solved again with the model it was given. The time
# is the smallest one, which is the least sensitive to the noise. A problem that is
# not solved is not run again.
function solve(model, problem, options)
    name = problem["problem"]
    madsdp = MadSDP.Optimizer()
    MOI.set(madsdp, MOI.Silent(), true)
    MOI.set(madsdp, MOI.RawOptimizerAttribute("max_wall_time"), TIME_LIMIT)
    for (key, value) in pairs(options)
        MOI.set(madsdp, MOI.RawOptimizerAttribute(string(key)), value)
    end
    JuMP.set_optimizer(model, () -> madsdp)
    JuMP.optimize!(model)
    row = Dict(
        "problem" => name,
        "status" => string(JuMP.termination_status(model)),
        "iterations" => string(MOI.get(model, MOI.BarrierIterations())),
        "objective" => @sprintf("%.7g", JuMP.objective_value(model)),
        "primal_residual" => residual(madsdp, :primal_feas),
        "dual_residual" => residual(madsdp, :dual_feas),
        "gap" => @sprintf("%.1e", gap(model)),
    )
    if !solved(row)
        row["time"] = @sprintf("%.3g", MOI.get(madsdp, MOI.SolveTimeSec()))
        return row
    end
    time = total = 0.0
    GC.gc()
    for _ in 1:20
        next = @elapsed MOI.optimize!(madsdp)
        time = iszero(total) ? next : min(time, next)
        total += next
        if total + next > 5
            break
        end
    end
    row["time"] = @sprintf("%.3g", time)
    reference = parse(Float64, problem["reference"])
    error = abs(JuMP.objective_value(model) - reference)
    if error > 1e-3 * max(1, abs(reference))
        @warn("$name: the objective should be $reference: $(row["objective"])")
    end
    return row
end

function failure(name, status)
    row = Dict(column => "" for column in COLUMNS)
    row["problem"] = name
    row["status"] = status
    return row
end

function describe(row)
    return "$(row["status"]) $(row["iterations"]) it $(row["time"]) s"
end

function changed(old, new)
    if old["status"] != new["status"] || old["iterations"] != new["iterations"]
        return true
    end
    return !isempty(new["time"]) &&
           !(2 / 3 < seconds(new) / seconds(old) < 3 / 2)
end

function main(name, problems)
    option_set = Dict(OPTIONS)[name]
    # Compile everything first
    for problem in PROBLEMS
        if problem["problem"] in ("truss1", "control1", "gpp100")
            model = build(problem["problem"])
            options = problem_options(option_set, model)
            if !isnothing(options)
                solve(model, problem, options)
            end
        end
    end
    results = read_results(name)
    for problem in PROBLEMS
        p = problem["problem"]
        if !isempty(problems) && !(p in problems)
            continue
        end
        model = build(p)
        options = problem_options(option_set, model)
        if isnothing(options)
            continue
        end
        row = if too_large(options, problem)
            failure(p, "TOO_LARGE")
        else
            try
                solve(model, problem, options)
            catch err
                @warn("$p failed", exception = err)
                failure(p, "ERROR")
            end
        end
        old = get(results, p, nothing)
        if isnothing(old)
            println(p, ": ", describe(row))
        elseif changed(old, row)
            println(p, ": ", describe(old), " -> ", describe(row))
        end
        results[p] = row
        write_results(name, results)
    end
    return
end

main(ARGS[1], ARGS[2:end])
