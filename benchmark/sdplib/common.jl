import DelimitedFiles

const RESULTS = joinpath(@__DIR__, "results")
const COLUMNS = [
    "problem",
    "status",
    "iterations",
    "time",
    "objective",
    "primal_residual",
    "dual_residual",
    "gap",
]

# Rows of a CSV file as `Dict`s from the name of the column to its value.
function read_csv(path)
    data, header = DelimitedFiles.readdlm(path, ',', String; header = true)
    return [Dict(zip(vec(header), row)) for row in eachrow(data)]
end

const PROBLEMS = read_csv(joinpath(@__DIR__, "problems.csv"))

result_path(name) = joinpath(RESULTS, "$name.csv")

# Results of an option set, by problem.
function read_results(name)
    isfile(result_path(name)) || return Dict{String,Dict{String,String}}()
    return Dict(row["problem"] => row for row in read_csv(result_path(name)))
end

function write_results(name, results)
    mkpath(RESULTS)
    open(result_path(name), "w") do io
        println(io, join(COLUMNS, ','))
        for problem in PROBLEMS
            if haskey(results, problem["problem"])
                row = results[problem["problem"]]
                println(io, join((row[column] for column in COLUMNS), ','))
            end
        end
    end
    return
end

solved(row) = row["status"] == "OPTIMAL"
seconds(row) = parse(Float64, row["time"])
