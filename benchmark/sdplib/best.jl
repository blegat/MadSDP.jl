# Prints a markdown table of the fastest option set of each problem:
#
#     julia --project=benchmark/sdplib benchmark/sdplib/best.jl

using Printf

include("common.jl")

const NAMES = [
    first(splitext(file)) for file in readdir(RESULTS) if endswith(file, ".csv")
]
const ALL = Dict(name => read_results(name) for name in NAMES)

function cell(row, best)
    if isnothing(row)
        return ""
    elseif !solved(row)
        return lowercase(replace(row["status"], '_' => ' '))
    end
    text = "$(row["time"]) ($(row["iterations"]))"
    return row["time"] == best ? "**$text**" : text
end

function main()
    println(
        "| Problem | m | blocks | largest side | ",
        join(NAMES, " | "),
        " |",
    )
    println("| --- | ---: | ---: | ---: |", " ---: |"^length(NAMES))
    for problem in PROBLEMS
        p = problem["problem"]
        rows = [get(ALL[name], p, nothing) for name in NAMES]
        if all(isnothing, rows)
            continue
        end
        times = [row["time"] for row in rows if !isnothing(row) && solved(row)]
        best = isempty(times) ? "" : argmin(t -> parse(Float64, t), times)
        size = [problem[key] for key in ("m", "blocks", "largest_side")]
        cells = [cell(row, best) for row in rows]
        println("| ", join([p; size; cells], " | "), " |")
    end
    println()
    println("| Options | solved | fastest | mean slowdown |")
    println("| --- | ---: | ---: | ---: |")
    for name in NAMES
        ratios = Float64[]
        for p in keys(filter(kv -> solved(kv[2]), ALL[name]))
            best = minimum(
                seconds(ALL[other][p]) for other in NAMES if
                haskey(ALL[other], p) && solved(ALL[other][p])
            )
            push!(ratios, seconds(ALL[name][p]) / best)
        end
        @printf(
            "| %s | %d | %d | %.2f |\n",
            name,
            length(ratios),
            count(==(1), ratios),
            exp(sum(log, ratios) / length(ratios)),
        )
    end
    return
end

main()
