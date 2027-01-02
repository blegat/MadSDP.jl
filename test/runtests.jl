using Test

include("blocks.jl")
include("termination.jl")
include("identity_scale.jl")
include("starting_values.jl")
include("native_algorithms.jl")

@testset "DualCentering" begin
    include("dual_runtests.jl")
end

@testset "MOI_wrapper" begin
    include("MOI_wrapper.jl")
end

include("qr_schur.jl")

include("primal_model.jl")

include("bounded_constraints.jl")

include("nt_scaling.jl")

include("soc.jl")

include("root_kkt.jl")
