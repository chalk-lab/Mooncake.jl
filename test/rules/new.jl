@testset "new" begin
    TestUtils.run_rule_test_cases(StableRNG, Val(:new))
    include("tangent_world_age_regression.jl")
end

@testset "omitted bits fields have zero tangents" begin
    # A large field and a dynamic call keep the garbage visible on Julia 1.10 and 1.11.
    P = Base.RefValue{NTuple{33,Float64}}
    dx() = invokelatest(rrule!!, zero_fcodual(Mooncake._new_), zero_fcodual(P))[1].dx
    @test all(_ -> all(iszero, dx().fields.x.tangent), 1:100)
end
