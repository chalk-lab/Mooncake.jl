Mooncake.scalarrule_internal(f::Base.Fix1{typeof(*),Float64}, x::Float64) = f(x), (f.x,)

@testset "broadcast_and_mapreduce" begin
    TestUtils.run_rule_test_cases(StableRNG, Val(:broadcast_and_mapreduce))
end
