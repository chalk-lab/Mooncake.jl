@testset "tasks" begin
    @testset "Task tangent functionality" begin
        p = Task(() -> nothing)
        T = Mooncake.TaskTangent
        TestUtils.test_tangent(sr(123456), p, T; interface_only=false, perf=false)
        @test Mooncake.tangent_dim(p) == 0
        TestUtils.test_lifted(sr(123456), p)
    end
    TestUtils.run_rule_test_cases(StableRNG, Val(:tasks))
end
