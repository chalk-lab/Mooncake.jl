using Mooncake: generate_data_test_cases

function generate_mem()
    return rrule!!(zero_fcodual(Memory{Float64}), zero_fcodual(undef), zero_fcodual(10))
end

@testset "memory" begin
    # A pullback increments existing fdata, so a zero cotangent must leave it unchanged.
    vectors = [[1.0, 2.0], [[1.0], [2.0]], [(1.0, [2.0])]]
    copy_cases = [
        [(copy, x) for x in vectors]...,
        [(x -> copyto!(similar(x), x), x) for x in vectors]...,
        (copy, Dict(1 => 2.0)),
        (VERSION >= v"1.11-" ? [(copy, fill!(Memory{Float64}(undef, 2), 1.0))] : [])...,
    ]
    @testset "copy keeps existing fdata: $copier $(typeof(x))" for (copier, x) in copy_cases
        f = x -> (copier(x); 0.0)
        dx = Mooncake.fdata(Mooncake.randn_tangent(Xoshiro(1), x))
        before = deepcopy(dx)
        rule = Mooncake.build_rrule(f, x)
        _, pullback = rule(Mooncake.zero_fcodual(f), Mooncake.CoDual(x, dx))
        pullback(0.0)
        @test dx == before
    end
    @testset "$(typeof(p))" for p in generate_data_test_cases(StableRNG, Val(:memory))
        TestUtils.test_data(sr(123), p)
    end
    TestUtils.run_rule_test_cases(StableRNG, Val(:memory))

    # Check that the rule for `Memory{P}` only produces two allocations.
    generate_mem()
    @test TestUtils.count_allocs(generate_mem) <= 2

    # Check that zero_tangent and randn_tangent yield consistent results.
    @testset "$f" for f in [zero_tangent, Base.Fix1(randn_tangent, Xoshiro(123))]
        arr = randn(2)
        p = [arr, arr.ref.mem]
        @test pointer(p[1].ref.mem) === pointer(p[2])
        t = f(p)
        @test pointer(t[1].ref.mem) === pointer(t[2])
    end
end
