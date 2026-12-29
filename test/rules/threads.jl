function threaded_sin_sum(x::Vector{Float64})
    y = similar(x)
    Threads.@threads for i in eachindex(y, x)
        y[i] = sin(x[i])
    end
    return sum(y)
end

@testset "threads" begin
    x = randn(4)

    TestUtils.test_rule(
        StableRNG(123), threaded_sin_sum, x; is_primitive=false, mode=ForwardMode
    )
end

@testset "Forward lock and unlock" begin
    function locked_square(x)
        gate = ReentrantLock()
        lock(gate)
        try
            islocked(gate) || error("expected the lock to be held")
        finally
            unlock(gate)
        end
        islocked(gate) && error("expected the lock to be released")
        return x^2
    end

    cache = Mooncake.prepare_derivative_cache(locked_square, 3.0)
    @test Mooncake.value_and_derivative!!(
        cache, (locked_square, Mooncake.NoTangent()), (3.0, 1.0)
    ) == (9.0, 6.0)
end
