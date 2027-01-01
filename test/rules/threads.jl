function threaded_sin_sum(x::Vector{Float64})
    y = similar(x)
    Threads.@threads for i in eachindex(y, x)
        y[i] = sin(x[i])
    end
    return sum(y)
end

function locked_update!(x)
    gate = ReentrantLock()
    lock(gate)
    Base.assert_havelock(gate)
    x[1] = sin(x[1])
    unlock(gate)
    @assert !islocked(gate)
    return sum(x)
end

@testset "threads" begin
    x = randn(4)

    spin_locked(x) = @lock Threads.SpinLock() sum(sin, x)
    for f in (threaded_sin_sum, locked_update!, spin_locked)
        TestUtils.test_rule(StableRNG(123), f, x; is_primitive=false, mode=ForwardMode)
    end
    for (f, x, mode, msg) in (
        (lock, ReentrantLock(), ReverseMode, "does not support `lock`"),
        (unlock, ReentrantLock(), ReverseMode, "does not support `lock`"),
        (x -> fetch(Threads.@spawn sin(x)), 0.7, nothing, "creates a `Task`"),
    )
        TestUtils.test_rule_throws(StableRNG(123), f, x; mode, msg)
    end
end
