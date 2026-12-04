module ThreadSafetyFixtures
using Mooncake

square(x) = x * x
cubic(x) = x * x * x
sine(x) = sin(x) + x * x
const dynamic_targets = Any[cubic]
dynamic_call(x) = dynamic_targets[1](x)

end

@test Threads.nthreads() > 1

@testset "concurrent ID creation" begin
    ids = fetch.([Threads.@spawn [Mooncake.ID() for _ in 1:1000] for _ in 1:16])
    @test length(unique(Iterators.flatten(ids))) == 16000
end

@testset "concurrent rule construction" begin
    functions = (
        ThreadSafetyFixtures.square, ThreadSafetyFixtures.cubic, ThreadSafetyFixtures.sine
    )
    slopes = (4.0, 12.0, cos(2.0) + 4.0)
    curvatures = (2.0, 12.0, 2.0 - sin(2.0))
    for _ in 1:3
        Mooncake.empty_mooncake_caches!()
        tasks = map(1:12) do index
            Threads.@spawn begin
                function_index = mod1(index, length(functions))
                f = functions[function_index]
                x = 2.0
                reverse_cache = Mooncake.prepare_gradient_cache(f, x)
                primal_value, gradient = Mooncake.value_and_gradient!!(reverse_cache, f, x)
                forward_cache = Mooncake.prepare_derivative_cache(f, x)
                forward_value, derivative = Mooncake.value_and_derivative!!(
                    forward_cache, (f, Mooncake.zero_tangent(f)), (x, 1.0)
                )
                hvp_cache = Mooncake.prepare_hvp_cache(f, x)
                hvp_value, hvp_gradient, hvp = Mooncake.value_and_hvp!!(
                    hvp_cache, f, 1.0, x
                )
                return primal_value ≈ f(x) &&
                       gradient[2] ≈ slopes[function_index] &&
                       forward_value ≈ f(x) &&
                       derivative ≈ slopes[function_index] &&
                       hvp_value ≈ f(x) &&
                       hvp_gradient ≈ slopes[function_index] &&
                       hvp ≈ curvatures[function_index]
            end
        end
        inspector = Threads.@spawn begin
            sig = Tuple{typeof(ThreadSafetyFixtures.square),Float64}
            Mooncake.empty_mooncake_caches!()
            Mooncake.dual_ir(sig)
            Mooncake.fwd_ir(sig)
            Mooncake.primal_ir(Mooncake.get_interpreter(Mooncake.ReverseMode), sig)
            Mooncake.SkillUtils.inspect_ir(ThreadSafetyFixtures.square, 2.0)
            return true
        end
        @test all(fetch, tasks)
        @test fetch(inspector)
    end
end

@testset "cold dynamic rule pools" begin
    for debug_mode in (false, true), target in (ThreadSafetyFixtures.cubic, sin)
        reverse_rule = Mooncake.DynamicDerivedRule(debug_mode, Base.get_world_counter())
        forward_rule = Mooncake.DynamicFRule(debug_mode, Base.get_world_counter())
        count = Threads.nthreads()
        arrived = Channel{Nothing}(count)
        start = Channel{Nothing}(count)
        forward_done = Channel{Nothing}(count)
        finish = Channel{Nothing}(count)
        tasks = map(1:count) do index
            Threads.@spawn begin
                put!(arrived, nothing)
                take!(start)
                x = Float64(index)
                result, pullback = reverse_rule(
                    Mooncake.zero_fcodual(target), Mooncake.zero_fcodual(x)
                )
                forward = forward_rule(Mooncake.zero_dual(target), Mooncake.Dual(x, 1.0))
                put!(forward_done, nothing)
                take!(finish)
                expected = target === sin ? cos(x) : 3x^2
                Mooncake.primal(result) ≈ target(x) &&
                    pullback(1.0)[2] ≈ expected &&
                    Mooncake.tangent(forward) ≈ expected
            end
        end
        foreach(_ -> take!(arrived), 1:count)
        foreach(_ -> put!(start, nothing), 1:count)
        @test timedwait(() -> Base.n_avail(forward_done) == count, 60.0) == :ok
        foreach(_ -> put!(finish, nothing), 1:count)
        @test all(fetch, tasks)
    end
end

@testset "warm dynamic rule reuse" begin
    reverse_rule = Mooncake.DynamicDerivedRule(false, Base.get_world_counter())
    forward_rule = Mooncake.DynamicFRule(false, Base.get_world_counter())
    reverse_args = (
        Mooncake.zero_fcodual(ThreadSafetyFixtures.cubic), Mooncake.zero_fcodual(2.0)
    )
    forward_args = (Mooncake.zero_dual(ThreadSafetyFixtures.cubic), Mooncake.Dual(2.0, 1.0))
    _, pullback = reverse_rule(reverse_args...)
    pullback(1.0)
    forward_rule(forward_args...)
    reverse_pool = only(values(reverse_rule.cache))
    forward_pool = only(values(forward_rule.cache))
    reverse_instance = only(reverse_pool.available)
    forward_instance =
        isempty(forward_pool.available) ? nothing : only(forward_pool.available)
    task = nothing
    lock(Mooncake.MOONCAKE_INFERENCE_LOCK)
    try
        task = Threads.@spawn begin
            _, pb = reverse_rule(reverse_args...)
            pb(1.0)
            forward_rule(forward_args...)
        end
        @test timedwait(() -> istaskdone(task), 10.0) == :ok
    finally
        unlock(Mooncake.MOONCAKE_INFERENCE_LOCK)
    end
    fetch(task)
    @test only(reverse_pool.available) === reverse_instance
    if forward_instance !== nothing
        @test only(forward_pool.available) === forward_instance
    end
    warm_allocations = @allocated begin
        _, pb = reverse_rule(reverse_args...)
        pb(1.0)
        forward_rule(forward_args...)
    end
    @info "Warm dynamic reverse and forward call allocations" bytes=warm_allocations
end

@testset "dynamic HVP" begin
    f = ThreadSafetyFixtures.dynamic_call
    cache = Mooncake.prepare_hvp_cache(f, 2.0)
    primal, gradient, hvp = Mooncake.value_and_hvp!!(cache, f, 1.0, 2.0)
    @test primal ≈ 8.0
    @test gradient ≈ 12.0
    @test hvp ≈ 12.0
end

@testset "concurrent dynamic reverse rules" begin
    dynamic_rule = Mooncake.DynamicDerivedRule(false, Base.get_world_counter())
    _, first_pullback = dynamic_rule(
        Mooncake.zero_fcodual(ThreadSafetyFixtures.cubic), Mooncake.zero_fcodual(2.0)
    )
    _, second_pullback = dynamic_rule(
        Mooncake.zero_fcodual(ThreadSafetyFixtures.cubic), Mooncake.zero_fcodual(3.0)
    )
    @test first_pullback(1.0)[2] ≈ 12.0
    @test_throws ErrorException first_pullback(1.0)
    @test second_pullback(1.0)[2] ≈ 27.0
    _, sin_pullback = dynamic_rule(Mooncake.zero_fcodual(sin), Mooncake.zero_fcodual(2.0))
    @test sin_pullback(1.0)[2] ≈ cos(2.0)
    tasks = map(1:16) do index
        Threads.@spawn begin
            x = Float64(index)
            result, pullback = dynamic_rule(
                Mooncake.zero_fcodual(ThreadSafetyFixtures.cubic),
                Mooncake.zero_fcodual(x),
            )
            return Mooncake.primal(result) ≈ x^3 && pullback(1.0)[2] ≈ 3x^2
        end
    end
    @test all(fetch, tasks)
end
