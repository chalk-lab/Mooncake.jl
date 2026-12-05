using Profile

module ThreadSafetyFixtures
using Mooncake

square(x) = x * x
cubic(x) = x * x * x
sine(x) = sin(x) + x * x
const dynamic_targets = Any[cubic]
dynamic_call(x) = dynamic_targets[1](x)
const nondifferentiable_targets = Any[length]
dynamic_length(x) = x[1]^nondifferentiable_targets[1](x)
@noinline nested_cubic(x) = dynamic_call(x)
type_argument(::Type, x) = x * x
function mutate_cube!(x)
    x[1] = x[1]^3
    return nothing
end
const mutating_targets = Any[mutate_cube!]
function dynamic_mutation(x)
    y = [x]
    mutating_targets[1](y)
    return y[1]
end

# Cold rule builds serialize on the inference lock; with coverage on, one build can take minutes.
const COLD_WAIT_SECONDS = 600.0

function take_with_timeout(channel::Channel)
    timedwait(() -> isready(channel), COLD_WAIT_SECONDS; pollint=0.01) == :ok ||
        error("Timed out waiting on channel")
    return take!(channel)
end

end

function await_tasks(predicate, tasks; timeout=ThreadSafetyFixtures.COLD_WAIT_SECONDS)
    if timedwait(() -> predicate() || any(istaskfailed, tasks), timeout; pollint=0.01) !=
       :ok || !predicate()
        for task in tasks
            println(stderr, "Task: ", task, " exceptions and backtraces:")
            if istaskfailed(task)
                Base.show_exception_stack(stderr, Base.current_exceptions(task))
                println(stderr)
            end
        end
        @static if isdefined(Profile, Symbol("@profile_walltime"))
            Profile.clear()
            Profile.start_timer(true)
            try
                sleep(0.5)
            finally
                Profile.stop_timer()
            end
            try
                Profile.print(stderr; groupby=:task, format=:flat)
            catch exception
                println(stderr, "Profile output failed: ", exception)
            end
        end
        error("Timed out or task failed while waiting for concurrent work")
    end
end

function fetch_tasks(tasks)
    await_tasks(() -> all(istaskdone, tasks), tasks)
    return fetch.(tasks)
end

@test Threads.nthreads() > 1

@testset "concurrent ID creation" begin
    ids = fetch_tasks([Threads.@spawn [Mooncake.ID() for _ in 1:1000] for _ in 1:16])
    @test length(unique(Iterators.flatten(ids))) == 16000
end

@testset "build ID scope" begin
    Mooncake.seed_id!()
    @test Mooncake.ID().id == 0
    @test Mooncake.ID().id == 1
    Mooncake.with_build_ids() do
        @test Mooncake.ID().id == -1
        @test_throws ErrorException Mooncake.with_build_ids() do
            @test Mooncake.ID().id == -1
            error("scope failure")
        end
        @test Mooncake.ID().id == -2
    end
    @test Mooncake.ID().id == 2
    inspect() = Mooncake.SkillUtils.inspect_ir(
        ThreadSafetyFixtures.square, 2.0; optimize=false
    )
    first_id(inspection) = first(inspection.stages[:cfg_blocks].ir).id
    @test first_id(inspect()) == first_id(inspect())

    Mooncake.with_build_ids() do
        before = Mooncake.ID()
        inspection = inspect()
        after = Mooncake.ID()
        @test first_id(inspection) == first_id(inspect())
        @test after.id == before.id - 1
    end

    outside = Mooncake.ID()
    concurrent = fetch_tasks([Threads.@spawn inspect() for _ in 1:4])
    @test all(inspection -> first_id(inspection) == first_id(first(concurrent)), concurrent)
    @test all(inspection -> first_id(inspection) != outside, concurrent)
    @test Mooncake.ID() != outside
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
        results = fetch_tasks([tasks; inspector])
        @test all(results)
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
                ThreadSafetyFixtures.take_with_timeout(start)
                x = Float64(index)
                result, pullback = reverse_rule(
                    Mooncake.zero_fcodual(target), Mooncake.zero_fcodual(x)
                )
                forward = forward_rule(Mooncake.zero_dual(target), Mooncake.Dual(x, 1.0))
                put!(forward_done, nothing)
                ThreadSafetyFixtures.take_with_timeout(finish)
                expected = target === sin ? cos(x) : 3x^2
                Mooncake.primal(result) ≈ target(x) &&
                    pullback(1.0)[2] ≈ expected &&
                    Mooncake.tangent(forward) ≈ expected
            end
        end
        await_tasks(() -> Base.n_avail(arrived) == count, tasks)
        foreach(_ -> put!(start, nothing), 1:count)
        await_tasks(() -> Base.n_avail(forward_done) == count, tasks)
        foreach(_ -> put!(finish, nothing), 1:count)
        results = fetch_tasks(tasks)
        @test all(results)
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
        await_tasks(() -> istaskdone(task), [task]; timeout=10.0)
    finally
        unlock(Mooncake.MOONCAKE_INFERENCE_LOCK)
    end
    only(fetch_tasks([task]))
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
    for f in (ThreadSafetyFixtures.dynamic_call, ThreadSafetyFixtures.nested_cubic)
        cache = Mooncake.prepare_hvp_cache(f, 2.0)
        for _ in 1:2
            primal, gradient, hvp = Mooncake.value_and_hvp!!(cache, f, 1.0, 2.0)
            @test primal ≈ 8.0
            @test gradient ≈ 12.0
            @test hvp ≈ 12.0
        end
    end
    f = ThreadSafetyFixtures.dynamic_length
    x = [2.0, 3.0]
    cache = Mooncake.prepare_hvp_cache(f, x)
    for _ in 1:2
        primal, gradient, hvp = Mooncake.value_and_hvp!!(cache, f, [1.0, 0.0], x)
        @test primal ≈ 4.0
        @test gradient ≈ [4.0, 0.0]
        @test hvp ≈ [2.0, 0.0]
    end
end

@testset "mutating dynamic HVP" begin
    f = ThreadSafetyFixtures.dynamic_mutation
    for debug_mode in (false, true)
        dynamic_rule = Mooncake.DynamicDerivedRule(debug_mode, Base.get_world_counter())
        x = [2.0]
        output = Mooncake.frule!!(
            Mooncake.zero_dual(dynamic_rule),
            Mooncake.zero_dual(Mooncake.zero_fcodual(ThreadSafetyFixtures.mutate_cube!)),
            Mooncake.zero_dual(Mooncake.zero_fcodual(x)),
        )
        result, pullback = Mooncake.primal(output)
        @test Mooncake.primal(result) === nothing
        @test Mooncake.tangent(output) isa Mooncake.NoTangent
        Mooncake.frule!!(
            Mooncake.zero_dual(pullback), Mooncake.zero_dual(Mooncake.NoRData())
        )
        config = Mooncake.Config(; debug_mode, silence_debug_messages=true)
        cache = Mooncake.prepare_hvp_cache(f, 2.0; config)
        for _ in 1:2
            primal, gradient, hvp = Mooncake.value_and_hvp!!(cache, f, 1.0, 2.0)
            @test primal ≈ 8.0
            @test gradient ≈ 12.0
            @test hvp ≈ 12.0
        end
    end
end

@testset "primal HVP pullback discards rule" begin
    rule = Mooncake.DynamicDerivedRule(false, Base.get_world_counter())
    args = (
        Mooncake.zero_dual(Mooncake.zero_fcodual(ThreadSafetyFixtures.cubic)),
        Mooncake.zero_dual(Mooncake.zero_fcodual(2.0)),
    )
    output = Mooncake.frule!!(Mooncake.zero_dual(rule), args...)
    _, pullback = Mooncake.primal(output)
    @test pullback(1.0)[2] ≈ 12.0
    pool = only(values(rule.cache))
    @test isempty(pool.available)
    output = Mooncake.frule!!(Mooncake.zero_dual(rule), args...)
    _, pullback = Mooncake.primal(output)
    derivative = Mooncake.frule!!(Mooncake.zero_dual(pullback), Mooncake.Dual(1.0, 0.0))
    @test Mooncake.primal(derivative)[2] ≈ 12.0
    @test length(pool.available) == 1
end

@testset "concurrent dynamic HVP" begin
    count = min(Threads.nthreads(), 4)
    f = ThreadSafetyFixtures.dynamic_call
    caches = [Mooncake.prepare_hvp_cache(f, Float64(index)) for index in 1:count]
    arrived = Channel{Nothing}(count)
    start = Channel{Nothing}(count)
    tasks = map(1:count) do index
        Threads.@spawn begin
            put!(arrived, nothing)
            ThreadSafetyFixtures.take_with_timeout(start)
            x = Float64(index)
            primal, gradient, hvp = Mooncake.value_and_hvp!!(caches[index], f, 1.0, x)
            primal ≈ x^3 && gradient ≈ 3x^2 && hvp ≈ 6x
        end
    end
    await_tasks(() -> Base.n_avail(arrived) == count, tasks)
    foreach(_ -> put!(start, nothing), 1:count)
    results = fetch_tasks(tasks)
    @test all(results)

    for debug_mode in (false, true), target in (ThreadSafetyFixtures.cubic, sin)
        dynamic_rule = Mooncake.DynamicDerivedRule(debug_mode, Base.get_world_counter())
        for _ in 1:2
            ready = Channel{Nothing}(count)
            finish = Channel{Nothing}(count)
            tasks = map(1:count) do index
                Threads.@spawn begin
                    x = Float64(index)
                    output = Mooncake.frule!!(
                        Mooncake.zero_dual(dynamic_rule),
                        Mooncake.zero_dual(Mooncake.zero_fcodual(target)),
                        Mooncake.Dual(
                            Mooncake.zero_fcodual(x),
                            Mooncake.Tangent((x=1.0, dx=Mooncake.NoTangent())),
                        ),
                    )
                    result, pullback = Mooncake.primal(output)
                    put!(ready, nothing)
                    ThreadSafetyFixtures.take_with_timeout(finish)
                    derivative = Mooncake.frule!!(
                        Mooncake.zero_dual(pullback), Mooncake.Dual(1.0, 0.0)
                    )
                    expected = target === sin ? cos(x) : 3x^2
                    Mooncake.primal(result) ≈ target(x) &&
                        Mooncake.primal(derivative)[2] ≈ expected &&
                        Mooncake.tangent(derivative)[2] ≈ (target === sin ? -sin(x) : 6x)
                end
            end
            await_tasks(() -> Base.n_avail(ready) == count, tasks)
            foreach(_ -> put!(finish, nothing), 1:count)
            results = fetch_tasks(tasks)
            @test all(results)
            pool = only(values(dynamic_rule.cache))
            @test length(pool.available) == count
        end
    end
end

@testset "warm dynamic HVP pullback" begin
    dynamic_rule = Mooncake.DynamicDerivedRule(false, Base.get_world_counter())
    function run_pullback()
        output = Mooncake.frule!!(
            Mooncake.zero_dual(dynamic_rule),
            Mooncake.zero_dual(Mooncake.zero_fcodual(ThreadSafetyFixtures.cubic)),
            Mooncake.Dual(
                Mooncake.zero_fcodual(2.0),
                Mooncake.Tangent((x=1.0, dx=Mooncake.NoTangent())),
            ),
        )
        _, pullback = Mooncake.primal(output)
        derivative = Mooncake.frule!!(Mooncake.zero_dual(pullback), Mooncake.Dual(1.0, 0.0))
        @test_throws ErrorException Mooncake.frule!!(
            Mooncake.zero_dual(pullback), Mooncake.Dual(1.0, 0.0)
        )
        return (Mooncake.primal(derivative)[2], Mooncake.tangent(derivative)[2])
    end
    @test all(isapprox.(run_pullback(), (12.0, 12.0)))
    task = nothing
    lock(Mooncake.MOONCAKE_INFERENCE_LOCK)
    try
        task = Threads.@spawn run_pullback()
        await_tasks(() -> istaskdone(task), [task]; timeout=10.0)
    finally
        unlock(Mooncake.MOONCAKE_INFERENCE_LOCK)
    end
    @test all(isapprox.(only(fetch_tasks([task])), (12.0, 12.0)))
end

@testset "dynamic HVP wrapper types" begin
    dynamic_rule = Mooncake.DynamicDerivedRule(false, Base.get_world_counter())
    type_arguments = (
        Mooncake.CoDual{DataType,Mooncake.NoFData}(Float64, Mooncake.NoFData()),
        Mooncake.CoDual(Float64, Mooncake.NoFData()),
    )
    for type_argument in (type_arguments..., type_arguments...)
        output = Mooncake.frule!!(
            Mooncake.zero_dual(dynamic_rule),
            Mooncake.zero_dual(Mooncake.zero_fcodual(ThreadSafetyFixtures.type_argument)),
            Mooncake.zero_dual(type_argument),
            Mooncake.zero_dual(Mooncake.zero_fcodual(2.0)),
        )
        result, pullback = Mooncake.primal(output)
        @test Mooncake.primal(result) ≈ 4.0
        derivative = Mooncake.frule!!(Mooncake.zero_dual(pullback), Mooncake.Dual(1.0, 0.0))
        @test Mooncake.primal(derivative)[3] ≈ 4.0
    end
    @test length(dynamic_rule.cache) == 2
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
    results = fetch_tasks(tasks)
    @test all(results)
end
