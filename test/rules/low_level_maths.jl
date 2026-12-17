@testset "low_level_maths" begin
    TestUtils.run_rule_test_cases(StableRNG, Val(:low_level_maths))
    @testset "NaN handling in rrules" begin
        test_cases = vcat(
            map([Float16, Float32, Float64]) do T
                cases = [
                    (log, T(0)),
                    (log, (T(0), T(0))),
                    (sqrt, T(0)),
                    (cbrt, T(0)),
                    (log10, T(0)),
                    (log2, T(0)),
                    (log1p, T(-1)),
                    (hypot, T(0)),
                    (hypot, (T(0), T(0))),
                    (hypot, (T(0), T(0), T(0))),
                ]
                return cases
            end...,
        )

        # Test cases for avoiding `NaN` poisoning. 
        #  See https://github.com/chalk-lab/Mooncake.jl/issues/807
        function low_level_maths_nantester(f, args)
            a = f(args...)
            b = args
            return sum(b)
        end

        for (f, args) in test_cases
            cache = prepare_gradient_cache(low_level_maths_nantester, f, args)
            _, grad = value_and_gradient!!(cache, low_level_maths_nantester, f, args)
            @test all(map(isone, grad[3:end]...))
        end
    end

    @testset "hypot singular-point consistency across arities" begin
        for T in (Float16, Float32, Float64)
            x = Mooncake.lift(zero(T), one(T))
            f = Mooncake.zero_lifted(Val(1), hypot)

            @test tangent(Mooncake.frule!!(f, x), 1) === zero(T)
            @test tangent(Mooncake.frule!!(f, x, x), 1) === zero(T)
            @test tangent(Mooncake.frule!!(f, x, x, x), 1) === zero(T)

            _, pb1 = Mooncake.rrule!!(zero_fcodual(hypot), zero_fcodual(zero(T)))
            _, dx1 = pb1(one(T))
            @test dx1 === zero(T)

            _, pb2 = Mooncake.rrule!!(
                zero_fcodual(hypot), zero_fcodual(zero(T)), zero_fcodual(zero(T))
            )
            _, dx2, dy2 = pb2(one(T))
            @test dx2 === zero(T)
            @test dy2 === zero(T)

            _, pb3 = Mooncake.rrule!!(
                zero_fcodual(hypot),
                zero_fcodual(zero(T)),
                zero_fcodual(zero(T)),
                zero_fcodual(zero(T)),
            )
            _, dx3, dy3, dz3 = pb3(one(T))
            @test dx3 === zero(T)
            @test dy3 === zero(T)
            @test dz3 === zero(T)
        end
    end

    @testset "NDual-backed non-smooth scalar rules" begin
        # Lane-1 tangent of `f` at primals `xs` along directions `dxs`.
        jvp(f, xs, dxs) = tangent(
            Mooncake.frule!!(
                Mooncake.zero_lifted(Val(1), f), map(Mooncake.lift, xs, dxs)...
            ),
            1,
        )
        for T in (Float16, Float32, Float64)
            o, z = one(T), zero(T)
            @test jvp(^, (z, o), (o, z)) === o
            @test jvp(^, (z, T(2)), (o, z)) === z
            @test isinf(jvp(^, (z, T(0.5)), (o, z)))

            @test isnan(jvp(mod, (T(4), T(2)), (o, z)))
            @test isnan(jvp(mod2pi, (T(2π),), (o,)))

            @test jvp(max, (o, o), (o, z)) === z
            @test jvp(min, (o, o), (o, z)) === o

            for (a, b, da, db) in ((2, 3, 1, 4), (3, 2, 4, 1), (NaN, 2, 5, 0))
                _, pb = Mooncake.rrule!!(
                    zero_fcodual(minmax), zero_fcodual(T(a)), zero_fcodual(T(b))
                )
                _, dx, dy = pb((one(T), T(4)))
                @test dx === T(da)
                @test dy === T(db)
            end

            @test jvp(Base.eps, (o,), (o,)) === z
            @test jvp(nextfloat, (o,), (o,)) === o
            @test jvp(prevfloat, (o,), (o,)) === o
        end
    end

    # These are all examples of signatures which we do _not_ want to make primitives,
    # because they are very shallow wrappers around lower-level primitives for which we
    # already have rules.
    world = Base.get_world_counter()
    @testset "$T, $C, $M" for T in [Float16, Float32, Float64],
        C in [DefaultCtx, MinimalCtx],
        M in [ForwardMode, ReverseMode]

        @test !is_primitive(C, M, Tuple{typeof(+),T}, world)
        @test !is_primitive(C, M, Tuple{typeof(-),T}, world)
        @test !is_primitive(C, M, Tuple{typeof(abs2),T}, world)
        @test !is_primitive(C, M, Tuple{typeof(inv),T}, world)
        @test !is_primitive(C, M, Tuple{typeof(abs),T}, world)

        @test !is_primitive(C, M, Tuple{typeof(+),T,T}, world)
        @test !is_primitive(C, M, Tuple{typeof(-),T,T}, world)
        @test !is_primitive(C, M, Tuple{typeof(*),T,T}, world)
        @test !is_primitive(C, M, Tuple{typeof(/),T,T}, world)
        @test !is_primitive(C, M, Tuple{typeof(\),T,T}, world)
    end

    @testset "near-boundary domain-restricted functions" begin
        test_rule(StableRNG(123), sqrt, 0.005; is_primitive=true, max_fd_step=1e-3)
    end
end
