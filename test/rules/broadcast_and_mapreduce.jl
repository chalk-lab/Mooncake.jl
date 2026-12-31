using ChainRulesCore: @not_implemented, @scalar_rule
using Mooncake: @from_scalarrule, DefaultCtx, Mode, NDual
using Base: broadcasted, materialize, materialize!
using Statistics: mean

# Its partials are of another precision, a `Bool` and an `AbstractZero`.
imported(x, y, n) = n * log(x) + y
const world_before_scalarrule = Base.get_world_counter()
@from_scalarrule DefaultCtx Tuple{typeof(imported),IEEEFloat,IEEEFloat,Integer}
@scalar_rule(imported(x, y, n), (Float64(n / x), true, ChainRulesCore.NoTangent()))

imported_partly(x, y) = x * y
@from_scalarrule DefaultCtx Tuple{typeof(imported_partly),IEEEFloat,Real}
@scalar_rule(imported_partly(x, y::IEEEFloat), (y, @not_implemented("for the test")))

Mooncake.scalarrule_internal(f::Base.Fix1{typeof(*),Float64}, x::Float64) = f(x), (f.x,)

@testset "broadcast_and_mapreduce" begin
    TestUtils.run_rule_test_cases(StableRNG, Val(:broadcast_and_mapreduce))

    @testset "ordinary path for $(typeof(bc))" for bc in [
        broadcasted(x -> 2x, [1.0]),
        broadcasted(cbrt, [1.0]),
        broadcasted(>, [1.0], 0.0),
        broadcasted(!, [1.0]),
        broadcasted(ifelse, true, [1.0], 0),
        broadcasted(+, view([1.0], Base.IdentityUnitRange(1:1)), 1.0),
        broadcasted(+, [1.0], Base.IdentityUnitRange(1:1)),
        broadcasted(*, [1.0im]', 2.0),
        broadcasted(+, [1], 2),
        broadcasted(exp, Float16[1]),
        broadcasted(*, [1.0], big(2)),
        broadcasted(tanh, [1.0im]),
        broadcasted(+, fill(1.0), 2.0),
        broadcasted(exp, [NDual{Float64,1}(1.0)]),
        broadcasted(Base.literal_pow, Ref(^), [1.0], Ref{Val}(Val(2))),
        foldl((bc, _) -> broadcasted(+, bc, 1.0), 1:17; init=[1.0]),
    ]
        sig = Tuple{typeof(materialize),typeof(bc)}
        @test !Mooncake._is_primitive(DefaultCtx, Mode, sig)
    end

    @testset "`@from_scalarrule`" begin
        for bc in (
            broadcasted(imported, [3.0, 4.0], [1.0f0, 2.0f0], 2),
            broadcasted(imported, Float32[3, 4], 1.0f0, broadcasted(*, [1, 2], 2)),
        )
            TestUtils.test_rule(StableRNG(1), materialize, bc; unsafe_perturb=true)
            sig = Tuple{typeof(materialize),typeof(bc)}
            @test !Mooncake.is_primitive(DefaultCtx, Mode, sig, world_before_scalarrule)
        end
        # A partial that is not implemented, and no `@scalar_rule` for the types.
        f(x, y) = sum(imported_partly.(x, y))
        cache = Mooncake.prepare_gradient_cache(f, [1.0], 2.0)
        grads = Mooncake.value_and_gradient!!(cache, f, [1.0], 2.0)[2]
        @test isequal(grads[2:3], ([2.0], NaN))
        @test_throws "no `@scalar_rule`" Mooncake.prepare_gradient_cache(f, [1.0], 2)
    end

    TestUtils.test_rule(
        StableRNG(1),
        materialize,
        broadcasted(Base.Fix1(*, 2.0), [1.0]);
        is_primitive=false,
        unsafe_perturb=true,
    )

    @testset "ordinary path into $(typeof(dest))" for (dest, x) in [
        (view([1.0], [1, 1]), 1.0),
        (fill(1.0), 1.0),
        ([1], 1.0),
        ([1.0], 1.0im),
        (Union{Float32,Float64}[1.0], 1.0),
    ]
        sig = Tuple{typeof(materialize!),typeof(dest),typeof(broadcasted(identity, x))}
        @test !Mooncake._is_primitive(DefaultCtx, Mode, sig)
    end

    # Finite differences cannot reach these points.
    @testset "singular derivatives: $f" for (f, (x, n...), dx) in [
        (sqrt, (0.0,), Inf),
        (exp, (1000.0,), Inf),
        (tanh, (20.0,), 4exp(-40.0)),
        (abs2, (0.0,), 0.0),
        (abs, (0.0,), 0.0),
        (inv, (0.0,), -Inf),
        (/, (1.0, 3.0f0), 1 / 3),
        (log, (0.0,), Inf),
        (max, (0.0, 0.0), 0.0),
        (max, (1.0, NaN), 0.0),
        (min, (0.0, 0.0), 1.0),
        (clamp, (0.0, 0.0, 1.0), 0.0),
        (clamp, (0.0, 0, 1), 1.0),
        (min, (1e300, typemax(Int)), 0.0),
        (^, (1e200, 2), 2e200),
        (^, (2.0, typemin(Int)), typemin(Int) * (2.0^typemin(Int) / 2)),
        (^, (2.0, typemin(Int) + 1), 0.0),
    ]
        bc = broadcasted(+, broadcasted(f, [x, x], n...), [1.0, 1.0])
        cbc = zero_fcodual(bc)
        y, pb!! = rrule!!(zero_fcodual(materialize), cbc)
        @test isequal(primal(y), materialize(bc))
        tangent(y) .= [0.0, 1.0]
        pb!!(NoRData())
        dx_rev, d1 = tangent(cbc).data.args[1].data.args[1], tangent(cbc).data.args[2]
        @test dx_rev ≈ [0.0, dx]
        @test d1 == [0.0, 1.0]
        # One active lane beside a zero one.
        g = v -> f.(v, n...)
        rule = Mooncake.build_frule(g, [x]; chunk_size=2)
        slot = Mooncake.zero_lifted(Val(2), [x])
        getfield(tangent(slot), :partials_block)[1, 1] = 1.0
        out = rule(Mooncake.zero_lifted(Val(2), g), slot)
        @test isequal(primal(out), f.([x], n...))
        @test vec(getfield(tangent(out), :partials_block)) ≈ [dx, 0.0]
    end

    @testset "ties and `NaN`s in $x" for (x, lo, hi) in [
        ([2.0, 2.0, 1.0, 1.0], 3, 2),
        ([-0.0, 0.0, -0.0, 0.0], 1, 4),
        ([1.0, NaN, NaN, 2.0], 2, 3),
    ]
        for f in (x -> maximum(x) - minimum(x), x -> -(reverse(extrema(x))...)),
            prepare in (Mooncake.prepare_gradient_cache, Mooncake.prepare_derivative_cache)

            g = Mooncake.value_and_gradient!!(prepare(f, x), f, x)[2][2]
            @test g == (1:4 .== hi) - (1:4 .== lo)
        end
    end

    @testset "`mean` of $f over $dims" for (f, dims) in ((abs2, :), (sin, 1), (signbit, 2))
        g = x -> mean(f, x; dims)
        TestUtils.test_rule(StableRNG(1), g, [0.4 0.7; -1.2 2.0]; is_primitive=false)
    end

    @testset "`f` rounds differently in Base's loop" begin
        x, y = [4.0, 3.0], prevfloat(16.0)
        @test Mooncake._extremum_index(max, abs2, x, y) == CartesianIndex(1)
    end

    @testset "values are Base's: $f, $T" for f in (cos, exp, sin, tanh),
        T in (Float32, Float64)

        x = randn(StableRNG(1), T, 10^4) .* 10
        y, _ = rrule!!(zero_fcodual(materialize), zero_fcodual(broadcasted(f, x)))
        @test primal(y) == map(f, x)
    end

    @testset "an inactive branch with an infinite derivative" begin
        f = x -> sum(ifelse.(x .> 0, log.(x), x) .+ sqrt.(x .* 1 .* (x .> 0)))
        x = [0.0, 2.0]
        for prepare in (Mooncake.prepare_gradient_cache, Mooncake.prepare_derivative_cache)
            @test Mooncake.value_and_gradient!!(prepare(f, x), f, x)[2][2] ≈
                [1.0, 0.5 + 0.5 / sqrt(2)]
        end
    end

    @testset "infinite derivative of a constant real part" begin
        g = x -> sum(real.(sqrt.(x) .* 1.0im))
        cache = Mooncake.prepare_gradient_cache(g, [0.0])
        @test Mooncake.value_and_gradient!!(cache, g, [0.0])[2][2] == [0.0]
    end

    @testset "Hessian at a zero" begin
        f = x -> sum(x .* x .* exp.(x) .+ tanh.(x))
        x = [0.0, 0.5]
        cache = Mooncake.prepare_hessian_cache(f, x)
        d2(x) = (2 + 4x + x^2) * exp(x) - 2tanh(x) * (1 - tanh(x)^2)
        @test Mooncake.value_gradient_and_hessian!!(cache, f, x)[3] ≈ [d2(0.0) 0; 0 d2(0.5)]
    end

    @testset "Hessian where `exp` overflows" begin
        f = x -> sum(tanh.(x))
        cache = Mooncake.prepare_hessian_cache(f, [400.0])
        @test Mooncake.value_gradient_and_hessian!!(cache, f, [400.0])[3] == [0.0;;]
    end
end
