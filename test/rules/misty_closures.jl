mc_foo(x) = 2x

run_misty_closure(mc::Mooncake.MistyClosure, x::Float64) = mc(x)

struct Foo
    y::Float64
end

(f::Foo)(x) = getfield(f, 1) + x

# Test cases for second derivative computation.
quadratic(x) = x^3
function low_level_gradient(rrule, f, x::Float64)
    _, pb!! = rrule(zero_fcodual(f), zero_fcodual(x))
    return pb!!(1.0)[2]
end

@testset "misty_closures" begin

    # Construct a sample MistyClosure.
    ir = Base.code_ircode_by_type(Tuple{typeof(mc_foo),Float64})[1][1]
    ir.argtypes[1] = Any
    mc = Mooncake.MistyClosure(ir)

    @testset "tangent interface etc" begin
        rng = StableRNG(123456)
        TestUtils.test_tangent_interface(rng, mc)
        # Do not run the `test_rule_and_type_interactions` test suite for
        # `MistyClosure`s as we do not implement rules for `getfield` / `_new_`.
    end

    TestUtils.test_rule(
        StableRNG(123),
        mc,
        5.0;
        interface_only=false,
        is_primitive=true,
        perf_flag=:none,
        unsafe_perturb=true,
        mode=ForwardMode,
    )
    TestUtils.test_rule(
        StableRNG(123),
        run_misty_closure,
        mc,
        5.0;
        interface_only=false,
        is_primitive=false,
        perf_flag=:none,
        unsafe_perturb=true,
        mode=ForwardMode,
    )

    # Construct a MistyClosure which accesses its captures. We achieve this by collecting
    # the IR associated to a callable type, and manipulating the types of various fields to
    # ensure that the MistyClosure produced using its `IRCode` is valid.
    ir = Base.code_ircode_by_type(Tuple{Foo,Float64})[1][1]
    ir.argtypes[1] = Tuple{Float64}
    mc2 = Mooncake.MistyClosure(ir, 5.0)
    @test mc2(4.0) == 9.0
    TestUtils.test_lifted(StableRNG(123), mc2)
    # Equal isbits captures are separate values, so each closure keeps its own seed.
    mc3 = Mooncake.replace_captures(mc2, (5.0,))
    seeds = map(t -> Mooncake.MistyClosureTangent((t,), nothing), (1.0, 2.0))
    vs = tangent(Mooncake.lift((mc2, mc3), seeds))
    @test map(v -> tangent(v.captures_tangent)[1].partials, vs) == ((1.0,), (2.0,))
    @testset "prepared lane reuse" begin
        cache = Mooncake.prepare_derivative_cache(run_misty_closure, mc2, 4.0)
        ordinary = (mc2, zero_tangent(mc2))
        seed = Mooncake.zero_lifted(Val(8), mc2)
        materialised = (mc2, tangent(seed, 1))
        args = ((run_misty_closure, NoTangent()), (4.0, 1.0))
        for input in (ordinary, materialised)
            @test Mooncake.value_and_derivative!!(cache, args[1], input, args[2]) ==
                (9.0, 1.0)
        end
        ordinary_bytes = @allocated Mooncake.value_and_derivative!!(
            cache, args[1], ordinary, args[2]
        )
        @test (@allocated Mooncake.value_and_derivative!!(
            cache, args[1], materialised, args[2]
        )) <= ordinary_bytes
        @test tangent(seed, 1).dual_callable === materialised[2].dual_callable
    end
    TestUtils.test_rule(
        StableRNG(123),
        mc2,
        4.0;
        interface_only=false,
        is_primitive=true,
        perf_flag=:none,
        unsafe_perturb=true,
        mode=ForwardMode,
    )

    # Construct a callable which performs reverse-mode.
    rule = Mooncake.build_rrule(Tuple{typeof(quadratic),Float64})

    # Check that the rrule for evaluating `MistyClosure`s errors appropriately.
    args = (low_level_gradient, rule, quadratic, 5.0)
    higher_rule = Mooncake.build_rrule(args...)
    @test_throws(ArgumentError, higher_rule(map(zero_fcodual, args)...))

    # Test for world-age mismatch fix in _dual_mc (Julia 1.12+ only).
    # See: https://github.com/chalk-lab/Mooncake.jl/issues/916
    # When methods are defined between IR creation and MistyClosure creation,
    # oc.world exceeds ir.valid_worlds.max_world. The fix uses max_world.
    # See also: test/ext/differentiation_interface for an integration test.
    @static if VERSION > v"1.12-"
        @testset "world age mismatch fix (#916)" begin
            ir_test = Base.code_ircode_by_type(Tuple{typeof(mc_foo),Float64})[1][1]
            ir_test.argtypes[1] = Any

            # Advance world age by defining dummy methods
            for i in 1:100
                @eval $(Symbol("_mooncake_test_dummy_", i))() = $i
            end

            mc_test = Mooncake.MistyClosure(ir_test)
            @test mc_test.oc.world > mc_test.ir[].valid_worlds.max_world

            t = zero_tangent(mc_test)
            @test t isa Mooncake.MistyClosureTangent
        end
    end
end
