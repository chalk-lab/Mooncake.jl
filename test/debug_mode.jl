@testset "debug_mode" begin
    @testset "reverse debug mode" begin
        # Unless we explicitly check that the arguments are of the type as expected by the rule,
        # this will segfault.
        @testset "argument checking" begin
            f = x -> 5x
            rule = build_rrule(f, 5.0; debug_mode=true)
            @test_throws ErrorException rule(zero_fcodual(f), CoDual(0.0f0, 1.0f0))
            @test_throws ErrorException rule(zero_fcodual(f), CoDual(5.0, 1.0))
        end

        # Forwards-pass tests.
        x = (CoDual(sin, NoTangent()), CoDual(5.0, NoFData()))
        @test_throws(ErrorException, Mooncake.DebugRRule(rrule!!)(x...))
        x = (CoDual(sin, NoFData()), CoDual(5.0, NoFData()))
        @test_throws(
            ErrorException,
            Mooncake.DebugRRule((x...,) -> (CoDual(1.0, 0.0), nothing))(x...)
        )

        # Basic type checking.
        x = (CoDual(size, NoFData()), CoDual(randn(10), randn(Float16, 11)))
        @test_throws ErrorException Mooncake.DebugRRule(rrule!!)(x...)

        # Element type checking. Abstractly typed-elements prevent determining incorrectness
        # just by looking at the array.
        x = (
            CoDual(size, NoFData()),
            CoDual(Any[rand() for _ in 1:10], Any[rand(Float16) for _ in 1:10]),
        )
        @test_throws ErrorException Mooncake.DebugRRule(rrule!!)(x...)

        # Test that bad rdata is caught as a pre-condition.
        y, pb!! = Mooncake.DebugRRule(rrule!!)(zero_fcodual(sin), zero_fcodual(5.0))
        @test_throws(InvalidRDataException, pb!!(5))

        # Test that bad rdata is caught as a post-condition.
        rule_with_bad_pb(x::CoDual{Float64}) = x, dy -> (5,) # returns the wrong type
        y, pb!! = Mooncake.DebugRRule(rule_with_bad_pb)(zero_fcodual(5.0))
        @test_throws InvalidRDataException pb!!(1.0)

        # Test that bad rdata is caught as a post-condition.
        rule_with_bad_pb_length(x::CoDual{Float64}) = x, dy -> (5, 5.0) # returns the wrong type
        y, pb!! = Mooncake.DebugRRule(rule_with_bad_pb_length)(zero_fcodual(5.0))
        @test_throws ErrorException pb!!(1.0)
    end

    @testset "forward debug mode" begin
        @testset "argument checking" begin
            # Type mismatches must fail before entering the rule to avoid a segfault;
            # registry cases build and call with the same types.
            f = x -> 5x
            rule = Mooncake.build_frule(f, 5.0; debug_mode=true)
            @test_throws ArgumentError rule(
                Mooncake.lift(f, NoTangent()), Mooncake.lift(5.0f0, 1.0f0)
            )
        end

        # A slot requires the canonical forward representation of its value's type.
        @testset "V-coherence check" begin
            bad = Lifted{Float64,1,Mooncake.NoDual}(1.0, Mooncake.NoDual())
            @test_throws ErrorException Mooncake.verify_canonical_dual_type(bad)
            @test Mooncake.verify_canonical_dual_type(Mooncake.lift(3.14, 1.0)) === nothing
            @test_throws ErrorException Mooncake.verify_canonical_dual_type(
                Lifted{Vector{Float64},1}([1.0], (1.0,))
            )
            f = Mooncake.zero_lifted(Val(2), identity)
            @test_throws "same chunk width" Mooncake.DebugFRule((_, x) -> x)(
                f, Mooncake.lift(1.0, 1.0)
            )
            @test_throws "same chunk width" Mooncake.DebugFRule(
                (_, x) -> Mooncake.lift(primal(x), tangent(x, 1))
            )(
                f, Mooncake.zero_lifted(Val(2), 1.0)
            )
            xv = [1.0]
            GC.@preserve xv begin
                ptr_slot = Lifted{Ptr{Float64},1}(
                    pointer(xv), (Ptr{Tuple{Float64}}(UInt(pointer(xv))),)
                )
                @test Mooncake.verify_canonical_dual_type(ptr_slot) === nothing
            end
        end

        @testset "element type mismatch detected" begin
            # An `Any` container's V type cannot see its elements; the lane check must.
            rule = Mooncake.build_frule(identity, Any[1.0]; debug_mode=true)
            bad = Lifted{Vector{Any},1}(Any[1.0], Any[Mooncake.Nfwd.NDual(1.0f0, (1.0f0,))])
            @test_throws ArgumentError rule(Mooncake.zero_lifted(Val(1), identity), bad)
        end

        @testset "integration with test_rule" begin
            # `identity`'s `NoDual` slot needs interface-only checks.
            for (fargs, opts) in (
                ((sin, 1.0), (;)),
                ((sum, randn(5)), (;)),
                ((*, 2.0, 3.0), (; is_primitive=false)),
                # The argument check must not sharpen the type field to `Type{Float64}`.
                (((x, t) -> t.T(x) * 2, 2.0, (T=Float64,)), (; is_primitive=false)),
                ((identity, 5), (; interface_only=true, is_primitive=false)),
            )
                Mooncake.TestUtils.test_rule(
                    sr(123456),
                    fargs...;
                    mode=ForwardMode,
                    debug_mode=true,
                    perf_flag=:none,
                    opts...,
                )
            end
        end
    end
end
