using Pkg
Pkg.activate(@__DIR__)
Pkg.develop(; path=joinpath(@__DIR__, "..", "..", ".."))

using AllocCheck, FunctionWrappers, JET, Mooncake, StableRNGs, Test
using Mooncake.TestUtils: test_rule, test_tangent_interface, test_tangent_splitting
using FunctionWrappers: FunctionWrapper

struct Gain{A}
    a::A
end
(g::Gain)(x) = sum(g.a) * x

@testset "function_wrappers" begin

    # Tangent interface tests.
    rng = StableRNG(123)
    _data = Ref{Float64}(5.0)
    @testset "$p" for p in Any[
        FunctionWrapper{Float64,Tuple{Float64}}(sin),
        FunctionWrapper{Float64,Tuple{Float64}}(x -> x * _data[]),
    ]
        test_tangent_interface(rng, p)
        test_tangent_splitting(rng, p)

        # Check that we can run `to_cr_tangent` on tangents for FunctionWrappers.
        t = Mooncake.zero_tangent(p)
        @test Mooncake.to_cr_tangent(t) === t
    end

    FW = FunctionWrapper{Float64,Tuple{Float64}}
    a = [3.0]
    shared = (FW(Gain(a)), a)

    # Rule testing.
    @testset "$(typeof(fargs))" for (interface_only, perf_flag, opts, fargs...) in [
        (false, :none, (;), FunctionWrapper{Float64,Tuple{Float64}}, sin),
        (false, :none, (;), FunctionWrapper{Float64,Tuple{Float64}}(sin), 5.0),
        (
            false,
            :none,
            (is_primitive=false,),
            function (x, y)
                p = FunctionWrapper{Float64,Tuple{Float64}}(x -> x * y)
                out = 0.0
                for _ in 1:1_000
                    out += p(x)
                end
                return out
            end,
            5.0,
            4.0,
        ),
        (
            false,
            :none,
            (is_primitive=false,),
            function (x::Vector{Float64}, y::Float64)
                p = FunctionWrapper{Float64,Tuple{Float64}}(x -> x * y)
                out = 0.0
                for _x in x
                    out += p(_x)
                end
                return out
            end,
            randn(100),
            randn(),
        ),
        # Test constructing a FunctionWrapper with Nothing return type (#1005)
        (
            false,
            :none,
            (;),
            FunctionWrapper{
                Nothing,Tuple{Vector{Float64},Vector{Float64},Vector{Float64},Float64}
            },
            (du, u, p, t) -> (du[1]=p[1] * u[1]; nothing),
        ),
        # Test calling a FunctionWrapper with Nothing return type (#1005)
        (
            false,
            :none,
            (;),
            FunctionWrapper{
                Nothing,Tuple{Vector{Float64},Vector{Float64},Vector{Float64},Float64}
            }(
                (du, u, p, t) -> (du[1]=p[1] * u[1]; nothing)
            ),
            [0.0],
            [1.0],
            [2.0],
            0.5,
        ),
        (
            false,
            :none,
            (is_primitive=false, mode=Mooncake.ForwardMode),
            x -> (
                w=FunctionWrapper{Any,Tuple{Float64}}(Gain(x));
                GC.@preserve w w(2.0)::Float64
            ),
            3.0,
        ),
        (false, :none, (;), FW(Gain(3.0)), 0.5),
        (
            false,
            :none,
            (is_primitive=false, chunk_size=1),
            t -> (t[2][1]=2 * t[2][1] - 3; t[1](t[2][1])),
            Mooncake.CoDual(shared, Mooncake.randn_tangent(rng, shared)),
        ),
        (
            false,
            :none,
            (;
                throws=(; err=ArgumentError, msg="different callable"),
                mode=Mooncake.ForwardMode,
                chunk_size=1,
            ),
            Mooncake.Lifted{FW,1}(FW(Gain(7.0)), Mooncake.zero_dual(Val(1), FW(Gain(3.0)))),
            2.0,
        ),
    ]
        test_rule(rng, fargs...; perf_flag, interface_only, opts...)
    end

    # Not a row: `test_rule` seeds random directions, so it never runs the basis seeding.
    @testset "forward gradient" begin
        f(t) = t[1](t[3][1]) + t[2](1.0)
        b = 2.0
        fw = FW(x -> a[1] * x + b)
        t = (fw, fw, a)
        y, g = Mooncake.value_and_gradient!!(Mooncake.prepare_derivative_cache(f, t), f, t)
        @test y == 16.0
        @test g[2][1].dobj_ref[].fields.b == 2.0
        @test g[2][3] == [7.0]
    end

    # Not a row: `test_rule` builds new reverse tangents, which a prepared cache reuses.
    @testset "reverse cache refuses a grown capture" begin
        call(w, x) = w(x)
        b = [1.0]
        w = FW(Gain(b))
        cache = Mooncake.prepare_gradient_cache(call, w, 2.0)
        push!(b, 2.0)
        @test_throws Mooncake.PreparedCacheError Mooncake.value_and_gradient!!(
            cache, call, w, 2.0
        )
    end

    # Not a row: `test_rule` drops a `CoDual`'s tangent when it expects a throw.
    @test_throws "different callable" Mooncake.rrule!!(
        Mooncake.CoDual(FW(Gain(7.0)), Mooncake.zero_tangent(FW(Gain(3.0)))),
        Mooncake.zero_fcodual(2.0),
    )
end
