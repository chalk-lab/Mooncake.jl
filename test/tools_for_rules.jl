module ToolsForRulesResources

# Note: do not `using Mooncake` in this module to ensure that all of the macros work
# correctly if `Mooncake` is not in scope.
using ChainRulesCore, LinearAlgebra
using Base: IEEEFloat
using Mooncake:
    @mooncake_overlay,
    @zero_derivative,
    @from_rrule,
    MinimalCtx,
    DefaultCtx,
    @from_chainrules,
    ForwardMode,
    ReverseMode,
    NoFData,
    NoRData

const CRC = ChainRulesCore

local_function(x) = 3x
overlay_tester(x) = 2x
@mooncake_overlay overlay_tester(x) = local_function(x)

zero_tester(x) = 0
@zero_derivative MinimalCtx Tuple{typeof(zero_tester),Float64}

vararg_zero_tester(x...) = 0
@zero_derivative MinimalCtx Tuple{typeof(vararg_zero_tester),Vararg}

typed_vararg_zero_tester(x::Float64...) = 0
@zero_derivative MinimalCtx Tuple{typeof(typed_vararg_zero_tester),Vararg{Float64}}

counted_vararg_zero_tester(x::Float64...) = 0
@zero_derivative MinimalCtx Tuple{
    typeof(counted_vararg_zero_tester),Vararg{Float64,N}
} where {N}

nested_vararg_zero_tester(x::Vector{Float64}...) = 0
@zero_derivative MinimalCtx Tuple{
    typeof(nested_vararg_zero_tester),Vararg{Vector{Float64},N}
} where {N}

mixed_vararg_zero_tester(n::Int, x::Float64...) = 0
@zero_derivative MinimalCtx Tuple{typeof(mixed_vararg_zero_tester),Int,Vararg{Float64}}
@zero_derivative MinimalCtx Tuple{
    typeof(mixed_vararg_zero_tester),Int,Vararg{Float64,N}
} where {N}

zero_tester_forward_only(x) = 0
@zero_derivative MinimalCtx Tuple{typeof(zero_tester_forward_only),Float64} ForwardMode

zero_tester_reverse_only(x) = 0
@zero_derivative MinimalCtx Tuple{typeof(zero_tester_reverse_only),Float64} ReverseMode

# A primitive with a type-valued (DataType) argument; see the regression test below.
datatype_arg_zero_tester(::DataType) = 0
@zero_derivative MinimalCtx Tuple{typeof(datatype_arg_zero_tester),DataType}

# Widen the kind bound even when a `where` bound names it; leave S unchanged.
datatype_arg_zero_tester_param(::DataType, ::S) where {S<:Union{Real,DataType}} = 0
@zero_derivative MinimalCtx Tuple{
    typeof(datatype_arg_zero_tester_param),DataType,S
} where {S<:Union{Real,DataType}}

# Test case with isbits data.

bleh(x::Float64, y::Int) = x * y

CRC.frule((_, dx, _), ::typeof(bleh), x::Float64, y::Int) = x * y, dx * y

function CRC.rrule(::typeof(bleh), x::Float64, y::Int)
    return x * y, dz -> (CRC.NoTangent(), dz * y, CRC.NoTangent())
end

@from_chainrules DefaultCtx Tuple{typeof(bleh),Float64,Int} false

# Test case with heap-allocated input.

test_sum(x) = sum(x)

CRC.frule((_, dx), ::typeof(test_sum), x::AbstractArray{<:Real}) = sum(x), sum(dx)

function CRC.rrule(::typeof(test_sum), x::AbstractArray{<:Real})
    test_sum_pb(dy::Real) = CRC.NoTangent(), fill(dy, size(x))
    return test_sum(x), test_sum_pb
end

@from_chainrules DefaultCtx Tuple{typeof(test_sum),Array{<:Base.IEEEFloat}} false

# Test case with heap-allocated output.

test_scale(x::Real, y::AbstractVector{<:Real}) = x * y

function CRC.frule((_, dx, dy), ::typeof(test_scale), x::Real, y::AbstractVector{<:Real})
    return x * y, dx * y + x * dy
end

function CRC.rrule(::typeof(test_scale), x::Real, y::AbstractVector{<:Real})
    test_scale_pb(dout::AbstractVector{<:Real}) = CRC.NoTangent(), dot(dout, y), dout * x
    return x * y, test_scale_pb
end

@from_chainrules(
    DefaultCtx, Tuple{typeof(test_scale),Base.IEEEFloat,Vector{<:Base.IEEEFloat}}, false
)

# Test case with non-differentiable type as output.

test_nothing() = nothing

CRC.frule(_, ::typeof(test_nothing)) = (nothing, CRC.NoTangent())

function CRC.rrule(::typeof(test_nothing))
    test_nothing_pb(::CRC.NoTangent) = (CRC.NoTangent(),)
    return nothing, test_nothing_pb
end

@from_chainrules DefaultCtx Tuple{typeof(test_nothing)} false

# Unlike `nothing`, a float with a CRC.NoTangent result still needs a differentiable V
# at both width 1 (`lift`) and wider widths (`_lift_from_lanes`).
test_nondiff_float(x::Float64) = floor(x)

CRC.frule((_, _), ::typeof(test_nondiff_float), x::Float64) = (floor(x), CRC.NoTangent())

function CRC.rrule(::typeof(test_nondiff_float), x::Float64)
    test_nondiff_float_pb(::Float64) = (CRC.NoTangent(), CRC.NoTangent())
    return floor(x), test_nondiff_float_pb
end

@from_chainrules DefaultCtx Tuple{typeof(test_nondiff_float),Float64} false

# The array counterpart: `NoTangent` must give zero partials, not an unwritten block.
test_nondiff_float_array(x::Vector{Float64}) = round.(x)

function CRC.frule((_, _), ::typeof(test_nondiff_float_array), x::Vector{Float64})
    return round.(x), CRC.NoTangent()
end

function CRC.rrule(::typeof(test_nondiff_float_array), x::Vector{Float64})
    test_nondiff_float_array_pb(_) = (CRC.NoTangent(), CRC.NoTangent())
    return round.(x), test_nondiff_float_array_pb
end

@from_chainrules DefaultCtx Tuple{typeof(test_nondiff_float_array),Vector{Float64}} false

# One array returned twice must keep one forward V at every width.
test_dup_array(x::Float64) = (v=[x, 2x]; (v, v))

function CRC.frule((_, dx), ::typeof(test_dup_array), x::Float64)
    dv = [dx, 2dx]
    return test_dup_array(x), CRC.Tangent{Tuple{Vector{Float64},Vector{Float64}}}(dv, dv)
end

@from_chainrules DefaultCtx Tuple{typeof(test_dup_array),Float64} false ForwardMode

# An array lane one element short must raise at every width, not be zero-padded.
test_short_lane(x::Float64) = ([x, 2x, 3x], x)

function CRC.frule((_, dx), ::typeof(test_short_lane), x::Float64)
    return test_short_lane(x), CRC.Tangent{Tuple{Vector{Float64},Float64}}([dx, 2dx], dx)
end

@from_chainrules DefaultCtx Tuple{typeof(test_short_lane),Float64} false ForwardMode

# A 2x2 lane for a 4-element `Vector` must raise as a shape error at every width.
test_ndims_lane(x::Float64) = ([x, 2x, 3x, 4x], x)

function CRC.frule((_, dx), ::typeof(test_ndims_lane), x::Float64)
    dv = [dx 2dx; 3dx 4dx]
    return test_ndims_lane(x), CRC.Tangent{Tuple{Vector{Float64},Float64}}(dv, dx)
end

@from_chainrules DefaultCtx Tuple{typeof(test_ndims_lane),Float64} false ForwardMode

# A seed of 1 gives a 2x2 lane and any other seed a `Vector`, so lanes seeded (1, 2) mix
# array types and must still raise a shape error.
test_mixed_lane(x::Float64) = [x, 2x, 3x, 4x]

function CRC.frule((_, dx), ::typeof(test_mixed_lane), x::Float64)
    return test_mixed_lane(x), dx == 1 ? [dx 2dx; 3dx 4dx] : [dx, 2dx, 3dx, 4dx]
end

@from_chainrules DefaultCtx Tuple{typeof(test_mixed_lane),Float64} false ForwardMode

# Test case in which ChainRulesCore returns a tangent which is of the "wrong" type from the
# perspective of Mooncake.jl. In this instance, some kind of error should be thrown, rather
# than it being possible for the error to propagate.

test_bad_rdata(x::Real) = 5x

function CRC.rrule(::typeof(test_bad_rdata), x::Float64)
    test_bad_rdata_pb(dy::Float64) = CRC.NoTangent(), Float32(dy * 5)
    return 5x, test_bad_rdata_pb
end

@from_rrule DefaultCtx Tuple{typeof(test_bad_rdata),Float64} false

# Test case for rule with diagonal dispatch.
test_add(x, y) = x + y
function CRC.rrule(::typeof(test_add), x, y)
    test_add_pb(dout) = CRC.NoTangent(), dout, dout
    return x + y, test_add_pb
end
@from_rrule DefaultCtx Tuple{typeof(test_add),T,T} where {T<:IEEEFloat} false

# Test case for rule with non-differentiable kwargs.
test_kwargs(x; y::Bool=false) = y ? x : 2x

function CRC.frule((_, dx), ::typeof(test_kwargs), x::Float64; y::Bool=false)
    return test_kwargs(x; y), y ? dx : 2dx
end

function CRC.rrule(::typeof(test_kwargs), x::Float64; y::Bool=false)
    test_kwargs_pb(dz::Float64) = CRC.NoTangent(), y ? dz : 2dz
    return y ? x : 2x, test_kwargs_pb
end

@from_chainrules(DefaultCtx, Tuple{typeof(test_kwargs),Float64}, true)

# Test case for rule with differentiable types used in a non-differentiable way.
test_kwargs_conditional(x; y::Float64=1.0) = y > 0 ? x : 2x

function CRC.frule((_, dx), ::typeof(test_kwargs_conditional), x::Float64; y::Float64=1.0)
    return test_kwargs_conditional(x; y), y > 0 ? dx : 2dx
end

function CRC.rrule(::typeof(test_kwargs_conditional), x::Float64; y::Float64=1.0)
    test_kwargs_cond_pb(dz::Float64) = CRC.NoTangent(), y > 0 ? dz : 2dz
    return y > 0 ? x : 2x, test_kwargs_cond_pb
end

@from_chainrules(DefaultCtx, Tuple{typeof(test_kwargs_conditional),Float64}, true)

# Test case for mode-specific @from_chainrules.

fwd_only_chainrules(x::Float64) = 3x
rev_only_chainrules(x::Float64) = 4x

CRC.frule((_, dx), ::typeof(fwd_only_chainrules), x::Float64) = (3x, 3dx)
function CRC.rrule(::typeof(fwd_only_chainrules), x::Float64)
    pb(dy::Float64) = (CRC.NoTangent(), 3dy)
    return 3x, pb
end

CRC.frule((_, dx), ::typeof(rev_only_chainrules), x::Float64) = (4x, 4dx)
function CRC.rrule(::typeof(rev_only_chainrules), x::Float64)
    pb(dy::Float64) = (CRC.NoTangent(), 4dy)
    return 4x, pb
end

@from_chainrules DefaultCtx Tuple{typeof(fwd_only_chainrules),Float64} false ForwardMode
@from_chainrules DefaultCtx Tuple{typeof(rev_only_chainrules),Float64} false ReverseMode

end

@testset "tools_for_rules" begin
    @testset "mooncake_overlay" begin
        f = ToolsForRulesResources.overlay_tester
        rule = Mooncake.build_rrule(Tuple{typeof(f),Float64})
        @test value_and_gradient!!(rule, f, 5.0) == (15.0, (NoTangent(), 3.0))
    end
    @testset "zero_derivative" begin
        test_rule(
            sr(123),
            ToolsForRulesResources.zero_tester,
            5.0;
            is_primitive=true,
            perf_flag=:stability_and_allocs,
        )
        test_rule(
            sr(123),
            ToolsForRulesResources.vararg_zero_tester,
            5.0,
            4.0;
            is_primitive=true,
            perf_flag=:stability_and_allocs,
        )
        test_rule(
            sr(123),
            ToolsForRulesResources.typed_vararg_zero_tester,
            5.0,
            4.0;
            is_primitive=true,
            perf_flag=:stability_and_allocs,
        )
        test_rule(
            sr(123),
            ToolsForRulesResources.counted_vararg_zero_tester,
            5.0,
            4.0;
            is_primitive=true,
            perf_flag=:stability_and_allocs,
        )
        test_rule(
            sr(123),
            ToolsForRulesResources.counted_vararg_zero_tester;
            is_primitive=true,
            perf_flag=:stability_and_allocs,
        )
        test_rule(
            sr(123),
            ToolsForRulesResources.nested_vararg_zero_tester,
            [5.0],
            [4.0];
            is_primitive=true,
            perf_flag=:stability_and_allocs,
        )
        test_rule(
            sr(123),
            ToolsForRulesResources.mixed_vararg_zero_tester,
            3,
            5.0,
            4.0;
            is_primitive=true,
            perf_flag=:stability_and_allocs,
        )
        test_rule(
            sr(123),
            ToolsForRulesResources.mixed_vararg_zero_tester,
            3;
            is_primitive=true,
            perf_flag=:stability_and_allocs,
        )

        @testset "type-valued (DataType) argument" begin
            # The existential must dispatch without inferring `unreachable` (Base.padding
            # on Julia 1.12); Lifted invariance requires widening the kind bound to Type.
            existential = Mooncake.Lifted{Type{_A},1,Mooncake.NoDual} where {_A}
            s_slot = Mooncake.Lifted{Float64,1,Mooncake.Nfwd.NDual{Float64,1}}
            # With `where`, widen DataType but keep S direct: calls involving static
            # parameters are invalid in signature type positions.
            f_param = ToolsForRulesResources.datatype_arg_zero_tester_param
            for (f, slots) in (
                (ToolsForRulesResources.datatype_arg_zero_tester, (existential,)),
                (f_param, (existential, s_slot)),
            )
                f_slot = Mooncake.Lifted{typeof(f),1,Mooncake.NoDual}
                @test hasmethod(Mooncake.frule!!, Tuple{f_slot,slots...})
            end
        end

        @test_throws(
            r"@zero_derivative: `Vararg` may only appear as the last element of",
            Mooncake.@zero_derivative MinimalCtx Tuple{Vararg,typeof(zero_tester)}
        )

        world = Base.get_world_counter()
        perf_flag = :stability_and_allocs
        @testset "forward mode only" begin
            sig = Tuple{typeof(ToolsForRulesResources.zero_tester_forward_only),Float64}
            @test is_primitive(MinimalCtx, ForwardMode, sig, world)
            @test !is_primitive(MinimalCtx, ReverseMode, sig, world)
            args = (ToolsForRulesResources.zero_tester_forward_only, 5.0)
            test_rule(sr(123), args...; is_primitive=true, perf_flag, mode=ForwardMode)
        end
        @testset "reverse mode only" begin
            sig = Tuple{typeof(ToolsForRulesResources.zero_tester_reverse_only),Float64}
            @test !is_primitive(MinimalCtx, ForwardMode, sig, world)
            @test is_primitive(MinimalCtx, ReverseMode, sig, world)
            args = (ToolsForRulesResources.zero_tester_reverse_only, 5.0)
            test_rule(sr(123), args...; is_primitive=true, perf_flag, mode=ReverseMode)
        end
    end
    @testset "chain_rules_macro" begin
        @testset "to_cr_tangent" for (t, t_cr) in Any[
            (5.0, 5.0),
            (ones(5), ones(5)),
            (NoTangent(), ChainRulesCore.NoTangent()),
            ((5.0, 4.0), ChainRulesCore.Tangent{Any}(5.0, 4.0)),
            ((a=5.0, b=4.0), ChainRulesCore.Tangent{Any}(; a=5.0, b=4.0)),
            ([ones(5), NoTangent()], [ones(5), ChainRulesCore.NoTangent()]),
            (
                Tangent((a=5.0, b=NoTangent())),
                ChainRulesCore.Tangent{Any}(; a=5.0, b=ChainRulesCore.NoTangent()),
            ),
            (
                MutableTangent((a=5.0, b=ones(3))),
                ChainRulesCore.Tangent{Any}(; a=5.0, b=ones(3)),
            ),
            (PossiblyUninitTangent{Float64}(5.0), 5.0),
            (PossiblyUninitTangent{Vector{Float64}}([5.0]), [5.0]),
            (PossiblyUninitTangent{Vector{Float64}}(), ChainRulesCore.ZeroTangent()),
        ]
            @test Mooncake.to_cr_tangent(t) == t_cr
        end
        @static if VERSION >= v"1.11-rc4"
            @testset "to_cr_tangent" begin
                @test Mooncake.to_cr_tangent(Memory{Float64}([1.0, 2.0])) == [1.0, 2.0]
                @test Mooncake.to_cr_tangent(zero_tangent(Memory{Int}(undef, 2))) ==
                    [ChainRulesCore.NoTangent(), ChainRulesCore.NoTangent()]
                t = Memory{Vector{Float64}}(undef, 2)
                t[2] = [3.0]
                @test Mooncake.to_cr_tangent(t) == [ChainRulesCore.ZeroTangent(), [3.0]]
            end
        end
        @testset "mooncake_tangent($(typeof(p)), $(typeof(t)))" for (p, t) in Any[
            (5, ChainRulesCore.NoTangent()),
            (5.0, 4.0),
            (randn(5), randn(5)),
            ([randn(5)], [randn(5)]),
            ((5.0, 4), (4.0, ChainRulesCore.NoTangent())),
        ]
            @test Mooncake.mooncake_tangent(p, t) isa tangent_type(typeof(p))
        end
        @testset "rules: $(typeof(fargs))" for fargs in Any[
            (ToolsForRulesResources.bleh, 5.0, 4),
            (ToolsForRulesResources.test_sum, ones(5)),
            (ToolsForRulesResources.test_scale, 5.0, randn(3)),
            (ToolsForRulesResources.test_nothing,),
            (ToolsForRulesResources.test_nondiff_float, 3.7),
            (ToolsForRulesResources.test_nondiff_float_array, randn(3)),
            (Core.kwcall, (y=true,), ToolsForRulesResources.test_kwargs, 5.0),
            (Core.kwcall, (y=false,), ToolsForRulesResources.test_kwargs, 5.0),
            (ToolsForRulesResources.test_kwargs, 5.0),
            (Core.kwcall, (y=-1.0,), ToolsForRulesResources.test_kwargs_conditional, 5.0),
            (Core.kwcall, (y=1.0,), ToolsForRulesResources.test_kwargs_conditional, 5.0),
            (ToolsForRulesResources.test_kwargs_conditional, 5.0),
        ]
            test_rule(sr(1), fargs...; perf_flag=:none, is_primitive=true, mode=ForwardMode)
            test_rule(
                sr(1), fargs...; perf_flag=:stability, is_primitive=true, mode=ReverseMode
            )
        end
        @testset "NoTangent array result has zero partials" begin
            # Finite differences cannot see small garbage, so check the partials exactly.
            g, x = ToolsForRulesResources.test_nondiff_float_array, collect(1.0:64.0)
            for w in (1, 2)
                y = Mooncake.frule!!(
                    Mooncake.zero_lifted(Val(w), g), Mooncake.zero_lifted(Val(w), x)
                )
                @test all(k -> all(iszero, tangent(y, k)), 1:w)
            end
        end
        @testset "repeated array result" begin
            f = ToolsForRulesResources.test_dup_array
            test_rule(sr(1), f, 1.5; is_primitive=true, mode=ForwardMode)
        end
        @testset "mis-shaped array lane" begin
            fs = (
                ToolsForRulesResources.test_short_lane,
                ToolsForRulesResources.test_ndims_lane,
            )
            for f in fs, chunk_size in (1, 2)
                TestUtils.test_rule_throws(
                    sr(1), f, 1.5; err=DimensionMismatch, mode=ForwardMode, chunk_size
                )
            end
            f = ToolsForRulesResources.test_mixed_lane
            x = Mooncake._lift_from_lanes(1.5, (1.0, 2.0))
            TestUtils.test_rule_throws(
                sr(1), f, x; err=DimensionMismatch, mode=ForwardMode, chunk_size=2
            )
        end
        @testset "bad rdata" begin
            f = ToolsForRulesResources.test_bad_rdata
            out, pb!! = Mooncake.rrule!!(zero_fcodual(f), zero_fcodual(3.0))
            @test_throws ArgumentError pb!!(5.0)
        end
        @testset "forward mode only" begin
            world = Base.get_world_counter()
            sig = Tuple{typeof(ToolsForRulesResources.fwd_only_chainrules),Float64}
            @test is_primitive(DefaultCtx, ForwardMode, sig, world)
            @test !is_primitive(DefaultCtx, ReverseMode, sig, world)
            test_rule(
                sr(1),
                ToolsForRulesResources.fwd_only_chainrules,
                5.0;
                perf_flag=:none,
                is_primitive=true,
                mode=ForwardMode,
            )
            rrule_sig = Tuple{
                CoDual{typeof(ToolsForRulesResources.fwd_only_chainrules)},CoDual{Float64}
            }
            @test !hasmethod(rrule!!, rrule_sig)
        end
        @testset "reverse mode only" begin
            world = Base.get_world_counter()
            sig = Tuple{typeof(ToolsForRulesResources.rev_only_chainrules),Float64}
            @test !is_primitive(DefaultCtx, ForwardMode, sig, world)
            @test is_primitive(DefaultCtx, ReverseMode, sig, world)
            test_rule(
                sr(1),
                ToolsForRulesResources.rev_only_chainrules,
                5.0;
                perf_flag=:none,
                is_primitive=true,
                mode=ReverseMode,
            )
            frule_sig = Tuple{
                Lifted{typeof(ToolsForRulesResources.rev_only_chainrules)},Lifted{Float64}
            }
            @test !hasmethod(Mooncake.frule!!, frule_sig)
        end
        @testset "invalid mode" begin
            bad_mode_exprs = [
                :(Mooncake.@from_chainrules DefaultCtx Tuple{
                    typeof(ToolsForRulesResources.test_sum),Array{<:Base.IEEEFloat}
                } false BadMode),
                :(Mooncake.@from_chainrules DefaultCtx Tuple{
                    typeof(ToolsForRulesResources.test_sum),Array{<:Base.IEEEFloat}
                } false Mooncake.ForwardMode),
            ]
            for expr in bad_mode_exprs
                err = @test_throws LoadError eval(expr)
                @test err.value.error isa ArgumentError
            end
        end

        @testset "@from_chainrules width>1 unsupported result errors loudly" begin
            # NamedTuple works via width-1 `lift` but needs a clear wider-width error.
            @test_throws ArgumentError Mooncake._lift_from_lanes(
                (a=1.0, b=2.0), ((a=0.1, b=0.2), (a=0.3, b=0.4))
            )
            # Conflicting lanes for one storage raise, as `lift` does at width 1.
            y = [2.0]
            @test_throws "conflicting tangents" Mooncake._lift_from_lanes(
                (y, y), (([1.0], [2.0]), ([1.0], [2.0]))
            )
            for wrap in (identity, tuple, Ref), order in (identity, reverse)
                p = order((wrap(y), y))
                lane = order((NoTangent(), [1.0]))
                @test_throws "conflicting tangents" Mooncake._lift_from_lanes(
                    p, (lane, lane)
                )
                lane = order((NoTangent(), [0.0]))
                z = Mooncake._lift_from_lanes(p, (lane, lane))
                @test has_equal_data(tangent(z, 1), zero_tangent(p))
            end
            # A float's `NoTangent` lane beside an array is zero, not a conflict.
            lanes = ((NoTangent(), [1.0]), (NoTangent(), [3.0]))
            @test tangent(Mooncake._lift_from_lanes((1.0, [2.0]), lanes), 2) == (0.0, [3.0])
        end

        @testset "increment_and_get_rdata!(f, r, t) specialized dispatches" begin
            f_no = NoFData()
            r_no = NoRData()

            @testset "NoFData - homogeneous Tuple rdata" begin
                # f_no, r, t - NoFData, Tuple{Float64, Float64}, Tangent{Any, <:Tuple}
                r = (rand(), rand())
                dr = (rand(), rand())
                t = ChainRulesCore.Tangent{Any,typeof(r)}(dr)

                result = Mooncake.increment_and_get_rdata!(f_no, r, t)

                @test result isa typeof(r)
                @test result[1] ≈ r[1] + dr[1]
                @test result[2] ≈ r[2] + dr[2]
            end

            @testset "NoFData - heterogeneous Tuple rdata" begin
                # f_no, r, t - NoFData, Tuple{Tuple{Float64,Float64}, Float64}, Tangent{Any, <:Tuple}
                r = ((rand(), rand()), rand())
                dr = ((rand(), rand()), rand())
                t = ChainRulesCore.Tangent{Any,typeof(r)}(dr)

                result = Mooncake.increment_and_get_rdata!(f_no, r, t)

                @test result isa typeof(r)
                @test result[1][1] ≈ r[1][1] + dr[1][1]
                @test result[1][2] ≈ r[1][2] + dr[1][2]
                @test result[2] ≈ r[2] + dr[2]
            end

            @testset "NoRData - homogeneous Tuple fdata" begin
                # f, r_no, t - Tuple{Vector{Float64}, Vector{Float64}}, NoRData, Tangent{Any, <:Tuple}
                f1_orig = rand(3)
                f2_orig = rand(3)
                f = (copy(f1_orig), copy(f2_orig))

                df1, df2 = rand(3), rand(3)
                t = ChainRulesCore.Tangent{Any,typeof(f)}((df1, df2))

                result = Mooncake.increment_and_get_rdata!(f, r_no, t)

                @test result isa typeof(r_no)
                @test f[1] ≈ f1_orig + df1
                @test f[2] ≈ f2_orig + df2
            end

            @testset "NoRData - heterogeneous Tuple fdata" begin
                # f, r_no, t - Tuple{Vector{Float64}, Vector{Float64}} (different lengths), NoRData, Tangent{Any, <:Tuple}
                f1_orig = rand(3)
                f2_orig = rand(2)
                f = (copy(f1_orig), copy(f2_orig))

                df1, df2 = rand(3), rand(2)
                t = ChainRulesCore.Tangent{Any,typeof(f)}((df1, df2))

                result = Mooncake.increment_and_get_rdata!(f, r_no, t)

                @test result isa typeof(r_no)
                @test f[1] ≈ f1_orig + df1
                @test f[2] ≈ f2_orig + df2
            end

            @testset "Mixed - Tuple{Vector, Tuple} fdata and rdata" begin
                # f1, r1, t1 - Tuple{Vector{Float64}, NoFData}, Tuple{NoRData, Tuple{Float64,Float64}}, Tangent{Any, <:Tuple}
                f1_orig = rand(3)
                f1 = (copy(f1_orig), f_no)

                r2 = (rand(), rand())
                r1 = (r_no, r2)

                df1 = rand(3)
                dr2 = (rand(), rand())
                t1 = ChainRulesCore.Tangent{Any,typeof((f1_orig, r2))}((df1, dr2))

                result = Mooncake.increment_and_get_rdata!(f1, r1, t1)

                @test result isa typeof(r1)
                @test result[1] isa typeof(r_no)
                @test result[2][1] ≈ r2[1] + dr2[1]
                @test result[2][2] ≈ r2[2] + dr2[2]
                @test f1[1] ≈ f1_orig + df1
            end
        end
    end
end
