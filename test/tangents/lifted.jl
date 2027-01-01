# True when `x` reaches itself. Only ancestors count, so a value merely shared between two
# fields (a DAG) is not self-referential — hence the removal on the way out.
function _self_referential(@nospecialize(x), seen=Base.IdSet{Any}())
    (isbits(x) || x isa Type || x isa Symbol) && return false
    x in seen && return true
    push!(seen, x)
    try
        if x isa AbstractArray && !isbitstype(eltype(x))
            for i in eachindex(x)
                isassigned(x, i) && _self_referential(x[i], seen) && return true
            end
        else
            for f in 1:nfields(x)
                isdefined(x, f) && _self_referential(getfield(x, f), seen) && return true
            end
        end
    finally
        delete!(seen, x)
    end
    return false
end

struct LiftedTest_Point
    x::Float64
    y::Float64
end
mutable struct LiftedTest_RefF
    v::Float64
end
# An `Any` field holding an aggregate exercises recursive lane materialisation.
struct LiftedTest_AbstractHeld
    x::Any
end
# An immutable struct holding a `Ref`, whose reverse tangent field is a `MutableTangent`.
struct LiftedTest_RefContainer
    r::Base.RefValue{Float64}
end
struct LiftedTest_TwoArrays  # two fields that may alias one mutable (non-float-eltype) array
    p::Vector{Vector{Float64}}
    q::Vector{Vector{Float64}}
end
abstract type LiftedTest_AbsScalar end
struct LiftedTest_ConcScalar <: LiftedTest_AbsScalar
    μ::Float64
    σ::Float64
end

# An opaque handle, the shape CUDA's `DataRef` has: no forward derivative (`dual_type` is
# `NoDual`); its reverse tangent is the handle itself, reused as shared cotangent storage.
struct LiftedTest_Handle
    id::Int
end
Mooncake.tangent_type(::Type{LiftedTest_Handle}) = LiftedTest_Handle
Mooncake.dual_type(::Val{N}, ::Type{LiftedTest_Handle}) where {N} = Mooncake.NoDual
Mooncake.zero_tangent_internal(x::LiftedTest_Handle, ::Mooncake.MaybeCache) = x
# A custom reverse tangent with no `dual_type`: the structural lift must refuse it.
struct LiftedTest_CustomTangent
    id::Int
end
Mooncake.tangent_type(::Type{LiftedTest_CustomTangent}) = LiftedTest_CustomTangent
# Custom reverse tangents with a V over the primal's fields, but no `_tangent_internal`.
struct LiftedTest_FieldV
    x::Float64
end
mutable struct LiftedTest_MutableFieldV
    x::Float64
end
for (P, W) in
    ((:LiftedTest_FieldV, :ImmutableDual), (:LiftedTest_MutableFieldV, :MutableDual))
    @eval Mooncake.tangent_type(::Type{$P}) = $P
    @eval function Mooncake.dual_type(w::Val, ::Type{$P})
        return Mooncake.$W{@NamedTuple{x::Mooncake.dual_type(w, Float64)}}
    end
end
struct LiftedTest_FloatInt <: Integer
    x::Float64
end
mutable struct LiftedTest_Partial
    a::Float64
    b::Vector{Float64}
    LiftedTest_Partial(a) = new(a)
end

using Mooncake:
    Lifted,
    tangent_view,
    NDual,
    NDualArray,
    NoDual,
    ImmutableDual,
    MutableDual,
    lifted_type,
    zero_lifted,
    uninit_lifted,
    randn_lifted,
    uninit_dual,
    randn_dual,
    basis_lifted!!,
    lift,
    unlift
using Mooncake.TestUtils: test_lifted, test_lifted_type

const ND = NDual
# The V of an array type `A` at width `N`, whose elements have the V `W`.
function array_V(A, N, W=ND{eltype(A),N})
    return NDualArray{
        eltype(A),N,ndims(A),A,W,Mooncake.PartialsBlock{eltype(A),ndims(A) + 1}
    }
end

@testset "lifted" begin
    nd(v::T, parts::Vararg{T,N}) where {T,N} = NDual{T,N}(v, parts)

    @testset "one `Ref` reached twice lifts to one V" begin
        # Bespoke: `test_lifted` counts arrays, and an `NDualRef` holds none.
        x = (r=Ref(1.0); (r, r))
        v = tangent(lift(x, zero_tangent(x)))
        @test v[1] === v[2]
    end

    @testset "Lifted slot basics" begin
        # An `NDualArray` names the primal it was built over, so the slot takes its primal from
        # there: pairing array `a` with a representation over `b` cannot name `a`.
        a, b = [1.0, 2.0, 3.0], [10.0, 20.0, 30.0]
        @test primal(Lifted{Vector{Float64},1}(a, tangent(zero_lifted(Val(1), b)))) === b
        # A short seed would be read past its end, a long one silently truncated.
        seeds = Any[
            ([ones(2), ones(2)], [ones(2)], [ones(2), ones(2), ones(2)]),
            ([:a, :b], [NoTangent()], fill(NoTangent(), 3)),
            (ones(2), ones(1), ones(3)),
        ]
        @static if VERSION >= v"1.11-rc4"
            M(v) = copyto!(Memory{eltype(v)}(undef, length(v)), v)
            seeds = [seeds; map(c -> map(M, c), seeds)]
            push!(seeds, map(memoryref, seeds[6]), map(memoryref, seeds[4]))
            # A seed ref at another offset names another element as its `[]`.
            for m in (M(ones(3)), M([ones(1), ones(1), ones(1)]))
                @test_throws DimensionMismatch lift((memoryref(m, 2),), (memoryref(m, 1),))
            end
        end
        push!(
            seeds,
            (Core.svec(1.0, 2.0), Any[1.0], Any[1.0, 1.0, 1.0]),
            (
                IdDict(:a => 1.0, :b => 2.0),
                IdDict(:a => 1.0),
                IdDict(:a => 1.0, :b => 1.0, :c => 1.0),
            ),
        )
        @testset for (x, short, long) in seeds, s in (short, long)
            @test_throws DimensionMismatch lift(x, s)
            @test_throws DimensionMismatch lift((x,), (s,))
        end
        @test_throws DimensionMismatch lift(IdDict(:a => 1.0), IdDict(:b => 1.0))
    end

    @testset "pointer slots" begin
        # Pointer metadata must match the slot's width and share one buffer.
        p, q = Ptr{Float64}(16), Ptr{Cvoid}(16)
        for lanes in (Mooncake.PointerDual((p,)), (p,), (p, Ptr{Float32}(16)))
            @test_throws "width 2" Lifted{Ptr{Float64},2}(p, lanes)
        end
        @test_throws "width 2" Lifted{Ptr{Float64},2,NoDual}(p, NoDual())
        @test_throws "matching width" Mooncake.PointerDual{2}(
            (q, q), Mooncake.PointerDual{1}
        )
        @test_throws "one shared buffer" Mooncake.PointerDual{2}(
            (q, q + 8), Mooncake.PointerDual{2}
        )
        @test isbitstype(dual_type(Val(8), Ptr{Float64}))
    end

    dual_types = Any[
        # IEEEFloat scalars.
        (1, Float64, ND{Float64,1}),
        (3, Float32, ND{Float32,3}),
        (4, Float64, ND{Float64,4}),
        # Dense arrays: parallel-arrays NDualArray.
        (2, Vector{Float64}, array_V(Vector{Float64}, 2)),
        (1, Matrix{Float32}, array_V(Matrix{Float32}, 1)),
        # Complex scalars and arrays.
        (2, Complex{Float64}, Complex{ND{Float64,2}}),
        (1, Complex{Float32}, Complex{ND{Float32,1}}),
        (2, Vector{ComplexF64}, array_V(Vector{ComplexF64}, 2, Complex{ND{Float64,2}})),
        # Tuples / NamedTuples: element-wise recursion.
        (2, Tuple{Float64}, Tuple{ND{Float64,2}}),
        (2, Tuple{Float64,Float32}, Tuple{ND{Float64,2},ND{Float32,2}}),
        (
            2,
            Tuple{Float64,Vector{Float64}},
            Tuple{ND{Float64,2},array_V(Vector{Float64}, 2)},
        ),
        (
            2,
            NamedTuple{(:a, :b),Tuple{Float64,Float32}},
            NamedTuple{(:a, :b),Tuple{ND{Float64,2},ND{Float32,2}}},
        ),
        (
            2,
            NamedTuple{(:x, :y),Tuple{Float64,Vector{Float64}}},
            NamedTuple{(:x, :y),Tuple{ND{Float64,2},array_V(Vector{Float64}, 2)}},
        ),
        # Struct lifts: Immutable/MutableDual over the per-field NamedTuple.
        (
            2,
            LiftedTest_Point,
            ImmutableDual{NamedTuple{(:x, :y),Tuple{ND{Float64,2},ND{Float64,2}}}},
        ),
        (3, LiftedTest_RefF, MutableDual{NamedTuple{(:v,),Tuple{ND{Float64,3}}}}),
        # Structural arrays: element-wise.
        (2, Vector{Int}, Vector{Mooncake.NoDual}),
        (2, Vector{Vector{Float64}}, Vector{array_V(Vector{Float64}, 2)}),
        # Custom canonical Vs.
        (2, Base.RefValue{Float64}, Mooncake.NDualRef{Float64,2}),
        (2, Ptr{Float64}, Mooncake.PointerDual{2}),
        # Tuple unions and `Vararg` tuples have no single element list to recurse over.
        (2, Union{Tuple{Float64},Tuple{Float64,Float64}}, Any),
        (2, Union{Tuple{},Tuple{Float64}}, Any),
        (2, Union{Tuple{T},Tuple{T,T}} where {T<:AbstractFloat}, Any),
        (2, Tuple{Vararg{Float64}}, Any),
        # A non-concrete tuple admits its wholly non-differentiable concretisations.
        (2, Tuple{Real}, Union{NoDual,Tuple{Any}}),
        (2, Integer, Any),
        (2, Union{Float64,Nothing}, Any),
        (2, @NamedTuple{a::Float64, b::Any}, Any),
        # The bottom type, and `NoDual` where reverse mode has `NoTangent`.
        (1, Union{}, Union{}),
        (3, Union{}, Union{}),
        (2, Tuple{}, NoDual),
        (2, Bool, NoDual),
        (2, Int8, NoDual),
        (2, UInt128, NoDual),
        (2, BigInt, NoDual),
        (2, Char, NoDual),
        (2, Symbol, NoDual),
        (2, Nothing, NoDual),
        (2, DataType, NoDual),
        (2, TypeVar, NoDual),
        (2, Module, NoDual),
        (2, Expr, NoDual),
        (2, Cstring, NoDual),
        (2, Cwstring, NoDual),
        # An `Integer` can hold a float field, and a field can be uninitialised.
        (2, LiftedTest_FloatInt, ImmutableDual{@NamedTuple{x::ND{Float64,2}}}),
        (
            2,
            LiftedTest_Partial,
            MutableDual{
                @NamedTuple{
                    a::ND{Float64,2},
                    b::Mooncake.PossiblyUninitTangent{array_V(Vector{Float64}, 2)},
                }
            },
        ),
    ]
    # A fieldless differentiable type carries one tangent per lane.
    if isdefined(Core, :BFloat16)
        push!(dual_types, (2, Core.BFloat16, NTuple{2,Core.BFloat16}))
    end
    @static if VERSION >= v"1.11-rc4"
        ref_V = Mooncake.NDualMemoryRef{Float64,2,Memory{Float64}}
        push!(dual_types, (2, MemoryRef{Float64}, ref_V))
        push!(dual_types, (2, Memory{Float64}, array_V(Memory{Float64}, 2)))
    end
    @testset "dual_type $P (N=$N)" for (N, P, V) in dual_types
        @test dual_type(Val(N), P) === V
        V === NoDual && @test tangent_type(P) === NoTangent
    end

    @testset "a canonical NoDual over a non-`NoTangent` primal is not refused" begin
        # dual_type licenses NoDual despite a real reverse placeholder, as for CUDA DataRef.
        h = LiftedTest_Handle(7)
        @test unlift(Lifted{LiftedTest_Handle,1,NoDual}(h, NoDual())) === (h, h)
    end

    @testset "`lifted_type` of metatype kinds and unions" begin
        # All four concrete metatype kinds need unbounded slots for runtime Type{X} primals.
        for T in (DataType, UnionAll, Union, Core.TypeofBottom), N in (1, 3)
            @test lifted_type(Val(N), T) isa UnionAll
        end
        @test lifted_type(Val(1), Type{Float64}) === Lifted{Type{Float64},1,NoDual}
        # Only a union of non-differentiable members splits into its members' slots.
        @test lifted_type(Val(2), Union{Int,Nothing}) ===
            Union{Lifted{Int,2,NoDual},Lifted{Nothing,2,NoDual}}
        @test lifted_type(Val(2), Union{Float64,Nothing}) ==
            (Lifted{T,2,V} where {T<:Union{Float64,Nothing},V})
    end

    if isdefined(Core, :BFloat16)
        @testset "a pair of BFloat16s is read by element, not by lane" begin
            # At width 2 the pair's V has the type of one BFloat16's.
            b = Base.Fix1(reinterpret, Core.BFloat16)
            x = (b(0x3f80), b(0x4000))
            v = ((b(0x0001), b(0x0002)), (b(0x0003), b(0x0004)))
            @test tangent(Lifted{typeof(x),2}(x, v), 1) === (b(0x0001), b(0x0003))
        end
    end

    @testset "a slot's forward value must be its primal's `dual_type`" begin
        x = Any[2.0]
        v = [Mooncake.Nfwd.NDual(2.0, ntuple(Float64, 8))]
        @test_throws ["ArgumentError:", "must carry"] Lifted{Vector{Any},8}(x, v)
        @test_throws "must carry" Lifted{Float64,1}(3.0, NoDual())
        @test_throws "must carry" Lifted{Float64,1,Any}(3.0, NoDual())
        # A widened V admits any representation, so the lane read refuses it instead.
        x = convert(@NamedTuple{x::Any}, (x=3.0,))
        @test_throws "is valid only where" tangent(Lifted{typeof(x),1}(x, NoDual()), 1)
    end

    @testset "a custom reverse tangent without its forward methods is refused" begin
        # Bespoke: `test_lifted` asserts a coherent V, and this is a refusal, deferred to
        # the call so that it names the missing method.
        @test_throws "no `dual_type` method" dual_type(Val(2), LiftedTest_CustomTangent)
        for x in (LiftedTest_FieldV(1.0), LiftedTest_MutableFieldV(1.0))
            @test_throws "needs a `_tangent_internal(" tangent(zero_lifted(Val(1), x), 1)
        end
    end

    @testset "seed factories" begin
        @test zero_dual(Val(2), 7.0) === nd(7.0, 0.0, 0.0)
        for x in (0.0, [1.0, 2.0, 3.0]), lane in 1:2
            @test !iszero(tangent(randn_lifted(Val(2), Xoshiro(42), x), lane))
        end
        # `test_lifted` checks only the types of what the cache-free factories return.
        for x in Any[
            1.5 - 0.5im,
            [1.0, 2.0, 3.0],
            ComplexF64[1.0 + 2.0im, 3.0 - 1.0im],
            (1.0, 2.0f0, [3.0, 4.0]),
            (; a=1.0, c=[3.0, 4.0]),
            LiftedTest_Point(1.0, 2.0),
            LiftedTest_RefF(3.0),
            LiftedTest_FloatInt(1.5),
        ]
            vs = (
                zero_dual(Val(2), x), uninit_dual(Val(2), x), randn_dual(Val(2), sr(1), x)
            )
            @test vs[1] == tangent(zero_lifted(Val(2), x))
            @test all(v -> TestUtils._inner_values_match_primal(x, v), vs)
        end

        @static if VERSION >= v"1.11-rc4"
            for N in (1, 8), removed in 0:2
                x = sizehint!([2.0, 3.0], 20)
                foreach(_ -> popfirst!(x), 1:removed)
                for v in (
                    zero_dual(Val(N), x),
                    uninit_dual(Val(N), x),
                    randn_dual(Val(N), Xoshiro(123), x),
                    tangent(lift(x, ones(length(x)))),
                    # Windows into the block of the backing `Memory`.
                    tangent(zero_lifted(Val(N), (x, x.ref.mem)))[1],
                    tangent(lift((x, x.ref.mem), zero_tangent((x, x.ref.mem))))[1],
                )
                    width = size(v.partials_block, 1)
                    ref = v.partials_block.parent.ref
                    @test length(ref.mem) == width * length(x.ref.mem)
                    @test Core.memoryrefoffset(ref) ==
                        width * (Core.memoryrefoffset(x.ref) - 1) + 1
                    if !isempty(x)
                        tangent_view(v, 1)[1] = 7.0
                        mem = Mooncake._get_lifted_field(
                            Mooncake._get_lifted_field(v, :ref), :mem
                        )
                        @test tangent_view(mem, 1)[Core.memoryrefoffset(x.ref)] == 7.0
                    end
                end
            end
        end

        # A world counter has no V but a `Vector{Any}` of methods has one, which zero
        # derivatives alone cannot tell from `NoDual`.
        w = Base.get_world_counter()
        ym = Base._methods_by_ftype(Tuple{typeof(sin),Float64}, -1, w)
        for N in (1, 2)
            @test tangent(zero_lifted(Val(N), w)) === NoDual()
            @test tangent(zero_lifted(Val(N), ym)) isa Vector{Any}
        end
    end

    @testset "`uninit_dual` on a float array allocates the block only" begin
        # Bespoke: `test_lifted` has no performance half. Per-lane `similar` copies packed
        # into the block would cost `N` extra allocations on every `getfield` off a
        # non-differentiable parent, for content that is garbage by definition.
        x = randn(StableRNG(1), 100)
        uninit_dual(Val(8), x)
        # The block takes `8sizeof(x)` bytes; one more copy of `x` would exceed the limit.
        @test (@allocated uninit_dual(Val(8), x)) < 9sizeof(x)
    end

    @testset "NDualArray accessors + AbstractArray interface" begin
        x = [1.0, 2.0, 3.0]
        a = NDualArray{Float64,2,1,Vector{Float64}}(
            x, (similar(x).=[0.5, -0.5, 1.5], similar(x).=[0.0, 1.0, -1.0])
        )
        @test a isa AbstractArray{NDual{Float64,2},1}
        @test size(a) == (3,) && length(a) == 3
        @test primal(a) === x && tangent(a) == ([0.5, -0.5, 1.5], [0.0, 1.0, -1.0])
        @test a[2] === nd(2.0, -0.5, 1.0)  # lazy getindex
        a[1] = nd(9.0, 7.0, -7.0)          # setindex! writes both channels
        @test x[1] === 9.0 &&
            tangent_view(a, 1)[1] === 7.0 &&
            tangent_view(a, 2)[1] === -7.0
    end

    @testset "a non-differentiable element array's lane matches reverse" begin
        # A pointer has no forward partial, but its reverse tangent carries the address:
        # `Vector{Ptr{Int}}` has reverse tangent `Vector{Ptr{NoTangent}}`, not `NoTangent`s.
        # The element type must come from the primal, not the V. Bespoke: no registered
        # `test_lifted` case holds a pointer-element array, and this also pins the values.
        pv = Ptr{Int}[Ptr{Int}(0), Ptr{Int}(8)]
        @test tangent(zero_lifted(Val(2), pv), 1) == zero_tangent(pv)
        @test typeof(tangent(zero_lifted(Val(2), pv), 1)) === tangent_type(Vector{Ptr{Int}})
    end

    @testset "lane bounds" begin
        values = Any[3, Int[], [1, 2], (), Float64[]]
        @static if VERSION >= v"1.11-rc4"
            push!(values, memoryref(Memory{Float64}([1, 2]), 2), Float64[].ref)
        end
        for p in values, N in (1, 2), k in (0, N + 1)
            @test_throws BoundsError tangent(zero_lifted(Val(N), p), k)
        end
    end

    @testset "type-stability" begin
        # The canonical width-N path is type-stable for IEEEFloat primals.
        @test @inferred(zero_dual(Val(2), 1.0)) isa NDual{Float64,2}
        @test @inferred(zero_lifted(Val(2), 1.0)) isa Lifted{Float64,2,NDual{Float64,2}}
    end

    @testset "basis_lifted!!" begin
        # `basis_lifted!!(zero_lifted(...), slots)` sets lane k hot at the slots[k]-th
        # scalar dimension, in `tangent_dim`/`zero_tangent` order, mutating mutable V in
        # place and rebuilding immutable V.
        bl(x, slots) = basis_lifted!!(zero_lifted(Val(length(slots)), x), slots)

        TestUtils._test_throws(ArgumentError, "own two-argument tangent_dim") do
            Mooncake.tangent_dim(LiftedTest_CustomTangent(1), IdDict{Any,Any}())
        end
        @test tangent(bl(3.0, (1,)), 1) == 1.0
        @test tangent(bl([5.0, 6.0, 7.0], (2,)), 1) == [0.0, 1.0, 0.0]
        @test tangent(bl(1.0 + 2.0im, (2,)), 1) == 0.0 + 1.0im  # imag tangent_dim
        let t = tangent(bl(([1.0, 2.0], 9.0), (3,)), 1)
            @test t[1] == [0.0, 0.0] && t[2] == 1.0  # the scalar is tangent_dim 3
        end

        # A complex array takes two dimensions per element, real then imaginary.
        @test tangent(bl(ComplexF64[1, 2], (2,)), 1) == [1.0im, 0.0im]

        # Headers over one storage share one seed, so they have no basis positions of their
        # own; one object reached twice is one header.
        let a = [1.0, 2.0], b = Any[1.0, 2.0]
            shared = Any[
                (a, reshape(a, 1, 2)),
                (b, vec(reshape(b, 1, 2))),
                Core.svec(a, reshape(a, 1, 2)),
            ]
            @static if VERSION >= v"1.11-rc4"
                h = sizehint!([1.0, 2.0], 8)
                # The empty `y` reaches the `Memory` first; both later headers carry.
                y = empty!([1.0, 2.0])
                ym = y.ref.mem
                push!(shared, (h, h.ref.mem), (y, ym, Base.wrap(Array, ym, 1)))
            end
            @testset "refuse $(typeof(x))" for x in shared
                TestUtils._test_throws(ArgumentError, "different headers") do
                    Mooncake.tangent_dim(x)
                end
                TestUtils._test_throws(ArgumentError, "different headers") do
                    bl(x, (1,))
                end
            end
            @test Mooncake.tangent_dim((a, a, b)) == 4
            @test tangent(bl((a, a), (2,)), 1) == ([0.0, 1.0], [0.0, 1.0])
            # Shared storage without degrees of freedom holds no basis position.
            ai, e = Any[1, 2], Float64[]
            for x in ((ai, reshape(ai, 1, 2), 3.0), (e, reshape(e, 0, 1), 3.0))
                @test Mooncake.tangent_dim(x) == 1
                @test tangent(bl(x, (1,)), 1)[3] == 1.0
            end
            @static if VERSION >= v"1.11-rc4"
                # Only the `Memory` carries a derivative, in either order or reached twice.
                v = sizehint!(Any[2, 3], 4)
                m = v.ref.mem
                m[3] = 1.0
                for (x, d) in
                    (((ym, y), 2), ((y, ym), 2), ((y, ym, ym), 2), ((m, v), 1), ((v, m), 1))
                    @test Mooncake.tangent_dim(x) == d
                end
                @test tangent(bl((y, ym), (2,)), 1)[2] == [0.0, 1.0]
                @test tangent(bl((m, v), (1,)), 1)[1][3] == 1.0
            end
        end

        # Pointer fields carry no basis direction.
        let b = bl((Ptr{Float64}(0), 2.0), (1,))
            @test tangent(b)[1] == Mooncake.uninit_dual(Val(1), Ptr{Float64}(0))
            @test tangent(b)[2].partials[1] == 1.0      # Float64 lane seeded hot
        end
    end

    @static if VERSION < v"1.11-rc4"
        @testset "structural headers with unequal extents" begin
            # Raw-pointer aliases need independent tangents; `test_lifted` only bounds
            # storage counts.
            for T in (Tuple{Float64}, Any)
                a = T[(1.0,), (2.0,), (3.0,), (4.0,)]
                GC.@preserve a begin
                    w = unsafe_wrap(Array, pointer(a), 2)
                    # These reshapes only mark the aliases as shared in Julia 1.10.
                    reshape(a, 2, 2)
                    reshape(w, 1, 2)
                    for x in ((w, a), (a, w))
                        for s in (
                            zero_lifted(Val(1), x),
                            uninit_lifted(Val(1), x),
                            randn_lifted(Val(1), Xoshiro(123), x),
                            lift(x, map(b -> fill((1.0,), size(b)), x)),
                        )
                            v = tangent(s)
                            @test pointer(v[1]) != pointer(v[2])
                            lane = tangent(s, 1)
                            @test pointer(lane[1]) != pointer(lane[2])
                        end
                    end
                end
            end
        end
    end

    @testset "headers over one buffer share element-wise Vs" begin
        b = [[1.0], [2.0]]
        x = (b, reshape(b, 2, 1))
        for v in (tangent(zero_lifted(Val(1), x)), tangent(lift(x, zero_tangent(x))))
            e = zero_dual(Val(1), [5.0])
            v[1][2] = e
            @test v[2][2] === e
        end
    end

    @testset "lift refuses seeds that differ over one storage" begin
        a, b, r, s = [1.0, 2.0, 3.0], [(1.0,), (2.0,)], Ref(1.0), LiftedTest_RefF(1.0)
        e, d = Any[[1.0]], IdDict(:a => 1.0)
        cases = Any[
            (a, reshape(a, 3, 1)) => (ones(3), fill(10.0, 3, 1)),
            (a, a) => (ones(3), fill(10.0, 3)),
            (a, a) => (ones(3), NoTangent()),
            (b, b) => ([(1.0,), (2.0,)], [(1.0,), (3.0,)]),
            (r, r) => (zero_tangent(r), randn_tangent(StableRNG(1), r)),
            (s, s) => (zero_tangent(s), randn_tangent(StableRNG(1), s)),
            (d, d) => (IdDict(:a => 1.0), IdDict(:a => 2.0)),
            # Either order: an element seed of another kind or size never agrees.
            (e, e) => (Any[[1.0]], Any[NoTangent()]),
            (e, e) => (Any[NoTangent()], Any[[1.0]]),
            (e, e) => (Any[[1.0]], Any[[1.0, 2.0]]),
        ]
        @static if VERSION >= v"1.11-rc4"
            # On 1.11 a capacity-hinted `reshape` gives a `Memory` sliced from its owner's.
            h = sizehint!([1.0, 2.0], 100)
            m = reshape(h, 2, 1).ref.mem
            push!(cases, (h, m) => (ones(2), fill!(similar(m), 10.0)))
        end
        @testset "$(typeof(x))" for (x, t) in cases
            @test_throws "conflicting tangents" lift(x, t)
        end
        # A NaN matches itself and signed zeros match, so these seeds agree and share.
        x = (a, reshape(a, 3, 1))
        v = tangent(lift(x, ([NaN, 0.0, 1.0], [NaN; -0.0; 1.0;;])))
        tangent_view(v[1], 1)[3] = 7.0
        @test tangent_view(v[2], 1)[3] == 7.0
        v = tangent(lift((a, a), (NoTangent(), NoTangent())))
        @test v[1] === v[2]
    end

    @testset "lift shares partials across unequal backing capacities" begin
        # The registry supplies canonical seeds; this needs caller-owned capacity slack.
        for reserve_primal in (false, true)
            a, da = [3.0, 4.0], [2.0, 1.0]
            sizehint!(reserve_primal ? a : da, 100)
            ps, ts = (a, reshape(a, 2, 1)), (da, reshape(da, 2, 1))
            @static if VERSION >= v"1.11-rc4"
                # A `Memory` seed must match its primal's length, unlike the arrays' capacities.
                m = ps[2].ref.mem
                ps, ts = (ps..., m), (ts..., copyto!(fill!(similar(m), 0), 1, da, 1, 2))
            end
            v = tangent(lift(ps, ts))
            tangent_view(v[1], 1)[1] *= 2
            @test all(t -> tangent_view(t, 1)[1] == 4.0, v)
        end
        @static if VERSION >= v"1.11-rc4"
            m = Memory{Float64}([1, 2, 3, 4])
            dm = Memory{Float64}([10, 20, 30, 40])
            a = Base.wrap(Array, memoryref(m), (2,))
            da = Base.wrap(Array, memoryref(dm), (2,))
            for (ps, ts) in (((a, m), (da, dm)), ((m, a), (dm, da)))
                vs = tangent(lift(ps, ts))
                @test map(v -> collect(tangent_view(v, 1)), vs) == map(collect, ts)
            end
        end
    end

    @testset "raw pointer aliases have independent forward storage" begin
        buf = [1.0, 2.0, 3.0]
        GC.@preserve buf begin
            a = unsafe_wrap(Array, pointer(buf), 3)
            b = unsafe_wrap(Array, pointer(buf), 3)
            v = tangent(lift((a, b), (ones(3), fill(10.0, 3))))
            @test tangent_view(v[1], 1) == ones(3)
            @test tangent_view(v[2], 1) == fill(10.0, 3)
            z = tangent(zero_lifted(Val(1), (a, b)))
            tangent_view(z[1], 1)[1] = 5.0
            @test tangent_view(z[2], 1)[1] == 0.0
            z = tangent(zero_lifted(Val(1), (b, reshape(b, 3, 1))))
            tangent_view(z[1], 1)[1] = 5.0
            @test tangent_view(z[2], 1)[1] == 5.0
            b32 = unsafe_wrap(Array, Ptr{Float32}(pointer(buf)), 3)
            v = tangent(lift((a, b32), (ones(3), fill(10.0f0, 3))))
            @test tangent_view(v[2], 1) == fill(10.0f0, 3)
        end
    end

    @testset "test_lifted (representation interface)" begin
        # Drive the forward representation contract over the SAME canonical primal table
        # that `test_tangent` / `test_data` use for reverse mode, so the two stay in sync.
        @testset "$(typeof(p))" for (interface_only, p, t...) in
                                    Mooncake.tangent_test_cases()
            # The cache-free seed factories recurse with no visited set, so a
            # self-referential primal overflows the stack there — only the cache-threading
            # path can seed one. Detect the cycle rather than listing the cases, so a new
            # cyclic table entry needs no bookkeeping here.
            test_lifted(Xoshiro(123456), p; cache_free=(!_self_referential(p)))
        end

        # Storage kinds: a union or bottom element type is structural, a concrete float or
        # complex one numeric. A cycle through a tuple, an array of mutable structs, and one
        # array in two positions.
        tuple_cycle = Any[]
        push!(tuple_cycle, (tuple_cycle,))
        aliased, nested, ints, ref = randn(5), [[1.0], [2.0]], [1, 2], Ref(1.0)
        primals = Any[
            Union{}[],
            (Union{}[], 1.0),
            Ref(Union{}[]),
            Ref{Union{}}(),
            Union{Float32,Float64}[2.0f0, 3.0],
            Ref{Union{Float32,Float64}}(2.0),
            Union{Float32,ComplexF64}[2.0f0, 3.0 + 1.0im],
            Ref{Union{Float32,ComplexF64}}(3.0 + 1.0im),
            1.0 + 2.0im,
            ComplexF64[1.0 + 2.0im, -3.0 + 0.5im],
            [TestResources.TypeStableMutableStruct{Float64}(5.0, 3.0)],
            tuple_cycle,
            (aliased, aliased),
            # One object in two places: a float array's lift can also share through its
            # seed, these only through the cache.
            (nested, nested),
            (p=nested, q=nested),
            LiftedTest_TwoArrays(nested, nested),
            (ints, ints),
            (ref, ref),
            # Elements of an abstract type, and non-differentiable ones of a union type.
            LiftedTest_AbsScalar[
                LiftedTest_ConcScalar(1.0, 2.0), LiftedTest_ConcScalar(3.0, 4.0)
            ],
            Union{String,Nothing}["a", nothing],
            Ref(Union{String,Nothing}["a", nothing]),
            Ref(3.0),
            LiftedTest_RefContainer(Ref(2.5)),
            Dict(:a => randn(Xoshiro(1), 2)),
        ]
        @static if VERSION >= v"1.11-rc4"
            mem = Memory{Float64}([1, 2, 3, 4, 5])
            offset = Base.wrap(Array, memoryref(mem, 3), (2,))
            append!(
                primals,
                Any[
                    # Lane reads tie each `Array` and `MemoryRef` to the `Memory`, as reverse
                    # derives them.
                    TestResources.make_array_and_its_buffer(),
                    # `offset` last: the `Memory`'s seed would overwrite a misplaced window.
                    (mem, offset),
                    # A `MemoryRef` adds no degrees of freedom to its `Memory`'s.
                    (mem, memoryref(mem), [3.0, 4.0]),
                    fill!(Memory{Vector{Float64}}(undef, 2), [1.0, 2.0]),
                    ComplexF64[1.0 + 2.0im, 3.0 - 1.0im].ref,
                    Float64[].ref,
                    (memoryref(Memory{Int}(undef, 0)), 1.0),
                    (memoryref(Memory{Union{}}(undef, 0)), 1.0),
                ],
            )
            # On 1.11, a `reshape` of a grown vector holds a slice of its `Memory`.
            for T in (Float64, ComplexF64)
                g = push!(T[1], 2)
                push!(primals, (g, reshape(g, 1, 2)))
            end
        end
        @testset "test_lifted $(typeof(p))" for p in primals
            test_lifted(Xoshiro(123456), p; cache_free=(!_self_referential(p)))
        end

        # Headers over one storage, not in `tangent_test_cases`: reverse checks there fail
        # (1.10's `deepcopy` splits reshapes; `increment!!` dispatches on `Any` elements).
        @testset "test_lifted shared storage $(eltype(a))" for a in (
            [3.0, 4.0], [(3.0,), (4.0,)], Any[(3.0,), (4.0,)], [3, 4]
        )
            p = (a, reshape(a, 1, 2), view(a, 1:1))
            # 1.10's reverse seeds give reshaped headers independent tangents, so the round
            # trip through `lift` cannot hold there.
            @static if VERSION >= v"1.11-rc4"
                test_lifted(Xoshiro(123456), p)
                test_lifted(Xoshiro(123456), (a, vec(reshape(a, 1, 2)), a))
                test_lifted(Xoshiro(123456), (vec(reshape(a, 1, 2)), a))
            end
            for width in (1, 8),
                seed in (
                    zero_lifted(Val(width), p),
                    uninit_lifted(Val(width), p),
                    randn_lifted(Val(width), Xoshiro(123), p),
                )

                @test TestUtils._count_storages(tangent(seed)) == 1
            end
        end

        # Bespoke: `test_lifted` bounds storages, and an emptied header's lane has a storage
        # of its own. No owner `Memory` may share a seed with another or an empty primal.
        @static if VERSION >= v"1.11-rc4"
            a, b = empty!([(1.0,), (2.0,)]), empty!([(3.0,), (4.0,)])
            @testset "emptied header $(length(x))" for x in (
                (a, a.ref.mem, b, b.ref.mem),
                (Memory{Tuple{Float64}}(undef, 0), a, a.ref.mem),
            )
                ẋ = randn_tangent(Xoshiro(123456), x)
                @test TestUtils.has_equal_data(last(unlift(lift(x, ẋ))), ẋ)
            end
        end

        # Type-level widening / sentinel cases the value-drive cannot reach (abstract and
        # `Union` primals). Free-TypeVar `Tuple` phantoms are exercised in `codual.jl`.
        @testset "test_lifted_type $P (N=$N)" for P in (
                Real,
                AbstractVector{Float64},
                Union{Float64,Float32},
                Union{Float64,Int},
                Complex{Float64},
                Vector{Any},
                Ptr{Tuple{Int32,Int32,Float64}},
                Ptr{Ptr{Float64}},
            ),
            N in (1, 2, 3, 8)

            test_lifted_type(P, Val(N))
        end

        # Primals whose `dual_type` widens to an upper bound instead of the exact V — one
        # per `lifted_type` method that can widen (the `Tuple` overload and the generic
        # one). The slot must stay inhabited: `Lifted` is invariant in V, so an exact
        # `Lifted{P,N,Any}` annotation admits no runtime value at all.
        @testset "test_lifted widened V $(typeof(p))" for p in (
            convert(@NamedTuple{x::Any}, (x=3.0,)),
            # Same widening with a NON-differentiable value, whose V is a `NoDual`: the
            # per-lane read must decide from the value, not from the widened `Any`.
            convert(@NamedTuple{x::Any}, (x=nothing,)),
            # An AGGREGATE in the widened field, or in a struct's `Any` field: the child
            # slot must take the value's type, not the declared `Any`, or a struct throws
            # from `fieldtype(Any, ·)` and a tuple takes the per-lane accessor, which the
            # round trip catches as another value.
            convert(@NamedTuple{x::Any}, (x=TestResources.StructFoo(6.0, [1.0, 2.0]),)),
            convert(@NamedTuple{x::Any}, (x=(1.0, 2.0),)),
            LiftedTest_AbstractHeld(LiftedTest_Point(1.0, 2.0)),
            LiftedTest_AbstractHeld((1.0, 2.0)),
        )
            test_lifted(Xoshiro(123456), p)
        end
    end
end
