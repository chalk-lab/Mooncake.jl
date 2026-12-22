# Loaded after nfwd/Nfwd.jl for the NDual carriers. Forward V types encode differentiability,
# wrappers and layout, so frules may need separate methods for shapes one rrule handles.
# When porting a reverse rule, preserve its conventions as well as its formula.

"""
    ImmutableDual{T<:NamedTuple}

Forward representation of an immutable struct `P` under the structural lift. Its
`fields::T` is a `NamedTuple{fieldnames(P)}` whose `i`th entry has type
`V_i = dual_type(Val(N), fieldtype(P, i))`, or `PossiblyUninitTangent{V_i}` where the field
may be uninitialised, as in `tangent_type`.
"""
struct ImmutableDual{T<:NamedTuple}
    fields::T
end

Base.:(==)(x::ImmutableDual, y::ImmutableDual) = x.fields == y.fields

"""
    MutableDual{T<:NamedTuple}

Mutable counterpart to `ImmutableDual`.
"""
mutable struct MutableDual{T<:NamedTuple}
    fields::T
    # Unfilled shell: caches must register it before its fields, which may cycle back to it.
    MutableDual{T}() where {T<:NamedTuple} = new{T}()
    MutableDual{T}(fields) where {T<:NamedTuple} = new{T}(fields)
end
@inline MutableDual(fields::T) where {T<:NamedTuple} = MutableDual{T}(fields)

Base.:(==)(x::MutableDual, y::MutableDual) = x.fields == y.fields

# Type caches keep the source type alive. Its aligned address leaves the tag's low bit
# free to mark a source whose primal and partial layouts match.
struct PointerDual{N}
    lanes::NTuple{N,Ptr{Cvoid}}
    source::UInt
    function PointerDual{N}(lanes::NTuple{N,Ptr{Cvoid}}, ::Type{T}) where {N,T}
        if T !== Union{} && T <: PointerDual
            T === PointerDual{N} && all(p -> p == lanes[1], lanes) || throw(
                ArgumentError(
                    "Pointer metadata must have matching width and one shared buffer."
                ),
            )
        end
        return new{N}(lanes, _pointer_source(T))
    end
    function PointerDual(lanes::NTuple{N,Ptr{Cvoid}}, v::PointerDual{N}) where {N}
        v.source === _pointer_source(PointerDual{N}) &&
            return PointerDual{N}(lanes, PointerDual{N})
        return new{N}(lanes, v.source)
    end
end

@inline function _pointer_source(::Type{T}) where {T}
    T === NoDual ||
        T === Nothing ||
        T === NoTangent ||
        _has_tangent(T) ||
        return _pointer_source(NoTangent)
    source = UInt(ccall(:jl_value_ptr, Ptr{Cvoid}, (Any,), T))
    return source | UInt(isbitstype(T) && T === tangent_type(T) && sizeof(T) > 0)
end

@inline PointerDual(lanes::Tuple{Ptr{T},Vararg{Ptr{T},N}}) where {N,T} = PointerDual{N+1}(
    map(p -> bitcast(Ptr{Cvoid}, p), lanes), T
)
Base.:(==)(x::PointerDual, y::PointerDual) = x.source === y.source && x.lanes == y.lanes

"""
    Lifted{P, N, V}

Forward-mode slot holding a primal of type `P` and its width-`N` forward representation `V`.

- `primal::P`: the user's primal value; a mutable primal is aliased, not copied. Where `rep`
  holds the primal itself (`NDual`, `Complex{<:NDual}`, `NDualArray`, `NDualMemoryRef`),
  the constructor takes it from `rep`, so the two cannot disagree.
- `rep::V`: the forward representation, `dual_type(Val(N), P)`.

The constructor refuses an abstract `P` that is not a subtype of `Type`, a `Ptr` slot whose
`rep` is not a `PointerDual{N}`, and a `V` other than `dual_type(Val(N), P)` (or a subtype
of it, where that is abstract). Abstract `Lifted` types annotate IR slots only; a value is
never one.

Rules dispatch on `Lifted{P, N}` and read a slot with `primal`, `tangent` and, for lane `k`,
`tangent(slot, k)`. They build outputs with `Lifted{P, N}(primal, rep)`, which infers `V`;
given a type `X` as its primal, it sets `P` to `Type{X}`, whatever `P` the caller wrote.

Width `N == 1` is ordinary forward mode; `N >= 2` is chunked forward mode. A
`MistyClosure`'s forward value keeps its captures in an internal `Lifted` slot, the one
exception to unnested representations.
"""
struct Lifted{P,N,V}
    primal::P
    rep::V
    # Inner, so every construction path takes the checks and `_slot_primal`.
    function Lifted{P,N,V}(primal, rep) where {P,N,V}
        # Concrete `P` fixes the layout: a `PiNode` reinterprets a `Lifted{Real}` slot as
        # `Lifted{Float64}` without converting it. `Type{X}` and `DataType` are both boxed.
        isconcretetype(P) ||
            P <: Type ||
            throw(
                ArgumentError("A `Lifted` slot's primal type must be concrete; got `$P`.")
            )
        P <: Ptr &&
            !(rep isa PointerDual{N}) &&
            throw(
                ArgumentError(
                    "Pointer lanes must have width $N and one source element type."
                ),
            )
        # The same reinterpretation misreads a noncanonical `V`.
        Vexp = dual_type(Val(N), P)
        (isconcretetype(Vexp) ? V === Vexp : V <: Vexp) ||
            _throw_noncanonical_v(P, N, V, Vexp)
        return new{P,N,V}(_slot_primal(primal, rep), rep)
    end
end

# A constant's V is built once, so a field or element read from it can hold another value,
# other storage or another type; `nothing` tells the read site to rebuild over the current
# primal.
@inline function _read_lifted(::Val{N}, p::P, v) where {N,P}
    # A stale pointer V is safe: dereferencing rules refuse a constant's `NoDual`-source V.
    p isa Ptr &&
        return v isa Union{PointerDual{N},NTuple{N,Ptr}} ? Lifted{P,N}(p, v) : nothing
    v isa dual_type(Val(N), P) || return nothing
    if p isa Union{_STRUCTURAL_CONTAINERS...}
        size(p) == size(v) || return nothing
    end
    return Lifted{P,N}(p, v)
end
# A scalar keeps its partials; its inner value must equal the current primal.
@inline function _read_lifted(::Val{N}, p::P, v::NDual{T,N}) where {N,P,T}
    P === T || return nothing
    return Lifted{T,N}(p, NDual{T,N}(p, v.partials))
end
@inline function _read_lifted(::Val{N}, p::P, v::Complex{NDual{T,N}}) where {N,P,T}
    P === Complex{T} || return nothing
    return Lifted{P,N}(
        p,
        Complex(
            NDual{T,N}(real(p), real(v).partials), NDual{T,N}(imag(p), imag(v).partials)
        ),
    )
end
@inline function _read_lifted(::Val{N}, p::P, v::NDualArray) where {N,P}
    getfield(v, :primal) === p || return nothing
    return Lifted{P,N}(p, v)
end
@static if VERSION >= v"1.11-rc4"
    @inline function _read_lifted(::Val{N}, p::P, v::NDualMemoryRef) where {N,P}
        getfield(v, :primal) === p || return nothing
        return Lifted{P,N}(p, v)
    end
end
# Whole-tuple consumers need current scalar primals inside immutable representations.
@inline function _read_lifted(
    ::Val{N}, p::P, v::Union{Tuple,NamedTuple}
) where {N,P<:Union{Tuple,NamedTuple}}
    return _read_refreshed(Val(N), p, v)
end
@inline _read_lifted(::Val{N}, p::P, v::ImmutableDual) where {N,P} = _read_refreshed(
    Val(N), p, v
)
@inline function _read_refreshed(::Val{N}, p::P, v) where {N,P}
    v isa dual_type(Val(N), P) || return nothing
    _leaves_current(Val(N), p, v) && return Lifted{P,N}(p, v)
    r = if v isa ImmutableDual
        fields = @inline _refresh_bounded_fields(Val(N), p, getfield(v, :fields), Val(true))
        fields === nothing ? nothing : ImmutableDual(fields)
    else
        @inline _refresh_bounded_fields(Val(N), p, v, Val(false))
    end
    r === nothing && return nothing
    return Lifted{P,N}(p, r)
end
# Rebuilding boxes each abstract-typed leaf, so the check returns only a `Bool` per leaf.
# Out-of-line leaf checks keep wide tuples and structs cheap to compile.
@generated function _leaves_current(w::Val, p, v)
    fields = v <: ImmutableDual ? :(getfield(v, :fields)) : :v
    F = v <: ImmutableDual ? fieldtype(v, :fields) : v
    checks = map(1:fieldcount(F)) do i
        quote
            f = getfield($fields, $i)
            f isa PossiblyUninitTangent && !isdefined(p, $i) ||
                _leaf_current(w, getfield(p, $i), f) ||
                return false
        end
    end
    return Expr(:block, checks..., :(return true))
end
# An uninitialised tangent for a field the primal now defines is stale.
@noinline function _leaf_current(w, p, f::PossiblyUninitTangent)
    return is_init(f) && _leaf_current(w, p, val(f))
end
@noinline function _leaf_current(w, p, f)
    h = _read_lifted(w, p, f)
    return h !== nothing && tangent(h) === f
end
@inline function _refresh_leaf(w, p, v, ::Val{false})
    h = _read_lifted(w, p, v)
    return h === nothing ? nothing : tangent(h)
end
@inline function _refresh_leaf(w, p, v, ::Val{true})
    if v isa PossiblyUninitTangent
        is_init(v) || return nothing
        h = _read_lifted(w, p, val(v))
        h === nothing && return nothing
        t = tangent(h)
        return t === val(v) ? v : typeof(v)(t)
    end
    return _refresh_leaf(w, p, v, Val(false))
end

# Bound tuple specialization while retaining canonical extraction and assembly.
const _REFRESH_GROUP_SIZE = 16
@noinline @generated function _refresh_group(w, p::Tuple, v::Tuple)
    body = Expr(:block)
    result = [gensym(:r) for _ in 1:fieldcount(v)]
    for (i, r) in enumerate(result)
        push!(
            body.args,
            :($r = _refresh_leaf(w, getfield(p, $i), getfield(v, $i), Val(false))),
        )
        push!(body.args, :($r === nothing && return nothing))
    end
    push!(body.args, :(return ($(result...),)))
    return body
end

# Preserve declared field types: inferring them from values narrows `Any`.
@inline @generated function _refresh_bounded_fields(
    w::Val, p, fields::V, ::Val{wrapped}
) where {V,wrapped}
    body = Expr(:block)
    result = Any[]
    # Optional-field groups box on return; reuse unchanged wrappers individually.
    optional = wrapped && any(T -> T <: PossiblyUninitTangent, fieldtypes(V))
    group_size = optional ? 1 : (wrapped ? 4 : _REFRESH_GROUP_SIZE)
    for start in 1:group_size:fieldcount(V)
        inds = start:min(start + group_size - 1, fieldcount(V))
        group = gensym(:group)
        keys = V <: NamedTuple ? map(i -> QuoteNode(fieldname(V, i)), inds) : inds
        vs = [:(getfield(fields, $i)) for i in inds]
        ps = [:(getfield(p, $key)) for key in keys]
        if optional
            call = :(_refresh_leaf(w, $(only(ps)), $(only(vs)), Val(true)))
            call = :(@noinline $call)
            v = only(vs)
            key = only(keys)
            call = :(
                if $v isa PossiblyUninitTangent && !isdefined(p, $key)
                    $v
                else
                    $call
                end
            )
        else
            call = :(_refresh_group(w, ($(ps...),), ($(vs...),)))
        end
        push!(body.args, :($group = $call))
        push!(body.args, :($group === nothing && return nothing))
        if optional
            push!(result, group)
        else
            append!(result, [:(getfield($group, $i)) for i in 1:length(inds)])
        end
    end
    push!(body.args, :(return V(($(result...),))))
    return body
end
# The rebuild takes the slot, not the loaded `p`, and returns boxed: a rooted argument or an
# unboxed `Lifted` return would put a GC frame on every read's fast path.
@inline function _read_lifted(::Val{N}, p::P, v, x::Lifted, key, rest...) where {N,P}
    isbitstype(typeof(primal(x))) && return Lifted{P,N}(p, v)
    out = _read_lifted(Val(N), p, v)
    out === nothing || return out
    return _rebuild_lifted!(Val(N), x, key, rest...)::lifted_type(Val(N), P)
end
# The rebuilt V is stored over the stale one, so the next read is an identity check again.
@noinline function _rebuild_lifted!(::Val{N}, x::Lifted, key, rest...) where {N}
    out = zero_lifted(Val(N), _read_key(primal(x), key, rest...))
    _store_v!(tangent(x), key, tangent(out))
    return Base.inferencebarrier(out)
end
@inline _read_key(parent, name, rest...) = getfield(parent, name, rest...)
@inline _read_key(parent::Array, inds::Tuple) = parent[inds...]
@inline _read_key(parent::IdDict, key) = parent[key]
# Immutable parents retain stale V, so replaced storage is rebuilt on every read.
@inline _store_v!(parent, key, v) = nothing
@inline function _store_v!(parent::MutableDual, key::Union{Symbol,Int}, v)
    name = key isa Int ? fieldname(typeof(getfield(parent, :fields)), key) : key
    return _setfield_tangent!(parent, name, v)
end
@inline _store_v!(parent::Array, inds::Tuple, v) = (parent[inds...]=v; nothing)
@inline _store_v!(parent::IdDict, key, v) = (parent[key]=v; nothing)
@static if VERSION >= v"1.11-rc4"
    @inline function _read_key(parent::MemoryRef, (ordering, boundscheck)::Tuple)
        return memoryrefget(parent, ordering, boundscheck)
    end
    @inline function _store_v!(parent::MemoryRef, (ordering, boundscheck)::Tuple, v)
        memoryrefset!(parent, v, ordering, boundscheck)
        return nothing
    end
end

@noinline function _throw_noncanonical_v(P, N, V, Vexp)
    throw(
        ArgumentError(
            "A `Lifted{$P, $N}` slot must carry `dual_type(Val($N), $P) === $Vexp`; " *
            "got `$V`.",
        ),
    )
end

# A forward value that holds the primal names it; take the slot's primal from there, so an
# inner `NDual`'s value cannot disagree with the slot's primal.
@unstable @inline _slot_primal(primal, rep) = primal
@inline _slot_primal(::Any, rep::NDual) = rep.value
@inline _slot_primal(::Any, rep::Complex{<:NDual}) = Complex(
    real(rep).value, imag(rep).value
)
@inline _slot_primal(::Any, rep::NDualArray) = getfield(rep, :primal)
@static if VERSION >= v"1.11-rc4"
    @inline _slot_primal(::Any, rep::NDualMemoryRef) = getfield(rep, :primal)
end

"""
    NoDual

Forward-mode sentinel for "this slot has no derivative". Used as the
`V` of `Lifted{P, N, V}` and as the return of `dual_type(Val(N), P)` for
primal types without a meaningful tangent space (integers, booleans,
symbols, modules, types, …).

Parallels reverse-mode's `NoTangent` but lives in the forward-mode V
layer so the dual_type return shape is self-documenting. The two are
intentionally distinct types so a code path's mode (forward vs reverse)
is visible from its argument types.
"""
struct NoDual end

@inline function Lifted{P,N}(primal::P, rep::V) where {P,N,V}
    return Lifted{P,N,V}(primal, rep)
end

@inline function Lifted{P,N}(p::P, lanes::Tuple{Ptr{T},Vararg{Ptr{T}}}) where {P<:Ptr,N,T}
    return Lifted{P,N}(p, PointerDual(lanes))
end
@inline function Lifted{P,N}(p::P, ::NoDual) where {P<:Ptr,N}
    return Lifted{P,N}(p, PointerDual{N}(ntuple(_ -> Ptr{Cvoid}(C_NULL), Val(N)), NoDual))
end

# Sharpen `P` for a `Type{X}` primal: type-constructor rules dispatch on the type slot, and
# `Lifted` is invariant, so a wide `Lifted{DataType,N}` slot would miss them. `P_wide` is what the
# caller type-applied and is ignored.
@inline function Lifted{P_wide,N}(primal::Type{P_sharp}, rep::V) where {P_wide,P_sharp,N,V}
    # A phantom `TypeVar` leaves `P_sharp` unbound, as in the `CoDual(::Type{P})` constructor.
    return Lifted{(@isdefined(P_sharp) ? Type{P_sharp} : typeof(primal)),N,V}(primal, rep)
end

# Accessors — mirror the `CoDual` API.
primal(d::Lifted) = d.primal
tangent(d::Lifted) = d.rep

# Extract the primal condition from a transformed branch.
_primal(x::Lifted) = primal(x)

extract(d::Lifted) = (primal(d), tangent(d))
Base.copy(x::Lifted{P,N}) where {P,N} = Lifted{P,N}(copy(primal(x)), copy(tangent(x)))
# `copy` of an `NDualArray` would build an `Array` of duals; rebuild it over the new primal.
function Base.copy(x::Lifted{P,N,<:NDualArray{T,N,D}}) where {P,N,T,D}
    y = copy(primal(x))
    return Lifted{P,N}(y, NDualArray{T,N,D,P}(y, copy(Nfwd._covered_block(tangent(x)))))
end

_copy(d::Lifted) = d

function Base.:(==)(a::Lifted, b::Lifted)
    return primal(a) == primal(b) && tangent(a) == tangent(b)
end

# Whole-array accessors — O(1) by aliasing.
@inline primal(a::NDualArray) = a.primal
@inline tangent(a::NDualArray) = Nfwd._lane_views(a)

"""
    tangent(slot::Lifted{P,N}, k::Integer)

Materialise lane `k` as a reverse-mode tangent of `primal(slot)`.

Require `1 <= k <= N`. Use `tangent_view` for writable numeric array lanes.
"""
@inline function tangent(x::Lifted{P,N}, lane::Integer) where {P,N}
    1 <= lane <= N || throw(BoundsError(x, lane))
    p = primal(x)
    v = tangent(x)
    # `NoDual` need not mean `NoTangent` (CUDA's `DataRef`), so rebuild from `p`.
    if v isa NoDual
        dual_type(Val(N), typeof(p)) === NoDual ||
            _throw_noncanonical_nodual(Val(N), typeof(p))
        return uninit_tangent(p)
    end
    # Dispatch on `typeof(v)`: a canonical `V` may be abstract (`Any` for `@NamedTuple{a}`).
    t = _lane_tangent(Lifted{P,N,typeof(v)}(p, v), lane)
    t isa _NoLaneReader && throw(MethodError(tangent, (x, lane)))
    return t
end
# Returned, not thrown, so `tangent` reports the caller's slot rather than the retyped one.
struct _NoLaneReader end
_lane_tangent(::Lifted, ::Integer) = _NoLaneReader()
@inline function _lane_tangent(
    x::Lifted{P,N,NDual{T,N}}, lane::Integer
) where {P,T<:IEEEFloat,N}
    return tangent(x).partials[lane]
end
@inline function _lane_tangent(x::Lifted{P,N,<:NDualArray}, lane::Integer) where {P,N}
    v = tangent(x)
    return copyto!(similar(getfield(v, :primal)), tangent_view(v, lane))
end
@inline function Nfwd.tangent_view(x::Lifted{P,N,<:NDualArray}, lane::Integer) where {P,N}
    return Nfwd.tangent_view(tangent(x), lane)
end
# A `Ref` is a mutable struct, so its reverse tangent is a
# `MutableTangent{@NamedTuple{x::PossiblyUninitTangent{P}}}`, NOT a bare scalar.
@inline function _lane_tangent(
    x::Lifted{<:Base.RefValue{P},N,<:NDualRef}, lane::Integer
) where {P<:FloatOrComplex,N}
    return _materialise_lane(x, lane)
end
# `NDualMemoryRef` / `MemoryRef` / `Core.memoryref` are 1.11+; gate to avoid an
# `UndefVarError` at precompile on 1.10.
@static if VERSION >= v"1.11-rc4"
    @inline function _lane_tangent(
        x::Lifted{P,N,<:NDualMemoryRef}, lane::Integer
    ) where {P,N}
        # A copy into a same-length `Memory` at the same offset. Block column `j` pairs with
        # slot `o - c + j`; slots the block does not cover stay zero.
        v = tangent(x)
        p = getfield(v, :primal)
        block = Nfwd._reconstruct_block(v)
        c = getfield(v, :col)
        o = Core.memoryrefoffset(p)
        T = eltype(block)
        mem = fill!(Memory{T}(undef, length(p.mem)), zero(T))
        @inbounds for j in 1:size(block, 2)
            s = o - c + j
            1 <= s <= length(mem) && (mem[s] = block[lane, j])
        end
        return _memoryref_at(mem, o)
    end
    # `Core.memoryref(mem, offset)` is out-of-bounds for an empty `mem` (length 0); the 1-arg
    # `Core.memoryref(mem)` gives the canonical empty ref. Empty `Memory` is a valid primal
    # (empty arrays/vectors), so re-build a `MemoryRef` V through this guard.
    @inline _memoryref_at(mem, offset) =
        length(mem) == 0 ? Core.memoryref(mem) : Core.memoryref(mem, offset)
    # Element-wise `MemoryRef` V: project the lane through the `.mem`, then re-`memoryref`.
    @inline function _lane_tangent(
        x::Lifted{P,N,V}, lane::Integer
    ) where {P<:MemoryRef,N,V<:MemoryRef}
        return _materialise_lane(x, lane)
    end
end
@inline function _lane_tangent(
    x::Lifted{P,N,Complex{NDual{R,N}}}, lane::Integer
) where {P,R<:IEEEFloat,N}
    v = tangent(x)
    return Complex(real(v).partials[lane], imag(v).partials[lane])
end
@noinline function _throw_noncanonical_nodual(::Val{N}, ::Type{P}) where {N,P}
    throw(
        ArgumentError(
            "a slot over the primal `$P` carries the forward value `NoDual`, but its " *
            "canonical forward value is `$(dual_type(Val(N), P))` and its reverse " *
            "tangent `$(tangent_type(P))`. `NoDual` is valid only where `dual_type` " *
            "declares it.",
        ),
    )
end
# Rebuild the container shape even when its elements have no forward partials.
@inline function _lane_tangent(
    x::Lifted{P,N,<:AbstractArray{NoDual}}, lane::Integer
) where {P,N}
    return uninit_tangent(primal(x))
end
# Element-wise container V: the same-shape array of each element's lane, mirroring reverse
# `tangent_type(Array{T}) === Array{tangent_type(T)}`; undefined slots stay undefined.
@inline function _lane_tangent(x::Lifted{P,N,V}, lane::Integer) where {P,N,V<:AbstractArray}
    return _materialise_lane(x, lane)
end
@inline function _lane_tangent(
    x::Lifted{P,N,PointerDual{N}}, lane::Integer
) where {P<:Ptr,N}
    return bitcast(tangent_type(P), tangent(x).lanes[lane])
end
@inline function _lane_tangent(x::Lifted{P,N,<:ImmutableDual}, lane::Integer) where {P,N}
    return _materialise_lane(x, lane)
end
@inline function _lane_tangent(x::Lifted{P,N,<:MutableDual}, lane::Integer) where {P,N}
    return _materialise_lane(x, lane)
end
@inline function _lane_tangent(x::Lifted{P,N,<:Tuple}, lane::Integer) where {P<:Tuple,N}
    return _materialise_lane(x, lane)
end
# One tangent per lane: `dual_type` gives this to a fieldless `P` such as `BFloat16`. A
# tuple of `N` such leaves has the same V type, so a tuple `P` is read element-wise.
@inline function _lane_tangent(x::Lifted{P,N,NTuple{N,P}}, lane::Integer) where {P,N}
    P <: Tuple && return _materialise_lane(x, lane)
    return tangent(x)[lane]
end
@inline function _lane_tangent(
    x::Lifted{<:NamedTuple,N,<:NamedTuple}, lane::Integer
) where {N}
    return _materialise_lane(x, lane)
end

"""
    unlift(x::Lifted{P,1})

Return `(primal(x), tangent(x, 1))` for a width-one slot.

Throw an `ArgumentError` for other widths; use [`tangent`](@ref) to read their lanes.
"""
@inline unlift(x::Lifted{P,1}) where {P} = (primal(x), tangent(x, 1))
@noinline function unlift(x::Lifted{P,N,V}) where {P,N,V}
    throw(
        ArgumentError(
            "unlift only supports width-1 Lifted slots; got Lifted{$P, $N, $V}. " *
            "Use `tangent(x, lane)` for per-lane access at width > 1.",
        ),
    )
end

# Read a child's V as a rule does, so a stale one reads as zero over the current primal.
# A malformed rule's wrong-typed element reads as zero too; `test_rule` catches it.
@inline function _lane_child(::Val{N}, p, v) where {N}
    x = _read_lifted(Val(N), p, v)
    return x === nothing ? zero_lifted(Val(N), p) : x
end

@inline _materialise_lane(x::Lifted, lane::Integer) = _materialise_lane(
    x, lane, IdDict{Any,Any}()
)

# Materialise reverse tangent_type(P), never a writable view. Register mutable shells
# before recursion so cycles terminate and aliased children share one reverse tangent.
# Only leaf Vs may fall back to the lane accessor. Diagnose unsupported aggregates here
# instead of passing a wrong-shaped tangent to reverse arithmetic.
@inline function _materialise_lane(x::Lifted{P,N}, lane::Integer, cache::IdDict) where {P,N}
    t = tangent(x, lane)
    t isa tangent_type(P) || _throw_not_a_leaf_v(P, t)
    return _register_leaf(primal(x), t, cache)
end
# Registering a fresh leaf keeps two aliased leaves under one slot on one reverse tangent.
# `t` is built first so the cache hit can be asserted to its concrete type.
@inline function _register_leaf(p, t, cache::IdDict)
    ismutable(p) || return t
    haskey(cache, p) && return cache[p]::typeof(t)
    cache[p] = t
    return t
end
@noinline function _throw_not_a_leaf_v(::Type{P}, t) where {P}
    throw(
        ArgumentError(
            "there is no method materialising a reverse tangent from the forward value " *
            "of `$P`, so it fell back to the lane accessor, which gave a `$(typeof(t))` " *
            "where the reverse tangent is `$(tangent_type(P))`. That fallback is right " *
            "only for a leaf; an aggregate needs its own `_materialise_lane` " *
            "rebuilding a reverse tangent from its components.",
        ),
    )
end
function _materialise_lane(
    x::Lifted{P,N,<:MutableDual}, lane::Integer, cache::IdDict
) where {P,N}
    p = primal(x)
    haskey(cache, p) && return cache[p]
    Tt = tangent_type(P)
    shell = Tt()
    cache[p] = shell
    nt = tangent(x).fields
    field_tangents = map(keys(nt)) do name
        return _materialise_field_lane(Val(N), P, p, name, getfield(nt, name), lane, cache)
    end
    # Coerce into the declared reverse backing `tangent_type(P)` (an abstract field is
    # stored widened, e.g. `a::Any`, matching reverse mode).
    shell.fields = fieldtype(Tt, :fields)(field_tangents)
    return shell
end
function _materialise_lane(
    x::Lifted{P,N,<:ImmutableDual}, lane::Integer, cache::IdDict
) where {P,N}
    nt = tangent(x).fields
    p = primal(x)
    field_tangents = map(keys(nt)) do name
        return _materialise_field_lane(Val(N), P, p, name, getfield(nt, name), lane, cache)
    end
    return Tangent(fieldtype(tangent_type(P), :fields)(field_tangents))
end
# Restrict element-wise materialisation to tuple primals. Child slots take the held
# value's type, as at `_materialise_field_lane`.
function _materialise_lane(
    x::Lifted{P,N,<:Tuple}, lane::Integer, cache::IdDict
) where {P<:Tuple,N}
    p = primal(x)
    v = tangent(x)
    return ntuple(length(v)) do i
        pe = p[i]
        return _materialise_lane(_lane_child(Val(N), pe, v[i]), lane, cache)
    end
end
function _materialise_lane(
    x::Lifted{P,N,<:NamedTuple}, lane::Integer, cache::IdDict
) where {P,N}
    p = primal(x)
    v = tangent(x)
    names = keys(v)
    return NamedTuple{names}(
        map(names) do name
            pf = getfield(p, name)
            return _materialise_lane(
                _lane_child(Val(N), pf, getfield(v, name)), lane, cache
            )
        end,
    )
end
# A block-backed array IS a leaf: it cannot reference back into itself, so it needs no
# shell. It does need registering, being storage two aliased positions must share.
function _materialise_lane(
    x::Lifted{P,N,<:NDualArray}, lane::Integer, cache::IdDict
) where {P,N}
    _register_leaf(primal(x), tangent(x, lane), cache)
end
@static if VERSION >= v"1.11-rc4"
    # ... except that reverse derives an `Array`'s tangent from its `Memory`'s, and a 1.11
    # `reshape`'s slice `Memory` from its owner's, so headers over one owner share its lane.
    function _materialise_lane(
        x::Lifted{P,N,<:NDualArray}, lane::Integer, cache::IdDict
    ) where {P<:Union{Array,Memory},N}
        p = primal(x)
        haskey(cache, p) && return cache[p]::tangent_type(P)
        _is_growing(p) && return similar(p)
        E = eltype(P)
        mem = _storage_id(p isa Array ? getfield(p, :ref).mem : p)::Memory{E}
        p === mem && return _register_leaf(p, tangent(x, lane), cache)
        buf = getfield(getfield(getfield(tangent(x), :partials_block), :parent), :ref).mem
        # Only a `_window_block` into the owner's `N`-scaled block has one to tie.
        len = N * length(mem)
        length(buf) == len || return _register_leaf(p, tangent(x, lane), cache)
        block = Nfwd.PartialsBlock{E,2}(
            Base.wrap(Array, memoryref(buf), (len,))::Vector{E}, (N, length(mem))
        )
        memv = NDualArray{E,N,1,Memory{E}}(mem, block)
        tmem = _materialise_lane(Lifted{Memory{E},N}(mem, memv), lane, cache)
        t = _structural_dual_shell(p, tmem)::tangent_type(P)
        cache[p] = t
        return t
    end

    # The `MemoryRef` half: read through its `Memory` when the block spans it all.
    function _materialise_lane(
        x::Lifted{P,N,<:NDualMemoryRef}, lane::Integer, cache::IdDict
    ) where {P<:MemoryRef,N}
        p = primal(x)
        v = tangent(x)
        off = Core.memoryrefoffset(p)
        (getfield(v, :ncols) == length(p.mem) && getfield(v, :col) == off) ||
            return tangent(x, lane)
        memv = NDualArray{eltype(P),N,1,typeof(p.mem)}(p.mem, Nfwd._reconstruct_block(v))
        mem = _materialise_lane(Lifted{typeof(p.mem),N}(p.mem, memv), lane, cache)
        return _memoryref_at(mem, off)
    end
end
@static if VERSION >= v"1.11-rc4"
    # Thread the cache, so the ref's `Memory` shares a lane with other headers over it.
    function _materialise_lane(
        x::Lifted{P,N,V}, lane::Integer, cache::IdDict
    ) where {P<:MemoryRef,N,V<:MemoryRef}
        p = primal(x)
        mem = _materialise_lane(Lifted{typeof(p.mem),N}(p.mem, tangent(x).mem), lane, cache)
        return _memoryref_at(mem, Core.memoryrefoffset(p))
    end
end
# All-`NoDual` arrays too: registering each header as a leaf splits a `reshape` that reverse
# and cached `lift` give one storage.
function _materialise_lane(
    x::Lifted{P,N,V}, lane::Integer, cache::IdDict
) where {P,N,V<:AbstractArray}
    return _materialise_lane_elementwise(x, lane, cache)
end
function _materialise_lane_elementwise(
    x::Lifted{P,N}, lane::Integer, cache::IdDict
) where {P,N}
    p = primal(x)
    if p isa Union{_STRUCTURAL_CONTAINERS...}
        # Share storage between headers, as the lift and seed caches do.
        key = _structural_key(p)
        key, first = _extent_key(p, key, cache)
        if first !== nothing
            first isa tangent_type(P) && _same_window(first, p) && return first
            hkey = _header_key(p, key)
            haskey(cache, hkey) && return cache[hkey]::tangent_type(P)
            t = _shared_lane(p, first, tangent_type(eltype(P)))::tangent_type(P)
            cache[hkey] = t
        else
            t = _new_lane(p, tangent_type(eltype(P)))::tangent_type(P)
            cache[key] = t
        end
    else
        haskey(cache, p) && return cache[p]
        t = similar(p, tangent_type(eltype(P)))
        cache[p] = t
    end
    # Elements without a tangent need no walk: `t` already holds them, and walking would
    # register every `String` or `Symbol` element in `cache`.
    tangent_type(eltype(P)) === NoTangent && return t
    _is_growing(p) && return t
    # Use the concrete `typeof(pe)`: an abstract `eltype(P)` has no fields to lift.
    _map_if_assigned!(
        (pe, ve) -> _materialise_lane(_lane_child(Val(N), pe, ve), lane, cache),
        t,
        p,
        tangent(x),
    )
    return t
end
# `Ref{P<:FloatOrComplex}` (V `NDualRef`): build the `MutableTangent` reverse mode gives it
# (a `Ref` is a mutable struct, registered in the alias cache before returning). Its `:x`
# field is non-always-init, so reverse wraps it in `PossiblyUninitTangent`.
function _materialise_lane(
    x::Lifted{<:Base.RefValue{P},N,<:NDualRef}, lane::Integer, cache::IdDict
) where {P<:FloatOrComplex,N}
    p = primal(x)
    haskey(cache, p) && return cache[p]
    Tt = tangent_type(typeof(p))
    shell = Tt()
    cache[p] = shell
    Ft = fieldtype(fieldtype(Tt, :fields), :x)
    part = tangent(x).partials[][lane]
    shell.fields = fieldtype(Tt, :fields)((Ft <: PossiblyUninitTangent ? Ft(part) : part,))
    return shell
end
# Undefined primal fields produce uninitialised reverse PUTs. Child slots use the held
# value's concrete type: a declared Any would break struct lookup or treat a tuple as lanes.
# Rt remains the declared reverse backing type, which admits the concrete result.
@inline _materialise_field_lane(
    ::Val{N}, ::Type{P}, p, name, vfield, lane, cache::IdDict
) where {N,P} =
    let pf = getfield(p, name)
        _materialise_lane(_lane_child(Val(N), pf, vfield), lane, cache)
    end
@inline function _materialise_field_lane(
    ::Val{N}, ::Type{P}, p, name, vfield::PossiblyUninitTangent, lane, cache::IdDict
) where {N,P}
    Rt = tangent_type(fieldtype(P, name))
    (is_init(vfield) && isdefined(p, name)) || return PossiblyUninitTangent{Rt}()
    pf = getfield(p, name)
    return PossiblyUninitTangent{Rt}(
        _materialise_lane(_lane_child(Val(N), pf, val(vfield)), lane, cache)
    )
end

# Workaround, drop once neither 1.10 nor 1.11 is supported: a fourth method applicable to
# `String` stops their inference expanding `Tangent` into heap-corrupting `_new_(String)`.
_add_to_primal_internal(::MaybeCache, x::String, ::NoDual, ::Bool) = x

# `NDualMemoryRef` (and its constructor) lives in `src/nfwd/Nfwd.jl`.
# Mooncake-namespace method extensions follow.

@static if VERSION >= v"1.11-rc4"
    @inline primal(a::NDualMemoryRef) = a.primal
    # Bulk/interface access reconstructs the shared (N, ncols) block from its backing ref.
    @inline tangent(a::NDualMemoryRef) = Nfwd._reconstruct_block(a)
end

struct NumericStorage end
struct StructuralStorage end

# Split numeric storage requires a concrete element type; unions (including bottom)
# use structural storage so each runtime element keeps its own forward representation.
@foldable @inline function _storage_kind(::Type{T}) where {T}
    return isconcretetype(T) && T <: FloatOrComplex ? NumericStorage() : StructuralStorage()
end

"""
    dual_type(::Val{N}, ::Type{P}) -> Type

Return the canonical `N`-width forward-mode value type for a primal of
type `P`. This is the type of the inner `V` carried by a
`Lifted{P, N, V}` slot.

Shapes:

- `NDual{P,N}` for a float `P`; `Complex{NDual{R,N}}` for a complex float `Complex{R}`;
- for a concrete float or complex element type: `NDualArray` for an `Array` (and `Memory` on
  1.11+), whose primal aliases user storage and whose partials are a slot-local
  `(N, size...)` block; `NDualMemoryRef` for a `MemoryRef`; `NDualRef` for a `Base.RefValue`;
- element-wise for other `Array`, `Memory` and `MemoryRef` types, tuples and named tuples;
- `PointerDual{N}` for a `Ptr`;
- `ImmutableDual`/`MutableDual` over the per-field `NamedTuple` for other structs, with
  `PossiblyUninitTangent` around a field that may be uninitialised;
- `NTuple{N,tangent_type(P)}`, one tangent per lane, for a fieldless `P` whose tangent is not
  `NoTangent`, such as `Core.BFloat16`, which has no `NDual`;
- `NoDual` for a concrete `P` whose tangent is `NoTangent`.

A non-concrete `P` gives an upper bound, often `Any`.
"""
@foldable @inline function dual_type(::Val{N}, ::Type{P}) where {N,P<:IEEEFloat}
    return isconcretetype(P) ? NDual{P,N} : Any
end
# Each member mirrors a `tangent_type` method returning `NoTangent`. Other `Integer` subtypes
# can hold differentiable fields, so they take the structural method.
const NoDualPrimal = Union{
    Bool,
    Base.BitInteger,
    BigInt,
    Char,
    Symbol,
    Nothing,
    Type,
    TypeVar,
    Module,
    Expr,
    Cstring,
    Cwstring,
}
@foldable @inline dual_type(::Val{N}, ::Type{<:NoDualPrimal}) where {N} = NoDual
# Bottom type, mirroring `tangent_type(Union{}) === Union{}` and
# `lifted_type(Val(N), Union{}) === Union{}` (e.g. a Bottom-typed IR node after a
# guaranteed-throw call). Without this, `dual_type(Val(N), Union{})` MethodErrors.
@foldable @inline dual_type(::Val{N}, ::Type{Union{}}) where {N} = Union{}
@foldable @inline function dual_type(::Val{N}, ::Type{Complex{R}}) where {N,R<:IEEEFloat}
    return Complex{NDual{R,N}}
end
@foldable @inline function dual_type(w::Val, ::Type{Array{T,D}}) where {T,D}
    return _dual_type(_storage_kind(T), w, Array{T,D})
end
@foldable @inline function _dual_type(
    ::NumericStorage, w::Val, ::Type{Array{T,D}}
) where {T,D}
    return Nfwd._ndual_array_V(Array{T,D}, w)
end
@foldable @inline function _dual_type(
    ::StructuralStorage, w::Val, ::Type{Array{T,D}}
) where {T,D}
    return Array{dual_type(w, T),D}
end
@foldable @inline function dual_type(w::Val, ::Type{Base.RefValue{P}}) where {P}
    return _dual_type(_storage_kind(P), w, Base.RefValue{P})
end
@foldable @inline function _dual_type(
    ::NumericStorage, ::Val{N}, ::Type{Base.RefValue{P}}
) where {N,P}
    return NDualRef{P,N}
end
@foldable @inline function dual_type(::Val{N}, ::Type{P}) where {N,P<:Tuple}
    # A phantom free-TypeVar `Tuple` leaves `P` unbound.
    @isdefined(P) || return Any
    # First, so a non-concrete but non-differentiable tuple collapses as in reverse.
    tangent_type(P) === NoTangent && return NoDual
    # A union of tuples has no single element list; `fieldcount` reports one member's.
    Base.unwrap_unionall(P) isa Union && return Any
    # A `Vararg` tuple has no finite element list.
    Base.isvatuple(P) && return Any
    V = _dual_tuple_v(Val(N), P)
    # A non-concrete tuple can have wholly non-differentiable concretisations, which collapse to
    # `NoDual`, so its V must admit `NoDual` too, as `tangent_type` does. A concrete one cannot.
    isconcretetype(P) && return V
    return Tuple{Vararg{NoDual,fieldcount(P)}} <: V ? Union{V,NoDual} : V
end
# Element-wise tuple V without the collapse gate. Generated, as `tangent_type(::Type{<:Tuple})` is:
# head/tail recursion overflows inference on long tuples, which can SIGSEGV (julia#17109).
@foldable @generated function _dual_tuple_v(::Val{N}, ::Type{P}) where {N,P<:Tuple}
    Vs = map(i -> :(dual_type(Val(N), fieldtype(P, $i))), 1:fieldcount(P))
    return :(Tuple{$(Vs...)})
end
@foldable @inline function dual_type(
    ::Val{N}, ::Type{NamedTuple{names,T}}
) where {N,names,T<:Tuple}
    # Non-differentiable NamedTuples collapse to NoDual, matching reverse.
    tangent_type(NamedTuple{names,T}) === NoTangent && return NoDual
    # As in `tangent_type`: `Any` unless `DT` is concrete, which an abstract field prevents.
    DT = dual_type(Val(N), T)
    return isconcretetype(DT) ? NamedTuple{names,DT} : Any
end
@foldable @inline dual_type(::Val{N}, ::Type{Ptr{T}}) where {N,T} = PointerDual{N}
# MemoryRef canonical V (Julia 1.11+); `NDualMemoryRef` is defined in `src/nfwd/Nfwd.jl`.
# Memory itself is `<: AbstractArray{T, 1}` on 1.11+ — its canonical V is
# an NDualArray over `Memory{T}`: `Memory{T} → NDualArray{T, N, 1, Memory{T}}`.
@static if VERSION >= v"1.11-rc4"
    for C in (:Memory, :MemoryRef)
        @eval @foldable @inline function dual_type(w::Val, ::Type{$C{T}}) where {T}
            return _dual_type(_storage_kind(T), w, $C{T})
        end
        @eval @foldable @inline function _dual_type(
            ::StructuralStorage, w::Val, ::Type{$C{T}}
        ) where {T}
            return $C{dual_type(w, T)}
        end
    end
    @foldable @inline function _dual_type(
        ::NumericStorage, w::Val, ::Type{Memory{T}}
    ) where {T}
        return Nfwd._ndual_array_V(Memory{T}, w)
    end
    @foldable @inline function _dual_type(
        ::NumericStorage, ::Val{N}, ::Type{MemoryRef{T}}
    ) where {N,T}
        return NDualMemoryRef{T,N,Memory{T}}
    end
end

# Structural fallback: abstract P widens to Any; non-differentiable P gives NoDual.
@foldable @inline dual_type(w::Val, P::Type) = _dual_type(StructuralStorage(), w, P)
@foldable @generated function _dual_type(
    ::StructuralStorage, ::Val{N}, ::Type{P}
) where {N,P}
    isconcretetype(P) || return Any
    # Resolve extension-overloadable tangent_type in the returned expression at the call
    # world. Only the world-independent structural skeleton belongs in the generator.
    if fieldcount(P) == 0
        return :(tangent_type($P) === NoTangent ? NoDual : NTuple{$N,tangent_type($P)})
    end
    field_names = fieldnames(P)
    n_fields = fieldcount(P)
    inits = always_initialised(P)
    # Non-always-initialised fields are wrapped in `PossiblyUninitTangent`,
    # exactly as reverse-mode `tangent_type`, so the two stay coherent (e.g. a
    # lazily-built field like `LazyDerivedRule.rule`).
    field_dual_exprs = map(1:n_fields) do i
        base = :(dual_type(Val($N), $(fieldtype(P, i))))
        inits[i] ? base : :(PossiblyUninitTangent{$base})
    end
    inner_nt_type = :(NamedTuple{$field_names,Tuple{$(field_dual_exprs...)}})
    wrapper = ismutabletype(P) ? :MutableDual : :ImmutableDual
    # Only a structural reverse tangent has a structural lift. Deferred, so a later extension
    # overload takes effect.
    Tt = ismutabletype(P) ? :MutableTangent : :Tangent
    msg =
        "`$P` has a custom reverse tangent type but no `dual_type` method, and the structural " *
        "forward lift applies only where the reverse tangent is a `$Tt`. Define " *
        "`dual_type(::Val{N}, ::Type{$P})` together with its seed factories and `lift`."
    return :(
        if tangent_type($P) === NoTangent
            NoDual
        elseif tangent_type($P) <: $Tt
            $wrapper{$inner_nt_type}
        else
            error($msg)
        end
    )
end

# Metatype kinds are concrete, but their runtime slots are `Lifted{Type{X}}`, which a bounded
# slot cannot hold.
@inline _is_metatype_kind(@nospecialize(T)) =
    T === DataType || T === UnionAll || T === Union || T === Core.TypeofBottom

# A widened `dual_type` is an upper bound, and `Lifted` is invariant in `V`, so the slot must
# leave `V` free rather than claim `Lifted{P,N,Any}`.
@inline function _concrete_lifted_type(::Val{N}, ::Type{P}) where {N,P}
    V = dual_type(Val(N), P)
    return isconcretetype(V) ? Lifted{P,N,V} : (Lifted{P,N,W} where {W})
end

@foldable @inline lifted_type(::Val{N}, ::Type{Union{}}) where {N} = Union{}
# An abstract tuple `P` widens to a UnionAll slot, since `Lifted` is invariant in `P`. `@foldable`
# keeps folding under coverage and exempts the `@isdefined(P)` guard from DispatchDoctor.
@foldable @inline function lifted_type(::Val{N}, ::Type{P}) where {N,P<:Tuple}
    @isdefined(P) || return Lifted  # phantom free-TypeVar Tuple — broad `Lifted` slot, as the generic `lifted_type` guard below
    return if isconcretetype(P)
        _concrete_lifted_type(Val(N), P)
    else
        (Lifted{T,N,V} where {T<:P,V})
    end
end
# True when every member of `U` is non-differentiable (`tangent_type === NoTangent`), so
# `lifted_type` can split `U` into its members' slots.
function _all_nodual_union_members(@nospecialize(U))
    if U isa Union
        _all_nodual_union_members(U.a) && _all_nodual_union_members(U.b)
    else
        (U === Union{} || tangent_type(U) === NoTangent)
    end
end

# @foldable preserves folding under coverage and exempts the phantom-P guard from
# DispatchDoctor's unconditional static-parameter reads, as in the Tuple overload.
"""
    lifted_type(::Val{N}, ::Type{P}) -> Type

Return the slot type for a primal of type `P` at width `N`.

When `P` and `dual_type(Val(N), P)` are both concrete, this is
`Lifted{P, N, dual_type(Val(N), P)}`, except for the metatype kinds `DataType`, `UnionAll`,
`Union` and `Core.TypeofBottom`, whose runtime slots are `Lifted{Type{X}}`. `Type{X}` gives its
exact slot, and a union of non-differentiable non-tuple types the union of its members' slots.
Any other `P` except `Union{}` gives a `UnionAll` that leaves the unknown parameters free, since
`Lifted` is invariant in `P` and `V`.
"""
@foldable @inline function lifted_type(::Val{N}, ::Type{P}) where {N,P}
    # A phantom `TypeVar` leaves `P` unbound.
    @isdefined(P) || return Lifted
    # A union of non-differentiable members splits into its members' slots, which do not box;
    # any other union keeps the UnionAll, since splitting it trips an OpaqueClosure assertion.
    P isa Union &&
        _all_nodual_union_members(P) &&
        return Union{lifted_type(Val(N), P.a),lifted_type(Val(N), P.b)}
    return if isconcretetype(P) && !_is_metatype_kind(P)
        _concrete_lifted_type(Val(N), P)
    elseif P <: Type
        # A bounded slot trips an OpaqueClosure return assertion on the sharpened `Lifted{Type{X}}`.
        Lifted{T,N,V} where {T,V}
    else
        (Lifted{T,N,V} where {T<:P,V})
    end
end
# `Type{X}` has one inhabitant, so its concrete slot is exact; the generic method would widen it
# (`isconcretetype(Type{X})` is false) and box it.
@foldable @inline function lifted_type(::Val{N}, ::Type{Type{X}}) where {N,X}
    return Lifted{Type{X},N,dual_type(Val(N), Type{X})}
end

let doc = """
        zero_dual(Val(N), x)
        uninit_dual(Val(N), x)
        randn_dual(Val(N), rng, x)

    Return the width-`N` representation `dual_type(Val(N), typeof(x))` of `x`, with zero,
    unspecified or `randn(rng)` partials in fresh storage. No cache is threaded, so parts of
    `x` that alias get separate partials, and a self-referential `x` is unsupported; use
    [`zero_lifted`](@ref) and its siblings for those. A type with its own `dual_type` need
    not extend these: they call its `_zero_dual_internal`, `_uninit_dual_internal` or
    `_randn_dual_internal` method with a fresh cache.
    """
    for f in (:zero_dual, :uninit_dual)
        @eval @doc $doc $f(::Val, x)
    end
    @eval @doc $doc randn_dual(::Val, ::AbstractRNG, x)
end

@inline function zero_dual(::Val{N}, x::T) where {N,T<:IEEEFloat}
    return NDual{T,N}(x, ntuple(_ -> zero(T), Val(N)))
end

# Array and dict lifts index the seed by the primal's indices or keys; check it on entry.
@inline _check_seed_size(x, dx) = Nfwd._check_seed_axes(x, (dx,))
@inline _check_seed_size(::Base.RefValue, ::MutableTangent) = nothing
for C in (Array, Base.RefValue)
    D = C === Array ? Array : MutableTangent
    @eval @inline function lift(x::$C, dx::$D)
        _check_seed_size(x, dx)
        return _lift(_storage_kind(eltype(x)), x, dx)
    end
    @eval @inline function lift(x::$C{T}, dx::$D, c::Union{Nothing,IdDict}) where {T}
        _check_seed_size(x, dx)
        return _lift(_storage_kind(T), x, dx, c)
    end
end
@inline lift(x::P, dx::MutableTangent, c::Union{Nothing,IdDict}) where {P} = _lift(
    StructuralStorage(), x, dx, c
)
@static if VERSION >= v"1.11-rc4"
    # A seed ref's `[]` is at its own offset, so it must sit at the primal's.
    @inline function _check_seed_size(x::MemoryRef, dx::MemoryRef)
        _check_seed_size(x.mem, dx.mem)
        Core.memoryrefoffset(dx) == Core.memoryrefoffset(x) && return nothing
        throw(
            DimensionMismatch(
                "a seed ref at offset $(Core.memoryrefoffset(dx)) cannot carry the " *
                "partials of a primal ref at offset $(Core.memoryrefoffset(x))",
            ),
        )
    end
    for C in (Memory, MemoryRef)
        @eval @inline function lift(x::$C, dx::$C)
            _check_seed_size(x, dx)
            return _lift(_storage_kind(eltype(x)), x, dx)
        end
        @eval @inline function lift(x::$C, dx::$C, c::Union{Nothing,IdDict})
            _check_seed_size(x, dx)
            return _lift(_storage_kind(eltype(x)), x, dx, c)
        end
        @eval @inline _lift(k::StructuralStorage, x::$C, dx::$C) = _lift(k, x, dx, nothing)
    end
end
@inline _lift(k::StructuralStorage, x::Array, dx::Array) = _lift(k, x, dx, nothing)
@inline _lift(k, x::Base.RefValue, dx::MutableTangent) = _lift(k, x, dx, nothing)

"""
    lift(x, ẋ)

Return a width-1 [`Lifted`](@ref) slot for `x` whose direction is `ẋ`, a reverse-mode
tangent of `x` (`NoTangent()` is a zero direction). The primal aliases `x`; the partials
copy `ẋ`.

One cache spans the call, so within `x` one object reached twice, or two headers over one
buffer, share partials. Throws a `DimensionMismatch` if an array seed's size, or a
`MemoryRef` seed's offset, differs from its primal's, and an `ArgumentError` if seeds
reaching one storage differ.
"""
function lift end
# Width-N basis seeds are built with `basis_lifted!!` and `Lifted{P,N}`.
@inline lift(x::T, ẋ::T) where {T<:IEEEFloat} = Lifted{T,1}(x, NDual{T,1}(x, (ẋ,)))
lift(x::FloatOrComplex, ẋ::FloatOrComplex) = _throw_tangent_leaf_type_error(x, ẋ)
@noinline function _throw_tangent_leaf_type_error(x, ẋ)
    throw(
        ArgumentError(
            "Tangent leaf type $(typeof(ẋ)) must match primal leaf type $(typeof(x))"
        ),
    )
end
@inline function _lift(
    ::NumericStorage, x::A, ẋ::A
) where {E<:FloatOrComplex,D,A<:Array{E,D}}
    return Lifted{A,1}(x, NDualArray{E,1,D,A}(x, (ẋ,)))
end
@inline function lift(x::Complex{R}, ẋ::Complex{R}) where {R<:IEEEFloat}
    re = NDual{R,1}(real(x), (real(ẋ),))
    im_ = NDual{R,1}(imag(x), (imag(ẋ),))
    return Lifted{Complex{R},1}(x, Complex{NDual{R,1}}(re, im_))
end
# `NoTangent` for a differentiable primal (a ChainRules result, say) is a zero derivative.
@inline lift(x, ::NoTangent) = zero_lifted(Val(1), x)
# Through a cache, a zero direction must still share storage with other visits to `x`.
@inline function lift(x, ẋ::NoTangent, c::IdDict)
    t = zero_tangent(x)
    return t isa NoTangent ? lift(x, ẋ) : lift(x, t, c)
end
@inline lift(x::Ptr, ::NoTangent, ::IdDict) = lift(x, NoTangent())
@inline lift(x::Ptr, ẋ::Ptr) = Lifted{typeof(x),1}(x, (ẋ,))
@static if VERSION >= v"1.11-rc4"
    # The seed is copied into a fresh block, as for `Array`. The eltype bound must match the
    # `Memory` lift's, or a ref falls through to the element-wise lift.
    @inline function _lift(
        ::NumericStorage, x::MemoryRef{T}, ẋ::MemoryRef{T}
    ) where {T<:FloatOrComplex}
        len = length(ẋ.mem)
        block = PartialsBlock{T,2}(undef, 1, len)
        copyto!(getfield(block, :parent), 1, ẋ.mem, 1, len)
        return Lifted{MemoryRef{T},1}(
            x, NDualMemoryRef{T,1,Memory{T}}(x, block, Core.memoryrefoffset(x))
        )
    end
    # The cache-threading form, which `_lift_backing` calls: aliased primals share one V.
    @inline function _lift(
        ::NumericStorage, x::MemoryRef{T}, ẋ::MemoryRef{T}, c::Union{Nothing,IdDict}
    ) where {T<:FloatOrComplex}
        c isa IdDict || return lift(x, ẋ)
        # Window the backing `Memory`'s V, which a ref shares storage with; lifting it first
        # also checks the seed against any earlier one for that storage.
        memv = tangent(lift(x.mem, ẋ.mem, c))
        haskey(c, x) && return c[x]::Lifted{MemoryRef{T},1}
        lifted = Lifted{MemoryRef{T},1}(
            x,
            NDualMemoryRef{T,1,Memory{T}}(
                x, getfield(memv, :partials_block), Core.memoryrefoffset(x)
            ),
        )
        c[x] = lifted
        return lifted
    end
    # `Memory{T}` (T<:IEEEFloat / Complex{<:IEEEFloat}) lifts to the NDualArray,
    # mirroring the `Array` overloads above; reached when a reverse rule's `Memory`
    # field is lifted under forward-over-reverse, or a Memory primal is seeded.
    @inline function _lift(
        ::NumericStorage, x::A, ẋ::A
    ) where {E<:FloatOrComplex,A<:Memory{E}}
        return Lifted{A,1}(x, NDualArray{E,1,1,A}(x, (ẋ,)))
    end
    @inline function _lift(
        ::NumericStorage, x::A, ẋ::A, c::Union{Nothing,IdDict}
    ) where {E<:FloatOrComplex,A<:Memory{E}}
        c isa IdDict || return lift(x, ẋ)
        owner = _storage_id(x)
        _check_seed!(c, owner, _storage_offset(x), ẋ)
        haskey(c, x) && return c[x]::lifted_type(Val(1), A)
        key = (owner, Val(:lift_storage))
        haskey(c, key) ||
            (c[key] = Lifted{typeof(owner),1}(owner, zero_dual(Val(1), owner)))
        block = Nfwd._window_block(
            getfield(tangent(c[key]::Lifted{typeof(owner),1}), :partials_block),
            Val(1),
            _storage_offset(x),
            (1, length(x)),
        )
        v = NDualArray{E,1,1,A}(x, block)
        # Backing capacities may differ; unused owner slots keep their zero seed.
        copyto!(tangent_view(v, 1), ẋ)
        lifted = Lifted{A,1}(x, v)
        c[x] = lifted
        return lifted
    end
    # General element-wise `MemoryRef` lift (non-float / nested / `Any` / `NoTangent`
    # element): lift the `.mem` via the Memory lift, then `memoryref` at the
    # offset. Numeric storage uses the `NDualMemoryRef` methods above.
    @inline function _lift(
        ::StructuralStorage, x::MemoryRef, ẋ::MemoryRef, c::Union{Nothing,IdDict}
    )
        mem_v = tangent(lift(x.mem, ẋ.mem, c))
        ref_v = _memoryref_at(mem_v, Core.memoryrefoffset(x))
        return Lifted{typeof(x),1,typeof(ref_v)}(x, ref_v)
    end
end
# Thread one aliasing cache through aggregate lifts, so aliased leaves share one V.
# Leaf/passthrough overloads may ignore the cache.
@inline lift(x, ẋ, ::Union{Nothing,IdDict}) = lift(x, ẋ)

# Coerce into the declared backing NamedTuple so abstract fields keep the canonical V.
# Guard possibly-uninitialised fields before reading the primal or reverse PUT.
@generated function _lift_backing(x, nt, ::Type{Backing}, c) where {Backing}
    names = Backing.parameters[1]
    Vfs = Backing.parameters[2].parameters
    exprs = map(enumerate(names)) do (i, name)
        Vf = Vfs[i]
        qn = QuoteNode(name)
        if Vf <: PossiblyUninitTangent
            return :(
                if isdefined(x, $qn)
                    $Vf(tangent(lift(getfield(x, $qn), val(getfield(nt, $qn)), c)))
                else
                    $Vf()
                end
            )
        else
            return :(tangent(lift(getfield(x, $qn), getfield(nt, $qn), c)))
        end
    end
    return :(Backing(($(exprs...),)))
end
# `Ref{P<:FloatOrComplex}` (V `NDualRef`): build the parallel partials buffer from the reverse
# tangent's scalar (its `:x` field is non-always-init, hence `PossiblyUninitTangent`-wrapped).
@inline function _lift(
    ::NumericStorage, x::Base.RefValue{P}, ẋ::MutableTangent, c::Union{Nothing,IdDict}
) where {P<:FloatOrComplex}
    # Register storage-owning leaves so repeated Refs share partials. Build here because
    # the two-argument entry delegates to this method with nothing.
    c isa IdDict &&
        (_check_seed!(c, x, 0, ẋ); haskey(c, x)) &&
        return c[x]::Lifted{Base.RefValue{P},1}
    lifted = Lifted{Base.RefValue{P},1}(
        x, NDualRef{P,1}(Base.RefValue{NTuple{1,P}}((val(ẋ.fields.x),)))
    )
    c isa IdDict && (c[x] = lifted)
    return lifted
end
@inline lift(x::P, ẋ::Tangent) where {P} = lift(x, ẋ, nothing)
@inline function lift(x::P, ẋ::Tangent, c::Union{Nothing,IdDict}) where {P}
    backing = fieldtype(dual_type(Val(1), P), 1)
    # One cache per top-level lift, so children aliased across fields share one V.
    d = c === nothing ? IdDict() : c
    return Lifted{P,1}(x, ImmutableDual(_lift_backing(x, ẋ.fields, backing, d)))
end
@inline lift(x::P, ẋ::MutableTangent) where {P} = lift(x, ẋ, nothing)
@inline function _lift(
    ::StructuralStorage, x::P, ẋ::MutableTangent, c::Union{Nothing,IdDict}
) where {P}
    backing = fieldtype(dual_type(Val(1), P), 1)
    LT = Lifted{P,1,MutableDual{backing}}
    # Register the shell before its fields, so a cycle back to `x` finds it.
    d = c === nothing ? IdDict() : c
    _check_seed!(d, x, 0, ẋ)
    haskey(d, x) && return d[x]::LT
    lifted = LT(x, MutableDual{backing}())
    d[x] = lifted
    lifted.rep.fields = _lift_backing(x, ẋ.fields, backing, d)
    return lifted
end
# Reached only for defined fields.
@inline lift(x, ẋ::PossiblyUninitTangent) = lift(x, val(ẋ))
@inline lift(x, ẋ::PossiblyUninitTangent, c::Union{Nothing,IdDict}) = lift(x, val(ẋ), c)
# Each lift copies into a fresh block, so aliased primals share one V only through the cache.
@inline function _lift(
    ::NumericStorage, x::A, ẋ::A, c::Union{Nothing,IdDict}
) where {E<:FloatOrComplex,D,A<:Array{E,D}}
    c isa IdDict || return lift(x, ẋ)
    # 1.10 has no backing `Memory`; its headers over one buffer have one length.
    sk = @static if VERSION >= v"1.11-rc4"
        _storage_id(getfield(x, :ref).mem)
    else
        (_storage_id(x), length(x))
    end
    _check_seed!(c, sk, _storage_offset(x), ẋ)
    haskey(c, x) && return c[x]::lifted_type(Val(1), A)
    # Share one owner block, then copy the caller's seed into the array window.
    lifted = @static if VERSION >= v"1.11-rc4"
        mem = sk
        # Reserving the owner's block does not mean its full seed has been copied.
        key = (mem, Val(:lift_storage))
        haskey(c, key) || (c[key] = Lifted{typeof(mem),1}(mem, zero_dual(Val(1), mem)))
        memv = tangent(c[key]::Lifted{typeof(mem),1})
        v = _derived_array_dual(Val(1), x, memv)
        copyto!(tangent_view(v, 1), ẋ)
        Lifted{A,1}(x, v)
    else
        # 1.10 has no backing `Memory` to window, so share through a STORAGE key and a block over
        # the cached block's parent — the same device the 1.10 seed path uses. Keyed separately
        # from the object key below, which cannot see that `a` and `reshape(a)` are one buffer.
        if haskey(c, sk)
            cached = tangent(c[sk]::Lifted)
            Lifted{A,1}(
                x,
                NDualArray{E,1,D,A}(
                    x, _share_block(getfield(cached, :partials_block), (1, size(x)...))
                ),
            )
        else
            owned = lift(x, ẋ)
            c[sk] = owned
            owned
        end
    end
    c[x] = lifted
    return lifted
end

# Seeds lifted into one storage so far, by offset and length in it. A later seed must agree
# with each where they overlap; a window never seeded before may hold anything. A repeat of
# a recorded seed, or of its window, adds nothing, so the cost stays linear in visits.
function _check_seed!(c::IdDict, key, off::Int, ẋ)
    T = Tuple{Int,Int,Any}
    seeds = get!(Vector{T}, c, (key, Val(:lift_seeds)))::Vector{T}
    n = ẋ isa AbstractArray ? length(ẋ) : 0
    any(((o, _, s),) -> o == off && s === ẋ, seeds) && return nothing
    if !isempty(seeds)
        seen = IdDict{Any,Nothing}()
        all(((o, _, s),) -> _seeds_agree(o, s, off, ẋ, seen), seeds) ||
            _throw_conflicting_seeds()
    end
    any(((o, m, _),) -> o == off && m == n, seeds) || push!(seeds, (off, n, ẋ))
    return nothing
end
function _seeds_agree(o::Int, a::AbstractArray, n::Int, b::AbstractArray, seen)
    return all(max(o, n):(min(o + length(a), n + length(b)) - 1)) do p
        i, j = p - o + 1, p - n + 1
        !(isassigned(a, i) && isassigned(b, j)) || _seed_eq(a[i], b[j], seen)
    end
end
_seeds_agree(::Int, a, ::Int, b, seen) = _seed_eq(a, b, seen)
# Exact, except that a NaN matches itself and signed zeros match: one seed never conflicts
# with an equal one.
_seed_eq(a::Number, b::Number, _) = isequal(a, b) || a == b
function _seed_eq(a::T, b::T, seen) where {T<:Union{Tuple,NamedTuple}}
    return all(map((x, y) -> _seed_eq(x, y, seen), a, b))
end
_seed_eq(a::Tangent, b::Tangent, seen) = _seed_eq(a.fields, b.fields, seen)
function _seed_eq(a::PossiblyUninitTangent, b::PossiblyUninitTangent, seen)
    return is_init(a) == is_init(b) && (!is_init(a) || _seed_eq(val(a), val(b), seen))
end
# Pairs already under comparison agree, so cyclic seeds terminate.
function _seed_eq(a::T, b::T, seen) where {T<:Union{MutableTangent,AbstractArray}}
    (a === b || haskey(seen, (a, b))) && return true
    seen[(a, b)] = nothing
    a isa MutableTangent && return _seed_eq(a.fields, b.fields, seen)
    return axes(a) == axes(b) && _seeds_agree(0, a, 0, b, seen)
end
@static if VERSION >= v"1.11-rc4"
    function _seed_eq(a::MemoryRef, b::MemoryRef, seen)
        Core.memoryrefoffset(a) == Core.memoryrefoffset(b) || return false
        return _seed_eq(a.mem, b.mem, seen)
    end
end
_seed_eq(a, b, _) = a === b || isequal(a, b) || a == b
@noinline _throw_conflicting_seeds() = throw(
    ArgumentError(
        "`lift` was given conflicting tangents for one storage, reached twice through " *
        "one object or through two headers over one buffer. Supply tangents that agree " *
        "wherever primals share storage.",
    ),
)

# One storage identity for primals and tangents: an `Array` and its backing `Memory` are
# distinct objects over one buffer, as are reshaped arrays.
@inline _storage_id(@nospecialize(x)) = x
@inline _storage_offset(@nospecialize(x)) = 0
@static if VERSION >= v"1.11-rc4"
    @inline function _storage_id(x::Array)
        owner = _storage_id(getfield(x, :ref).mem)
        # Only a zero-length owner cannot be shared: `empty!` can retain nonempty storage.
        return isempty(owner) ? x : owner
    end
    @inline function _storage_id(x::Memory)
        @static if VERSION < v"1.12-"
            owner = ccall(:jl_genericmemory_owner, Any, (Any,), x)
            return owner isa typeof(x) ? owner : x
        else
            return x
        end
    end
    @inline _storage_offset(x::Array) =
        _storage_offset(getfield(x, :ref).mem) + Core.memoryrefoffset(getfield(x, :ref)) - 1
    @inline function _storage_offset(x::Memory)
        iszero(Base.elsize(x)) && return 1
        return Int(UInt(pointer(x)) - UInt(pointer(_storage_id(x)))) ÷ Base.elsize(x) + 1
    end
    # A `Memory` header over a window of its owner (1.11 `reshape`) gets the same window of
    # the owner's tangent, which keeps ownership even for boxed elements.
    @inline function _tangent_memory_window(x::Memory, t::Memory{T}) where {T}
        msg =
            "Julia 1.11 cannot share derivative storage with part of a larger array " *
            "whose elements are a Union (for example, a reshape of a Vector that has " *
            "grown). Reshape a copy instead, or use Julia 1.12 or later."
        Base.isbitsunion(T) && length(x) != length(t) && throw(ArgumentError(msg))
        ref = memoryref(t, _storage_offset(x))
        return ccall(
            :jl_genericmemory_slice,
            Memory{T},
            (Any, Ptr{Cvoid}, Int),
            t,
            ref.ptr_or_offset,
            length(x),
        )
    end
else
    # `reshape` stores its root owner in the header (`how == 3`); `unsafe_wrap` stores none.
    @inline function _storage_id(x::Array)
        p = pointer_from_objref(x)
        flags = GC.@preserve x unsafe_load(Ptr{UInt16}(p + _JL_ARRAY_T_FLAGS_OFFSET))
        flags & 0x3 == 0x3 || return x
        offset = 4 * sizeof(Int) + 8 + sizeof(Int) * max(0, ndims(x) - 2)
        return GC.@preserve x unsafe_pointer_to_objref(
            unsafe_load(Ptr{Ptr{Cvoid}}(p + offset))
        )
    end
end

const _STRUCTURAL_CONTAINERS = @static if VERSION >= v"1.11-rc4"
    (Array, Memory)
else
    (Array,)
end

# Derived array growth branches on primal capacity and moves refs by primal offsets.
# Its element-wise V must therefore mirror the backing storage, not just size(x).
@inline _structural_dual_shell(x, ::Type{T}) where {T} = similar(x, T)
@static if VERSION >= v"1.11-rc4"
    @inline function _structural_dual_shell(x::Array{P,D}, ::Type{T}) where {P,D,T}
        ref = getfield(x, :ref)
        mem = Memory{T}(undef, length(ref.mem))
        return Base.wrap(Array, construct_ref(ref, mem), size(x))::Array{T,D}
    end
end

# Headers over one storage (`reshape`, an `Array` beside its `Memory`) must share one
# representation, or a write through one leaves the other's partials stale. Caches therefore
# key a structural container on its storage, holding the first header's representation there;
# any other header is built over that representation's storage and registered under itself.
@inline _same_window(v, x) = size(v) == size(x) && _storage_offset(v) == _storage_offset(x)
# Return the storage key and its cache entry (or `nothing`).
@inline function _extent_key(x, key, cache)
    cache isa NoCache && return key, nothing
    return haskey(cache, key) ? (key, cache[key]) : (key, nothing)
end
@static if VERSION >= v"1.11-rc4"
    @inline function _structural_key(x::Array{T}) where {T}
        mem = getfield(x, :ref).mem
        owner = _storage_id(mem)
        return isempty(owner) ? x : _structural_key(mem)
    end
    @inline function _structural_key(x::Memory)
        isempty(x) && return x
        @static if VERSION < v"1.12-"
            # Small owned Memory stores its data inline; it cannot have another owner.
            inline_data = GC.@preserve x pointer(x) == pointer_from_objref(x) + 16
            inline_data && return x
        end
        return _storage_id(x)::typeof(x)
    end
    # Caches hold `Any`; asserting the representation keeps the dispatch on it static.
    @inline function _owner_memory(first, ::Type{T}) where {T}
        m = (first isa Memory ? first : getfield(getfield(first, :ref), :mem))::Memory{T}
        return _storage_id(m)::Memory{T}
    end
    # An owner `Memory` keys the first header's representation, so its own goes under
    # `(key,)`, not a tangent `Memory`: `Memory{T}(undef, 0)` is one shared object.
    @inline _header_key(x, key) = x === key ? (key isa Array ? key : (key,)) : x
    # `x`'s representation over `m`, the representation of its owning storage. A backing as
    # long as the owner covers all of it, so `m` itself serves.
    @inline function _structural_dual_shell(x::Array{P,D}, m::Memory{T}) where {P,D,T}
        ref = getfield(x, :ref)
        w = length(ref.mem) == length(m) ? m : _tangent_memory_window(ref.mem, m)
        return Base.wrap(Array, construct_ref(ref, w), size(x))::Array{T,D}
    end
    @inline _structural_dual_shell(x::Memory, m::Memory) =
        length(x) == length(m) ? m : _tangent_memory_window(x, m)
    @inline _new_shared_shell(x, ::Type{T}, key) where {T} = _structural_dual_shell(
        x, Memory{T}(undef, length(key))
    )
    @inline _shared_shell(x, first, ::Type{T}) where {T} = _structural_dual_shell(
        x, _owner_memory(first, T)
    )
    # A lane allocates only up to the end of its header's window, not the owner's capacity,
    # but at the header's offset, which locates later headers. One reaching past that end
    # gets storage of its own. An empty `Array`'s ref still needs a slot past offset 1.
    @inline _lane_end(p::Array) =
        _storage_offset(p) + max(length(p), _storage_offset(p) > 1) - 1
    @inline _lane_end(p::Memory) = _storage_offset(p) + length(p) - 1
    @inline function _lane_over(p::Array, m)
        @static if VERSION < v"1.12-"
            # Guard 1.11 Base.wrap union slices of non-vectors over longer Memory.
            if ndims(p) != 1 && length(p) != length(m)
                return Base.wrap(
                    Array, _tangent_memory_window(getfield(p, :ref).mem, m), size(p)
                )
            end
        end
        return Base.wrap(Array, _memoryref_at(m, _storage_offset(p)), size(p))
    end
    @inline _lane_over(p::Memory, m) = _structural_dual_shell(p, m)
    @inline _new_lane(p, ::Type{T}) where {T} = _lane_over(
        p, Memory{T}(undef, _lane_end(p))
    )
    @inline function _shared_lane(p, first, ::Type{T}) where {T}
        m = _owner_memory(first, T)
        _lane_end(p) <= length(m) || return _new_lane(p, T)
        return _lane_over(p, m)
    end
else
    const _JL_ARRAY_T_FLAGS_OFFSET = 2 * sizeof(Int)
    const _JL_ARRAY_T_FLAGS_ISSHARED = UInt16(0x4000)
    # A shared header keys on its owner, wrapped so the key never equals a header.
    @inline function _structural_key(x::Array)
        flags = GC.@preserve x unsafe_load(
            Ptr{UInt16}(pointer_from_objref(x) + _JL_ARRAY_T_FLAGS_OFFSET)
        )
        return iszero(flags & _JL_ARRAY_T_FLAGS_ISSHARED) ? x : (_storage_id(x),)
    end
    @inline _header_key(x, key) = x === key ? key : x
    @inline function _new_shared_shell(x::Array{P,D}, ::Type{T}, key) where {P,D,T}
        key === x && return _structural_dual_shell(x, T)
        # A shared V must not own its buffer: Julia 1.10 cannot resize a shared owner.
        owner = Vector{T}(undef, length(x))
        return ccall(
            :jl_reshape_array, Array{T,D}, (Any, Any, Any), Array{T,D}, owner, size(x)
        )
    end
    # `reshape`'s `Array` case: the first header's unknown rank would make `reshape` dispatch
    # at runtime.
    @inline function _shared_shell(x::Array{P,D}, first, ::Type{T}) where {P,D,T}
        return ccall(
            :jl_reshape_array, Array{T,D}, (Any, Any, Any), Array{T,D}, first, size(x)
        )
    end
    @inline _new_lane(p::Array, ::Type{T}) where {T} = _new_shared_shell(
        p, T, _structural_key(p)
    )
    @inline _shared_lane(p, first, ::Type{T}) where {T} = _shared_shell(p, first, T)
end

# Register before filling, as `zero_tangent_internal(::Array)` does, so cycles terminate and
# repeated children share one V.
for C in _STRUCTURAL_CONTAINERS
    @eval @inline function _lift(
        ::StructuralStorage, x::$C, ẋ::$C, c::Union{Nothing,IdDict}
    )
        V = dual_type(Val(1), typeof(x))
        # Uncached `NoDual` arrays have nothing to lift; cached ones must share one header.
        if c === nothing && ẋ isa $C{NoTangent} && eltype(V) === NoDual
            return Lifted{typeof(x),1,V}(
                x, fill!(_structural_dual_shell(x, NoDual), NoDual())
            )
        end
        d = c === nothing ? IdDict() : c
        key = _structural_key(x)
        _check_seed!(d, key, _storage_offset(x), ẋ)
        key, first = _extent_key(x, key, c === nothing ? NoCache() : d)
        # A fresh cache holds nothing; skipping its lookup also keeps it off the heap.
        if first === nothing
            hkey = key
            v = _new_shared_shell(x, eltype(V), key)::V
        else
            first = first::Lifted
            primal(first) === x && return first::Lifted{typeof(x),1,V}
            hkey = _header_key(x, key)
            haskey(d, hkey) && return d[hkey]::Lifted{typeof(x),1,V}
            v = _shared_shell(x, tangent(first), eltype(V))::V
        end
        lifted = Lifted{typeof(x),1,V}(x, v)
        d[hkey] = lifted
        @inbounds for i in eachindex(x)
            isassigned(x, i) && (v[i] = tangent(lift(x[i], ẋ[i], d)))
        end
        return lifted
    end
end
@inline lift(x::Tuple, ẋ::Tuple) = lift(x, ẋ, nothing)
@inline function lift(x::Tuple, ẋ::Tuple, c::Union{Nothing,IdDict})
    # Thread a shared cache through the elements so aliased mutable elements dedup to one V
    # (reverse aliasing invariant); upgrade a top-level `nothing` like the aggregate lifts above.
    d = c === nothing ? IdDict() : c
    field_Vs = map((xi, vi) -> tangent(lift(xi, vi, d)), x, ẋ)
    return Lifted{typeof(x),1}(x, field_Vs)
end
@inline lift(x::NamedTuple, ẋ::NamedTuple) = lift(x, ẋ, nothing)
@inline function lift(
    x::NamedTuple{names}, ẋ::NamedTuple, c::Union{Nothing,IdDict}
) where {names}
    d = c === nothing ? IdDict() : c
    field_Vs = map((xi, vi) -> tangent(lift(xi, vi, d)), values(x), values(ẋ))
    return Lifted{typeof(x),1}(x, NamedTuple{names}(field_Vs))
end

# A scalar float's uninit seed is the zero seed (a bits partial can't be read as garbage).
@inline uninit_dual(w::Val{N}, x::T) where {N,T<:IEEEFloat} = zero_dual(w, x)

@inline function randn_dual(::Val{N}, rng::AbstractRNG, x::T) where {N,T<:IEEEFloat}
    return NDual{T,N}(x, ntuple(_ -> randn(rng, T), Val(N)))
end

# Primitive seeds bypass the structural fallback.
@inline zero_dual(::Val{N}, ::NoDualPrimal) where {N} = NoDual()
@inline uninit_dual(::Val{N}, ::NoDualPrimal) where {N} = NoDual()
@inline randn_dual(::Val{N}, ::AbstractRNG, ::NoDualPrimal) where {N} = NoDual()

# Array seeds alias the user's primal and own a slot-local partials block.

@inline function _zero_dual(
    ::NumericStorage, ::Val{N}, x::A
) where {N,E<:FloatOrComplex,D,A<:Array{E,D}}
    return NDualArray{E,N,D,A}(x)
end
@inline function _uninit_dual(
    ::NumericStorage, ::Val{N}, x::A
) where {N,E<:FloatOrComplex,D,A<:Array{E,D}}
    return NDualArray{E,N,D,A}(x, Nfwd._allocate_block(Val(N), x))
end

# `Ref{P<:FloatOrComplex}` → `NDualRef` (scalar analogue of the `Array` factories above): fresh
# slot-local parallel partials. Zero and uninit coincide (the partials are bits scalars).
@inline function _zero_dual(
    ::NumericStorage, ::Val{N}, ::Base.RefValue{P}
) where {N,P<:FloatOrComplex}
    return NDualRef{P,N}()
end
@inline _uninit_dual(::NumericStorage, w::Val{N}, r::Base.RefValue{P}) where {N,P<:FloatOrComplex} = zero_dual(
    w, r
)

# A seed has no tangent buffer to point at: its lanes repeat a non-differentiable pointee's
# address, as `uninit_tangent` does, and are null for a differentiable one.
@inline function uninit_dual(::Val{N}, x::Ptr) where {N}
    p = _has_tangent(typeof(x)) ? oftype(x, C_NULL) : x
    return PointerDual{N}(ntuple(_ -> bitcast(Ptr{Cvoid}, p), Val(N)), NoDual)
end
@inline zero_dual(w::Val{N}, x::Ptr) where {N} = uninit_dual(w, x)
@inline randn_dual(w::Val{N}, ::AbstractRNG, x::Ptr) where {N} = uninit_dual(w, x)

@inline function _randn_dual(
    ::NumericStorage, ::Val{N}, rng::AbstractRNG, x::A
) where {N,E<:FloatOrComplex,D,A<:Array{E,D}}
    return NDualArray{E,N,D,A}(x, ntuple(_ -> randn(rng, E, size(x)), Val(N)))
end
@inline function _randn_dual(
    ::NumericStorage, ::Val{N}, rng::AbstractRNG, ::Base.RefValue{P}
) where {N,P<:FloatOrComplex}
    return NDualRef{P,N}(Base.RefValue{NTuple{N,P}}(ntuple(_ -> randn(rng, P), Val(N))))
end

# Element-wise array seeds skip undefined slots; numeric elements use NDualArray above.
# Keep dual_type in the caller's world so extension overloads remain visible.
for factory in (:zero_dual, :uninit_dual, :randn_dual)
    storage_factory = Symbol(:_, factory)
    rng_args = factory === :randn_dual ? (:(rng::AbstractRNG),) : ()
    rng_vals = factory === :randn_dual ? (:rng,) : ()
    containers = @static if VERSION >= v"1.11-rc4"
        (Array, Base.RefValue, Memory, MemoryRef)
    else
        (Array, Base.RefValue)
    end
    for C in containers
        @eval @inline function $factory(w::Val, $(rng_args...), x::$C{T}) where {T}
            return $storage_factory(_storage_kind(T), w, $(rng_vals...), x)
        end
    end
    for C in _STRUCTURAL_CONTAINERS
        @eval @inline function $storage_factory(
            ::StructuralStorage, w::Val{N}, $(rng_args...), x::$C{T}
        ) where {N,T}
            v = _structural_dual_shell(x, dual_type(w, T))
            @inbounds for i in eachindex(x)
                isassigned(x, i) && (v[i] = $factory(w, $(rng_vals...), x[i]))
            end
            return v
        end
    end
    # Gate tuple seeds on dual_type: even the empty tuple seeds to NoDual, while the
    # private _dual_tuple_v recursion base remains Tuple{}.
    @eval @inline function $factory(w::Val{N}, $(rng_args...), x::Tuple) where {N}
        dual_type(w, typeof(x)) === NoDual && return NoDual()
        return map(xi -> $factory(w, $(rng_vals...), xi), x)
    end

    # map preserves NamedTuple names.
    # All-non-differentiable NamedTuples seed to whole `NoDual`, matching their
    # `dual_type`; otherwise build element-wise.
    @eval @inline function $factory(w::Val{N}, $(rng_args...), x::NamedTuple) where {N}
        tangent_type(typeof(x)) === NoTangent && return NoDual()
        return map(xi -> $factory(w, $(rng_vals...), xi), x)
    end

    # Complex floats use Complex{NDual}, not the generic structural lift.
    @eval @inline function $factory(
        w::Val{N}, $(rng_args...), z::Complex{R}
    ) where {N,R<:IEEEFloat}
        return Complex{NDual{R,N}}(
            $factory(w, $(rng_vals...), real(z)), $factory(w, $(rng_vals...), imag(z))
        )
    end
end

# Structural seeds wrap per-field Vs according to mutability. Sub-function calls stay
# in the returned expression, with deferred errors for unsupported P.

@inline _zero_dual_zero_field(::Val{N}, x) where {N} = ntuple(_ -> zero_tangent(x), Val(N))
@inline _uninit_dual_zero_field(::Val{N}, x) where {N} = ntuple(
    _ -> uninit_tangent(x), Val(N)
)
@inline _randn_dual_zero_field(::Val{N}, rng, x) where {N} = ntuple(
    _ -> randn_tangent(rng, x), Val(N)
)

# A possibly-uninit field's seed is a `PossiblyUninitTangent` guarded by `isdefined`.
function _seed_field_expr(N, P, i, callexpr)
    always_initialised(P)[i] && return callexpr
    name = QuoteNode(fieldnames(P)[i])
    Vt = :(dual_type(Val($N), $(fieldtype(P, i))))
    return :(
        if isdefined(x, $name)
            PossiblyUninitTangent{$Vt}($callexpr)
        else
            PossiblyUninitTangent{$Vt}()
        end
    )
end

# Coerce into the declared backing NamedTuple, so `typeof(seed) === dual_type(Val(N), P)`.
for (f, internal, helper) in (
    (:zero_dual, :_zero_dual_internal, :_zero_dual_zero_field),
    (:uninit_dual, :_uninit_dual_internal, :_uninit_dual_zero_field),
    (:randn_dual, :_randn_dual_internal, :_randn_dual_zero_field),
)
    rng_args = f === :randn_dual ? (:(rng::AbstractRNG),) : ()
    rng_vals = f === :randn_dual ? (:rng,) : ()
    storage_factory = Symbol(:_, f)
    @eval @inline $f(w::Val, $(rng_args...), x) = $storage_factory(
        StructuralStorage(), w, $(rng_vals...), x
    )
    @eval @generated function $storage_factory(
        ::StructuralStorage, ::Val{N}, $(rng_args...), x::P
    ) where {N,P}
        isconcretetype(P) || return :(error($("$($f): P=$P is not concrete")))
        # A V of the type's own is built by its cached method; an isbits one shares nothing.
        custom = :($($internal)(
            Val($N),
            $($(QuoteNode(rng_vals))...),
            x,
            isbitstype(V) ? NoCache() : IdDict{Any,Any}(),
        ))
        # NoDual has no backing to seed. Resolve dual_type at the call world.
        if fieldcount(P) == 0
            return quote
                V = dual_type(Val($N), typeof(x))
                V === NoDual && return NoDual()
                V === NTuple{$N,tangent_type(typeof(x))} || return $custom
                $($(QuoteNode(helper)))(Val($N), $($(QuoteNode(rng_vals))...), x)
            end
        end
        seeds = map(1:fieldcount(P)) do i
            nm = QuoteNode(fieldnames(P)[i])
            return _seed_field_expr(
                N,
                P,
                i,
                :($($f)(Val($N), $($(QuoteNode(rng_vals))...), getfield(x, $nm))),
            )
        end
        wrapper = ismutabletype(P) ? :MutableDual : :ImmutableDual
        return quote
            V = dual_type(Val($N), typeof(x))
            V === NoDual && return NoDual()
            V <: $wrapper || return $custom
            $wrapper(fieldtype(V, 1)(($(seeds...),)))
        end
    end
end

# Cache-aware seeds register mutable shells before recursion to preserve cycles and aliases.
# A type with its own V extends these; the cache-free factories fall back to them.
@static if VERSION >= v"1.11-rc4"
    # Window the backing Memory's cached block so Array/Memory aliases share partials.
    @inline function _derived_array_dual(
        ::Val{N}, x::Array{E,D}, memv
    ) where {N,E<:FloatOrComplex,D}
        dims = (N, size(x)...)
        block = Nfwd._window_block(
            getfield(memv, :partials_block), Val(N), _storage_offset(x), dims
        )
        return NDualArray{E,N,D,typeof(x)}(x, block)
    end
end

# Julia 1.10 refuses to resize an array that `reshape` gave a second header; mark a
# shared block's parent the same way.
@inline function _share_block(b::PartialsBlock, dims)
    @static if VERSION < v"1.11-rc4"
        p = getfield(b, :parent)
        flags = GC.@preserve p unsafe_load(
            Ptr{UInt16}(pointer_from_objref(p) + _JL_ARRAY_T_FLAGS_OFFSET)
        )
        iszero(flags & _JL_ARRAY_T_FLAGS_ISSHARED) && reshape(p, (1, length(p)))
    end
    return reshape(b, dims)
end

# Julia 1.10 has no Memory: key on (_storage_id, length) and share the cached block's
# parent across reshapes. Every factory uses this; owned runs only on a cache miss.
@static if VERSION < v"1.11-rc4"
    @inline function _cached_array_dual(
        w::Val{N}, x::Array, d::MaybeCache, owned::F
    ) where {N,F}
        d isa NoCache && return owned()
        sk = (_storage_id(x), length(x))
        if haskey(d, sk)
            # The cached entry may have another shape; share its flat parent, asserted so the
            # constructor dispatches statically.
            shared = getfield(getfield(d[sk], :partials_block), :parent)::Vector{eltype(x)}
            return NDualArray{eltype(x),N,ndims(x),typeof(x)}(
                x, _share_block(Nfwd.PartialsBlock(shared, (N, length(x))), (N, size(x)...))
            )
        end
        v = owned()
        d[sk] = v
        return v
    end
end

# Records, while `_shares_headers` seeds a value, the first header to reach each storage and
# every later header over a recorded storage.
struct StorageTracker
    owners::IdDict{Any,Any}
    later::Vector{Any}
end

# Visit array storage at seed entry, before aliases are coalesced. Only record: the first
# header is untyped here, so testing it would dispatch at runtime in every array seed.
@inline function _visit_storage(p, cache)
    haskey(cache, Val(:visit_storage)) || return nothing
    tangent_type(eltype(p)) === NoTangent && return nothing
    tracker = cache[Val(:visit_storage)]::StorageTracker
    get!(tracker.owners, _storage_id(p), p) === p || push!(tracker.later, p)
    return nothing
end

for (factory, internal) in (
    (:zero_dual, :_zero_dual_internal),
    (:uninit_dual, :_uninit_dual_internal),
    (:randn_dual, :_randn_dual_internal),
)
    rng_args = factory === :randn_dual ? (:(rng::AbstractRNG),) : ()
    rng_vals = factory === :randn_dual ? (:rng,) : ()
    containers = @static if VERSION >= v"1.11-rc4"
        (Array, Base.RefValue, Memory, MemoryRef)
    else
        (Array, Base.RefValue)
    end
    for C in containers
        visit = if factory === :zero_dual && C in _STRUCTURAL_CONTAINERS
            :(_visit_storage(x, d))
        end
        @eval @inline function $internal(
            w::Val, $(rng_args...), x::$C{T}, d::MaybeCache
        ) where {T}
            $visit
            return $internal(_storage_kind(T), w, $(rng_vals...), x, d)
        end
    end
    @eval @inline $internal(w::Val, $(rng_args...), x, d::MaybeCache) = $internal(
        StructuralStorage(), w, $(rng_vals...), x, d
    )
    @eval begin
        @generated function $internal(
            ::StructuralStorage, w::Val{N}, $(rng_args...), x::P, d::MaybeCache
        ) where {N,P}
            msg = "`$P` has its own `dual_type`, so it needs a `$($internal)` method."
            # `fieldcount(P) == 0` is world-independent (gen-time); tests on `dual_type`
            # go in the returned expression, not the body.
            fieldcount(P) == 0 && return quote
                V = dual_type(Val(N), P)
                V === NoDual || V === NTuple{N,tangent_type(P)} || error($msg)
                $$(QuoteNode(factory))(w, $($(QuoteNode(rng_vals))...), x)
            end
            seeds = map(1:fieldcount(P)) do i
                nm = QuoteNode(fieldnames(P)[i])
                _seed_field_expr(
                    N,
                    P,
                    i,
                    :($$(QuoteNode(internal))(
                        w, $($(QuoteNode(rng_vals))...), getfield(x, $nm), d
                    )),
                )
            end
            if ismutabletype(P)
                return quote
                    V = dual_type(Val(N), P)
                    V === NoDual && return NoDual()
                    V <: MutableDual || error($msg)
                    backing = fieldtype(V, 1)
                    haskey(d, x) && return d[x]::MutableDual{backing}
                    shell = MutableDual{backing}()
                    d[x] = shell
                    shell.fields = backing(($(seeds...),))
                    return shell
                end
            else
                return quote
                    V = dual_type(Val(N), P)
                    V === NoDual && return NoDual()
                    V <: ImmutableDual || error($msg)
                    ImmutableDual(fieldtype(V, 1)(($(seeds...),)))
                end
            end
        end
        # Assert cache hits to the concrete V or IdDict{Any,Any} poisons inference.
        # Numeric elements cannot cycle; their blocks still share the backing Memory's V.
        function $internal(
            ::NumericStorage,
            w::Val{N},
            $(rng_args...),
            x::Array{<:FloatOrComplex},
            d::MaybeCache,
        ) where {N}
            haskey(d, x) && return d[x]::dual_type(Val(N), typeof(x))
            # Derive the block from the backing `Memory`'s (see `_derived_array_dual`). Only with a
            # cache: without one there is no other V to share with, so an owned block is both
            # correct and cheaper.
            @static if VERSION >= v"1.11-rc4"
                v = if d isa NoCache
                    $factory(w, $(rng_vals...), x)
                else
                    # Bypass the visitor: an Array's own Memory is not a second header.
                    _derived_array_dual(
                        w,
                        x,
                        $internal(
                            NumericStorage(),
                            w,
                            $(rng_vals...),
                            _storage_id(getfield(x, :ref).mem),
                            d,
                        ),
                    )
                end
            else
                v = _cached_array_dual(w, x, d, () -> $factory(w, $(rng_vals...), x))
            end
            d[x] = v
            return v
        end
        # `Ref{P<:FloatOrComplex}` → `NDualRef` (scalar analogue of the `Array` branch): build the
        # wrapper directly and register by identity, so the generic struct recursion never re-lifts it.
        function $internal(
            ::NumericStorage, w::Val{N}, $(rng_args...), x::Base.RefValue{P}, d::MaybeCache
        ) where {N,P<:FloatOrComplex}
            haskey(d, x) && return d[x]::dual_type(Val(N), typeof(x))
            v = $factory(w, $(rng_vals...), x)
            d[x] = v
            return v
        end
        function $internal(w::Val{N}, $(rng_args...), x::Tuple, d::MaybeCache) where {N}
            dual_type(w, typeof(x)) === NoDual && return NoDual()
            return map(xi -> $internal(w, $(rng_vals...), xi, d), x)
        end
        function $internal(
            w::Val{N}, $(rng_args...), x::NamedTuple{names}, d::MaybeCache
        ) where {N,names}
            tangent_type(typeof(x)) === NoTangent && return NoDual()
            return NamedTuple{names}(
                map(xi -> $internal(w, $(rng_vals...), xi, d), values(x))
            )
        end
        # These have a non-structural V and hold no storage to share.
        @inline function $internal(
            w::Val{N}, $(rng_args...), x::Union{FloatOrComplex,Ptr}, ::MaybeCache
        ) where {N}
            return $factory(w, $(rng_vals...), x)
        end
    end
    # Register before filling: nested containers may alias or cycle. Thread the same
    # cache through children, unlike the deliberately cache-free factories, `Memory`
    # included: a `Dict`'s `vals` can hold one array in two elements.
    for C in _STRUCTURAL_CONTAINERS
        @eval @inline function $internal(
            ::StructuralStorage, w::Val{N}, $(rng_args...), x::$C, d::MaybeCache
        ) where {N}
            V = dual_type(Val(N), typeof(x))
            key = _structural_key(x)
            key, first = _extent_key(x, key, d)
            if first !== nothing
                # A seed has no primal field, so register each header explicitly. Distinct
                # headers over one window get distinct V wrappers over the shared partials.
                hkey = _header_key(x, key)
                haskey(d, hkey) && return d[hkey]::V
                shell = _shared_shell(x, first, eltype(V))::V
                d[hkey] = shell
            else
                shell = _new_shared_shell(x, eltype(V), key)::V
                d[key] = shell
                hkey = _header_key(x, key)
                hkey === key || (d[hkey] = shell)
            end
            @inbounds for i in eachindex(x)
                isassigned(x, i) && (shell[i] = $internal(w, $(rng_vals...), x[i], d))
            end
            return shell
        end
    end
    @static if VERSION >= v"1.11-rc4"
        # With a cache, MemoryRef must share the backing Memory's partials. Leaf elements
        # window its block; aggregates reference its element-wise shell. NoCache owns a block.
        @eval function $internal(
            ::NumericStorage, w::Val{N}, $(rng_args...), x::MemoryRef{E}, d::MaybeCache
        ) where {N,E<:FloatOrComplex}
            haskey(d, x) && return d[x]::dual_type(Val(N), typeof(x))
            v = if d isa NoCache
                $factory(w, $(rng_vals...), x)
            else
                NDualMemoryRef{E,N,Memory{E}}(
                    x,
                    getfield($internal(w, $(rng_vals...), x.mem, d), :partials_block),
                    Core.memoryrefoffset(x),
                )
            end
            d[x] = v
            return v
        end
        @eval function $internal(
            ::StructuralStorage, w::Val{N}, $(rng_args...), x::MemoryRef, d::MaybeCache
        ) where {N}
            haskey(d, x) && return d[x]::dual_type(Val(N), typeof(x))
            v = if d isa NoCache
                $factory(w, $(rng_vals...), x)
            else
                _memoryref_at($internal(w, $(rng_vals...), x.mem, d), Core.memoryrefoffset(x))
            end
            d[x] = v
            return v
        end
        @eval function $internal(
            ::NumericStorage, w::Val{N}, $(rng_args...), x::Memory, d::MaybeCache
        ) where {N}
            haskey(d, x) && return d[x]::dual_type(Val(N), typeof(x))
            owner = _storage_id(x)
            v = if owner === x || d isa NoCache
                $factory(w, $(rng_vals...), x)
            else
                # Bypass the visitor: a Memory window's owner is not a second header.
                ov = $internal(NumericStorage(), w, $(rng_vals...), owner, d)
                block = Nfwd._window_block(
                    getfield(ov, :partials_block), w, _storage_offset(x), (N, length(x))
                )
                NDualArray{eltype(x),N,1,typeof(x)}(x, block)
            end
            d[x] = v
            return v
        end
    end
end

for (factory, internal) in (
    (:zero_lifted, :_zero_dual_internal),
    (:uninit_lifted, :_uninit_dual_internal),
    (:randn_lifted, :_randn_dual_internal),
)
    rng_args = factory === :randn_lifted ? (:(rng::AbstractRNG),) : ()
    rng_vals = factory === :randn_lifted ? (:rng,) : ()
    @eval @inline function $factory(w::Val{N}, $(rng_args...), x::P) where {N,P}
        # A forward value that cannot hold storage needs no cache; building one allocates.
        d = isbitstype(dual_type(w, P)) ? NoCache() : IdDict{Any,Any}()
        return Lifted{P,N}(x, $internal(w, $(rng_vals...), x, d))
    end
    @eval @doc """
            zero_lifted(Val(N), x)
            uninit_lifted(Val(N), x)
            randn_lifted(Val(N), rng, x)

        Return a width-`N` [`Lifted`](@ref) slot for `x` with zero, unspecified or
        `randn(rng)` partials. The primal aliases `x`; the partials are fresh. One cache
        spans the call, so within `x` one object reached twice, or two headers over one
        buffer, share partials.
        """ $factory
end

# Headers over storage with degrees of freedom share one seed, so have no basis positions
# of their own. A width-1 seed walks what a forward value holds, keyed on primal storage:
# 1.10's reverse tangents give such headers separate storage.
function _shares_headers(x)
    _max_array_headers(typeof(x)) < 2 && return false
    tracker = StorageTracker(IdDict{Any,Any}(), Any[])
    _zero_dual_internal(Val(1), x, IdDict{Any,Any}(Val(:visit_storage) => tracker))
    return _derivative_shared(tracker)
end
# Refuse when two distinct headers over one storage carry a derivative; `hot` maps it to
# the first that does. Where one carries none, their overlap holds no basis position.
function _derivative_shared(t::StorageTracker)
    isempty(t.later) && return false
    carries(q) = tangent_dim(zero_tangent(q), IdDict{Any,Any}()) > 0
    hot = IdDict{Any,Any}()
    return any(t.later) do p
        carries(p) || return false
        k = _storage_id(p)
        return get!(() -> carries(t.owners[k]) ? t.owners[k] : p, hot, k) !== p
    end
end
# The array headers a value of type `T` can reach, capped at 2. Fewer than two cannot share
# storage, so `_shares_headers` skips building their forward value.
function _max_array_headers(::Type{T}) where {T}
    isbitstype(T) && return 0
    T <: _BuiltinArrays && return isbitstype(eltype(T)) ? 1 : 2
    isconcretetype(T) && isstructtype(T) && !ismutabletype(T) || return 2
    return min(2, sum(i -> _max_array_headers(fieldtype(T, i)), 1:fieldcount(T); init=0))
end
@noinline _throw_shared_headers() = throw(
    ArgumentError(
        "Two arguments or fields reach one array's storage through different headers, " *
        "such as an array and its `reshape`, or an `Array` and its `Memory`. " *
        "Forward-mode gradients cannot separate their entries. Pass the array once, " *
        "`copy` one of them, or use reverse mode.",
    ),
)

"""
    basis_lifted!!(seed::Lifted{P,N}, slots::NTuple{N,Int})

Seed lane `k` with basis direction `slots[k]` in [`tangent_dim`](@ref) order.

Use the returned slot: mutable partials are changed in place, while immutable values
are rebuilt. Slots outside the tangent dimension give zero lanes. Repeated objects
are seeded once; shared headers refused by `tangent_dim` throw an `ArgumentError`.
"""
@inline function basis_lifted!!(seed::Lifted{P,N,V}, slots::NTuple{N,Int}) where {P,N,V}
    # An isbits V has nothing to mutate or dedup, so rebuild it without allocating.
    if isbitstype(V)
        v, _ = _basis_seed_isbits(seed.rep, slots, 0)
        return Lifted{P,N}(primal(seed), v)
    end
    _shares_headers(primal(seed)) && _throw_shared_headers()
    v = _basis_seed!!(seed.rep, slots, Ref(0), IdDict{Any,Any}())
    return Lifted{P,N}(primal(seed), v)
end

# Returns `(rebuilt V, advanced cursor)`. Like `_basis_seed!!`, it must advance in
# `tangent_dim` order (real then imaginary): a mismatch silently misplaces gradient entries.
@inline _basis_seed_isbits(::NoDual, _slots::NTuple{N,Int}, c::Int) where {N} = (
    NoDual(), c
)
# Ptr lanes are non-addressable placeholders with zero tangent_dim. Leave them unchanged
# and do not advance the cursor, including when reached through a tuple or struct V.
@inline _basis_seed_isbits(v::PointerDual, _slots::NTuple{N,Int}, c::Int) where {N} = (v, c)
@inline function _basis_seed_isbits(v::NDual{T,N}, slots::NTuple{N,Int}, c::Int) where {T,N}
    c += 1
    return (NDual{T,N}(v.value, ntuple(k -> c == slots[k] ? one(T) : zero(T), Val(N))), c)
end
@inline function _basis_seed_isbits(
    v::Complex{NDual{T,N}}, slots::NTuple{N,Int}, c::Int
) where {T,N}
    re, c = _basis_seed_isbits(real(v), slots, c)
    im, c = _basis_seed_isbits(imag(v), slots, c)
    return (Complex(re, im), c)
end
@inline _basis_seed_isbits(::Tuple{}, _slots::NTuple{N,Int}, c::Int) where {N} = ((), c)
@inline function _basis_seed_isbits(v::Tuple, slots::NTuple{N,Int}, c::Int) where {N}
    h, c = _basis_seed_isbits(first(v), slots, c)
    t, c = _basis_seed_isbits(Base.tail(v), slots, c)
    return ((h, t...), c)
end
@inline function _basis_seed_isbits(
    v::NamedTuple{names}, slots::NTuple{N,Int}, c::Int
) where {names,N}
    t, c = _basis_seed_isbits(values(v), slots, c)
    # `NamedTuple{names}` would narrow an `Any`-declared field and break the canonical V.
    return (typeof(v)(t), c)
end
@inline function _basis_seed_isbits(
    v::ImmutableDual, slots::NTuple{N,Int}, c::Int
) where {N}
    inner, c = _basis_seed_isbits(v.fields, slots, c)
    return (ImmutableDual(inner), c)
end
@inline function _basis_seed_isbits(
    v::PossiblyUninitTangent, slots::NTuple{N,Int}, c::Int
) where {N}
    is_init(v) || return (v, c)
    inner, c = _basis_seed_isbits(val(v), slots, c)
    return (typeof(v)(inner), c)
end

# A `MistyClosure`'s V holds its captures in a `Lifted` slot.
function _basis_seed!!(v::Lifted{P,N}, slots::NTuple{N,Int}, cursor, dict) where {P,N}
    return Lifted{P,N}(primal(v), _basis_seed!!(tangent(v), slots, cursor, dict))
end
function _basis_seed!!(
    v::Union{NoDual,PointerDual,NDual,Complex{<:NDual}}, slots::NTuple, cursor, _dict
)
    v, cursor[] = _basis_seed_isbits(v, slots, cursor[])
    return v
end
# The allocation two windows share: on 1.11+ the `Memory` under a window's `Array` header.
@inline _partials_allocation(store) = store
@static if VERSION >= v"1.11-rc4"
    @inline _partials_allocation(store::Array) = _storage_id(getfield(store, :ref).mem)
end

# Claim and clear the whole allocation once, then let each container write its hot lanes.
# Must key on the allocation: a `Memory` and a `MemoryRef` into it hold distinct Vs over one
# block, and a second clear would erase the first one's hot lane.
@inline function _clear_partials_store!(dict, block, z)
    store = _partials_allocation(Nfwd._block_storage(block))
    haskey(dict, store) && return nothing
    dict[store] = nothing
    fill!(store, z)
    return nothing
end

# `tangent_dim` counts a `Memory` and refs into it once; return true if `primal` was seen.
@inline _memory_seen!(_dict, _primal) = false
@static if VERSION >= v"1.11-rc4"
    @inline function _memory_seen!(dict, mem::Memory)
        haskey(dict, mem) && return true
        dict[mem] = nothing
        return false
    end
    @inline _memory_seen!(dict, p::MemoryRef) = _memory_seen!(dict, p.mem)
end

# An element's unit in a lane hot `j` steps past its cursor: a real element spans one step,
# a complex one two, real then imaginary.
@inline _unit_lane(::Type{T}, j::Int) where {T<:IEEEFloat} = T(j == 1)
@inline _unit_lane(::Type{Complex{R}}, j::Int) where {R} = Complex{R}(j == 1, j == 2)

function _basis_seed!!(
    v::NDualArray{T,N}, slots::NTuple{N,Int}, cursor, dict
) where {T<:FloatOrComplex,N}
    haskey(dict, v) && return dict[v]
    dict[v] = v
    _clear_partials_store!(dict, getfield(v, :partials_block), zero(T))
    _memory_seen!(dict, v.primal) && return v
    parts = Nfwd._lane_views(v)
    d = T <: Complex ? 2 : 1
    @inbounds for idx in eachindex(v.primal)
        c = cursor[]
        cursor[] = c + d
        for k in 1:N
            0 < slots[k] - c <= d && (parts[k][idx] = _unit_lane(T, slots[k] - c))
        end
    end
    return v
end
# Element-wise V (an `Array` or `Memory` of inner duals, e.g. an abstract-element array):
# rebuild each element in place.
function _basis_seed!!(
    v::Union{_STRUCTURAL_CONTAINERS...}, slots::NTuple{N,Int}, cursor, dict
) where {N}
    haskey(dict, v) && return dict[v]
    dict[v] = v
    @inbounds for i in eachindex(v)
        isassigned(v, i) && (v[i] = _basis_seed!!(v[i], slots, cursor, dict))
    end
    return v
end
@static if VERSION >= v"1.11-rc4"
    function _basis_seed!!(v::MemoryRef, slots::NTuple{N,Int}, cursor, dict) where {N}
        _basis_seed!!(v.mem, slots, cursor, dict)
        return v
    end
end
function _basis_seed!!(v::Tuple, slots::NTuple{N,Int}, cursor, dict) where {N}
    return map(e -> _basis_seed!!(e, slots, cursor, dict), v)
end
function _basis_seed!!(
    v::NamedTuple{names}, slots::NTuple{N,Int}, cursor, dict
) where {names,N}
    # `typeof(v)`, as in `_basis_seed_isbits` above and for the same reason.
    return typeof(v)(map(e -> _basis_seed!!(e, slots, cursor, dict), values(v)))
end
function _basis_seed!!(
    v::PossiblyUninitTangent, slots::NTuple{N,Int}, cursor, dict
) where {N}
    is_init(v) || return v
    return typeof(v)(_basis_seed!!(val(v), slots, cursor, dict))
end
# `Ref{P}` forward V: one scalar dimension in a mutable `Base.RefValue` partials shadow.
# Mirror the `NDual` method (real: one cursor step; complex: two, real then imaginary) and
# register in `dict`, so an aliased `Ref` seeds once, like `NDualArray`/`MutableDual`.
function _basis_seed!!(
    v::NDualRef{P,N}, slots::NTuple{N,Int}, cursor, dict
) where {P<:IEEEFloat,N}
    haskey(dict, v) && return dict[v]
    dict[v] = v
    cursor[] += 1
    c = cursor[]
    v.partials[] = ntuple(k -> c == slots[k] ? one(P) : zero(P), Val(N))
    return v
end
function _basis_seed!!(
    v::NDualRef{Complex{R},N}, slots::NTuple{N,Int}, cursor, dict
) where {R<:IEEEFloat,N}
    haskey(dict, v) && return dict[v]
    dict[v] = v
    cursor[] += 1
    cr = cursor[]
    cursor[] += 1
    ci = cursor[]
    v.partials[] = ntuple(
        k -> Complex(cr == slots[k] ? one(R) : zero(R), ci == slots[k] ? one(R) : zero(R)),
        Val(N),
    )
    return v
end
function _basis_seed!!(v::ImmutableDual, slots::NTuple{N,Int}, cursor, dict) where {N}
    return ImmutableDual(_basis_seed!!(v.fields, slots, cursor, dict))
end
function _basis_seed!!(v::MutableDual, slots::NTuple{N,Int}, cursor, dict) where {N}
    haskey(dict, v) && return dict[v]
    dict[v] = v
    v.fields = _basis_seed!!(v.fields, slots, cursor, dict)
    return v
end
# Factory-built NDualMemoryRefs cover the whole Memory (column j ↔ slot j), which
# tangent_dim walks. Seed each column, real then imaginary for complex elements, and dedup.
@static if VERSION >= v"1.11-rc4"
    function _basis_seed!!(
        v::NDualMemoryRef{T,N}, slots::NTuple{N,Int}, cursor, dict
    ) where {T<:FloatOrComplex,N}
        haskey(dict, v) && return dict[v]
        dict[v] = v
        block = Nfwd._reconstruct_block(v)
        _clear_partials_store!(dict, block, zero(T))
        _memory_seen!(dict, v.primal) && return v
        d = T <: Complex ? 2 : 1
        @inbounds for idx in 1:size(block, 2)
            c = cursor[]
            cursor[] = c + d
            for k in 1:N
                0 < slots[k] - c <= d && (block[k, idx] = _unit_lane(T, slots[k] - c))
            end
        end
        return v
    end
end

# ── Memory and MemoryRef seed factories (Julia 1.11+) ───────────────────────

@static if VERSION >= v"1.11-rc4"
    # Storage dispatch keeps numeric seeds separate from element-wise factories.
    # MemoryRef blocks cover the whole backing Memory, with the ref's column at its offset.
    @inline function _zero_dual(
        ::NumericStorage, ::Val{N}, p::MemoryRef{E}
    ) where {N,E<:FloatOrComplex}
        return NDualMemoryRef{E,N,Memory{E}}(p)
    end
    @inline function _uninit_dual(
        ::NumericStorage, ::Val{N}, p::MemoryRef{E}
    ) where {N,E<:FloatOrComplex}
        return NDualMemoryRef{E,N,Memory{E}}(
            p, PartialsBlock{E,2}(undef, N, length(p.mem)), Core.memoryrefoffset(p)
        )
    end
    @inline function _randn_dual(
        ::NumericStorage, ::Val{N}, rng::AbstractRNG, p::MemoryRef{E}
    ) where {N,E<:FloatOrComplex}
        len = length(p.mem)
        block = PartialsBlock{E,2}(randn(rng, E, N * len), (N, len))
        return NDualMemoryRef{E,N,Memory{E}}(p, block, Core.memoryrefoffset(p))
    end
    @inline function _zero_dual(
        ::NumericStorage, ::Val{N}, m::Memory{E}
    ) where {N,E<:FloatOrComplex}
        return NDualArray{E,N,1,Memory{E}}(m)
    end
    @inline function _uninit_dual(
        ::NumericStorage, ::Val{N}, m::Memory{E}
    ) where {N,E<:FloatOrComplex}
        return NDualArray{E,N,1,Memory{E}}(m, PartialsBlock{E,2}(undef, N, length(m)))
    end
    @inline function _randn_dual(
        ::NumericStorage, ::Val{N}, rng::AbstractRNG, m::Memory{E}
    ) where {N,E<:FloatOrComplex}
        return NDualArray{E,N,1,Memory{E}}(
            m, ntuple(_ -> Memory{E}(randn(rng, E, length(m))), Val(N))
        )
    end
    @inline function _zero_dual(::StructuralStorage, ::Val{N}, p::MemoryRef{T}) where {N,T}
        return _memoryref_at(zero_dual(Val(N), p.mem), Core.memoryrefoffset(p))
    end
    # `MemoryRef`'s V is built via `memoryref` over the `.mem`'s V (a plain
    # `MemoryRef` can't be constructed field-wise from a raw `Ptr`), so mirror
    # `zero_dual` rather than fall through to the generic struct seed.
    @inline function _uninit_dual(
        ::StructuralStorage, ::Val{N}, p::MemoryRef{T}
    ) where {N,T}
        return _memoryref_at(uninit_dual(Val(N), p.mem), Core.memoryrefoffset(p))
    end
    @inline function _randn_dual(
        ::StructuralStorage, ::Val{N}, rng::AbstractRNG, p::MemoryRef{T}
    ) where {N,T}
        return _memoryref_at(randn_dual(Val(N), rng, p.mem), Core.memoryrefoffset(p))
    end
end
