# This file was introduced as part of the transition from 1.10 to 1.11. Its purpose is to
# ensure that Mooncake can handle the new implementation of `Array`s. This implementation
# relies on the new `Memory` and `MemoryRef` types (aliases for specific parametrisations of
# `GenericMemory` and `GenericMemoryRef`). Consequently, the code here will make little
# sense unless you are familiar with these types, and how they relate to `Array`s.
# Fortunately, Oscar Smith and Jameson Nash gave an excellent talk at JuliaCon 2024 on
# exactly this topic, which you can find here: https://www.youtube.com/watch?v=L6BFQ1d8xNs .

#
# Memory
#

# Tangent Interface Implementation

const Maybe{T} = Union{Nothing,T}

@foldable tangent_type(::Type{<:Memory{P}}) where {P} = Memory{tangent_type(P)}

function zero_tangent_internal(x::Memory{P}, dict::MaybeCache) where {P}
    T = tangent_type(typeof(x))

    # If no dict is provided, then the caller promises that there is no need for it.
    if dict === nothing
        t = T(undef, length(x))
        return _map_if_assigned!(Base.Fix2(zero_tangent_internal, dict), t, x)::T
    end

    # If we've seen this primal before, then we have a circular reference, and must return
    # the tangent which has already been allocated for it.
    haskey(dict, x) && return dict[x]::T
    @static if VERSION < v"1.12-"
        owner = _storage_id(x)
        if owner !== x
            t = _tangent_memory_window(x, zero_tangent_internal(owner, dict))
            dict[x] = t
            return t::T
        end
    end

    # We have not seen this primal before, so allocate + store the tangent for it, and zero
    # out the elements.
    t = T(undef, length(x))
    dict[x] = t
    return _map_if_assigned!(Base.Fix2(zero_tangent_internal, dict), t, x)::T
end

function randn_tangent_internal(rng::AbstractRNG, x::Memory, dict::MaybeCache)
    T = tangent_type(typeof(x))
    haskey(dict, x) && return dict[x]::T
    @static if VERSION < v"1.12-"
        owner = _storage_id(x)
        if owner !== x
            t = _tangent_memory_window(x, randn_tangent_internal(rng, owner, dict))
            dict[x] = t
            return t::T
        end
    end
    t = T(undef, length(x))
    dict[x] = t
    return _map_if_assigned!(x -> randn_tangent_internal(rng, x, dict), t, x)::T
end

function TestUtils.has_equal_data_internal(
    x::Memory{P}, y::Memory{P}, equal_undefs::Bool, d::IdDict{Any,Bool}
) where {P}
    length(x) == length(y) || return false
    id_pair = (x, y)
    haskey(d, id_pair) && return d[id_pair]

    d[id_pair] = true
    equality = map(1:length(x)) do n
        if isassigned(x, n) != isassigned(y, n)
            return !equal_undefs
        elseif !isassigned(x, n)
            return true
        else
            return TestUtils.has_equal_data_internal(x[n], y[n], equal_undefs, d)
        end
    end
    return all(equality)
end

function increment_internal!!(c::IncCache, x::Memory{P}, y::Memory{P}) where {P}
    (haskey(c, x) || x === y) && return x
    c[x] = true
    return _map_if_assigned!((x, y) -> increment_internal!!(c, x, y), x, x, y)
end

function set_to_zero_internal!!(c::SetToZeroCache, x::Memory)
    _already_tracked!(c, x) && return x
    return _map_if_assigned!(Base.Fix1(set_to_zero_internal!!, c), x, x)
end

function _add_to_primal_internal(
    c::MaybeCache, p::Memory{P}, t::Memory, unsafe::Bool
) where {P}
    k = (p, t, unsafe)
    haskey(c, k) && return c[k]::Memory{P}
    p′ = Memory{P}(undef, length(p))
    c[k] = p′
    return _map_if_assigned!((p, t) -> _add_to_primal_internal(c, p, t, unsafe), p′, p, t)
end

function _scale_internal(c::MaybeCache, a::Float64, t::Memory{T}) where {T}
    haskey(c, t) && return c[t]::Memory{T}
    t′ = Memory{T}(undef, length(t))
    c[t] = t′
    return _map_if_assigned!(t -> _scale_internal(c, a, t), t′, t)
end

function tangent_to_primal_internal!!(
    x::Memory{P}, t::Memory{<:Any}, c::MaybeCache
) where {P}
    haskey(c, x) && return c[x]::Memory{P}
    c[x] = x
    return _map_if_assigned!(x, x, t) do xn, tn
        return tangent_to_primal_internal!!(xn, tn, c)
    end
end
function primal_to_tangent_internal!!(
    t::Memory{T}, x::Memory{<:Any}, c::MaybeCache
) where {T}
    haskey(c, x) && return c[x]::Memory{T}
    c[x] = t
    return _map_if_assigned!(t, t, x) do tn, xn
        return primal_to_tangent_internal!!(tn, xn, c)
    end
end

import .TestUtils: populate_address_map_internal
function populate_address_map_internal(m::TestUtils.AddressMap, p::Memory, t::Memory)
    k = pointer_from_objref(p)
    v = pointer_from_objref(t)
    if haskey(m, k)
        @assert m[k] == v
        return m
    end
    m[k] = v
    foreach(
        n -> isassigned(p, n) && populate_address_map_internal(m, p[n], t[n]), eachindex(p)
    )
    return m
end

# FData / RData Interface Implementation

@foldable tangent_type(::Type{F}, ::Type{NoRData}) where {F<:Memory} = F

tangent(f::Memory, ::NoRData) = f

function __verify_fdata_value(::IdDict{Any,Nothing}, p::Memory{P}, f::Memory{F}) where {P,F}
    if length(p) != length(f)
        msg =
            "length(p) == $(length(p)) but length(f) == $(length(f)). " *
            "p isa Memory{$P} and f isa Memory{$F}"
        throw(InvalidFDataException(msg))
    end
    return nothing
end

#
# Array -- tangent interface implementation
#

@inline function zero_tangent_internal(x::Array, dict::MaybeCache)
    T = tangent_type(typeof(x))

    # If we already have a tangent for this, just return that.
    haskey(dict, x) && return dict[x]::T

    # Construct a new tangent, log it in the `dict`, and return it.
    dx = _new_(T)
    Base.setfield!(dx, :size, x.size)
    dict[x] = dx
    Base.setfield!(dx, :ref, zero_tangent_internal(x.ref, dict))
    return dx::T
end

function randn_tangent_internal(rng::AbstractRNG, x::Array, dict::MaybeCache)
    T = tangent_type(typeof(x))

    # If we already have a tangent for this, just return that.
    haskey(dict, x) && return dict[x]::T

    # Construct a new tangent, log it in the `dict`, and return it.
    dx = _new_(T)
    Base.setfield!(dx, :size, x.size)
    dict[x] = dx
    Base.setfield!(dx, :ref, randn_tangent_internal(rng, x.ref, dict))
    return dx::T
end

function increment_internal!!(c::IncCache, x::T, y::T) where {T<:Array}
    (haskey(c, x) || x === y) && return x
    c[x] = true
    _map_if_assigned!((x, y) -> increment_internal!!(c, x, y), x, x, y)
    return x
end

function increment_internal!!(c::MemoryIncCache, x::T, y::T) where {T<:Array}
    increment_internal!!(c, x.ref.mem, y.ref.mem)
    return x
end

function set_to_zero_internal!!(c::SetToZeroCache, x::Array)
    _already_tracked!(c, x) && return x
    return _map_if_assigned!(Base.Fix1(set_to_zero_internal!!, c), x, x)
end

function _scale(a::Float64, t::Array{T}) where {T}
    c = isbitstype(T) ? NoCache() : IdDict{Any,Any}()
    return _scale_internal(c, a, t)
end

# Rewrap the scaled memory at the primal's offset, so aliases and spare capacity survive.
function _scale_internal(c::MaybeCache, a::Float64, t::T) where {T<:Array}
    haskey(c, t) && return c[t]::T
    t′ = Base.wrap(Array, _scale_internal(c, a, t.ref), size(t))::T
    haskey(c, t) && return c[t]::T  # a cycle through the memory has already wrapped `t`
    c[t] = t′
    return t′
end

for A in (Array, Memory)
    @eval function _dot_internal(c::MaybeCache, t::T, s::T) where {T<:$A}
        key = (t, s)
        haskey(c, key) && return c[key]::Float64
        c[key] = 0.0
        bitstype = Val(isbitstype(eltype(T)))
        return sum(eachindex(t, s); init=0.0) do i
            if bitstype isa Val{true} || (isassigned(t, i) && isassigned(s, i))
                _dot_internal(c, t[i], s[i])::Float64
            else
                0.0
            end
        end
    end
end

function _add_to_primal_internal(
    c::MaybeCache, x::Array{P,N}, t::Array{<:Any,N}, unsafe::Bool
) where {P,N}
    key = (x, t, unsafe)
    haskey(c, key) && return c[key]::Array{P,N}
    x′ = Array{P,N}(undef, size(x)...)
    c[key] = x′
    return _map_if_assigned!((x, t) -> _add_to_primal_internal(c, x, t, unsafe), x′, x, t)
end

function tangent_to_primal_internal!!(
    x::Array{P,N}, t::Array{<:Any,N}, c::MaybeCache
) where {P,N}
    haskey(c, x) && return c[x]::Array{P,N}
    c[x] = x
    return _map_if_assigned!(x, x, t) do xn, tn
        return tangent_to_primal_internal!!(xn, tn, c)
    end
end
function primal_to_tangent_internal!!(
    t::Array{T,N}, x::Array{<:Any,N}, c::MaybeCache
) where {T,N}
    haskey(c, x) && return c[x]::Array{T,N}
    c[x] = t
    return _map_if_assigned!(t, t, x) do tn, xn
        return primal_to_tangent_internal!!(tn, xn, c)
    end
end

# Rules

# Pointer comparisons choose copy direction without exposing derivative storage.
function _memory_copy_forward(dest, doffs, src, soffs, n)
    destp = pointer(dest, doffs)
    srcp = pointer(src, soffs)
    endp = pointer(src, soffs + n - 1)
    return destp < srcp || destp > endp
end
@zero_derivative MinimalCtx Tuple{typeof(_memory_copy_forward),Memory,Any,Memory,Any,Any}

# A covering overlay hides Base's methods, so restate the same-eltype one.
@mooncake_overlay function Base.unsafe_copyto!(
    dest::Memory{T}, doffs, src::Memory{T}, soffs, n
) where {T}
    n == 0 && return dest
    unsafe_copyto!(memoryref(dest, doffs), memoryref(src, soffs), n)
    return dest
end

@mooncake_overlay function Base.unsafe_copyto!(dest::Memory, doffs, src::Memory, soffs, n)
    n == 0 && return dest
    indices = _memory_copy_forward(dest, doffs, src, soffs, n) ? (1:n) : (n:-1:1)
    @inbounds for i in indices
        if isassigned(src, soffs + i - 1)
            dest[doffs + i - 1] = src[soffs + i - 1]
        else
            Base._unsetindex!(dest, doffs + i - 1)
        end
    end
    return dest
end

@is_primitive(
    MinimalCtx, Tuple{typeof(unsafe_copyto!),MemoryRef{P},MemoryRef{P},Int} where {P}
)
function frule!!(
    ::Lifted{typeof(unsafe_copyto!)},
    dest::Lifted{MemoryRef{P},<:Any,<:MemoryRef},
    src::Lifted{MemoryRef{P},<:Any,<:MemoryRef},
    n::Lifted{Int},
) where {P}
    unsafe_copyto!(primal(dest), primal(src), primal(n))
    unsafe_copyto!(tangent(dest), tangent(src), primal(n))
    return dest
end
function frule!!(
    ::Lifted{typeof(unsafe_copyto!)},
    dest::Lifted{MemoryRef{P},Nw,<:NDualMemoryRef},
    src::Lifted{MemoryRef{P},Nw,<:NDualMemoryRef},
    n::Lifted{Int},
) where {P,Nw}
    unsafe_copyto!(primal(dest), primal(src), primal(n))
    if primal(n) > 0
        dsrc = Nfwd._column_ref(tangent(src))
        unsafe_copyto!(Nfwd._column_ref(tangent(dest)), dsrc, Nw * primal(n))
    end
    return dest
end
function rrule!!(
    ::CoDual{typeof(unsafe_copyto!)},
    dest::CoDual{MemoryRef{P}},
    src::CoDual{MemoryRef{P}},
    _n::CoDual{Int},
) where {P}
    n = primal(_n)

    # Copy state of primal and fdata of dest.
    dest_primal_copy = memoryref(Memory{P}(undef, n))
    dest_fdata_copy = memoryref(Memory{tangent_type(P)}(undef, n))
    unsafe_copyto!(dest_primal_copy, dest.x, n)
    unsafe_copyto!(dest_fdata_copy, dest.dx, n)

    # Apply primal computation to both primal and fdata.
    unsafe_copyto!(dest.x, src.x, n)
    unsafe_copyto!(dest.dx, src.dx, n)

    function unsafe_copyto!_adjoint(::NoRData)

        # Increment tangents in src by values in dest.
        tmp = Memory{eltype(dest.dx)}(undef, n)
        unsafe_copyto!(memoryref(tmp), dest.dx, n)

        # Restore state of `dest`.
        unsafe_copyto!(dest.x, dest_primal_copy, n)
        unsafe_copyto!(dest.dx, dest_fdata_copy, n)

        # Increment gradients.
        @inbounds for i in 1:n
            src_ref = memoryref(src.dx, i)
            if isassigned(src_ref)
                src_ref[] = increment!!(src_ref[], memoryref(tmp, i)[])
            end
        end

        return ntuple(_ -> NoRData(), 4)
    end
    return dest, unsafe_copyto!_adjoint
end

#
# MemoryRef
#

# Tangent Interface Implementation

@foldable tangent_type(::Type{<:MemoryRef{P}}) where {P} = MemoryRef{tangent_type(P)}

#=
Given a new chunk of memory `m`, construct a `MemoryRef` which points to the same relative
position in `x`, as `m` points to in its underlying `Memory` object. For example, in the
following:
```julia
original_mem = Memory{Float64}(undef, 10)
x = memoryref(original_mem, 4)
new_mem = Memory{Float64}(undef, 10)
new_x = construct_ref(x, new_mem)
```
`new_x` will point towards the 4th element of `new_mem`. Care is required of the length
of `original_mem` is `0`. See implementation for details.
=#
function construct_ref(x::MemoryRef, m::Memory)
    return isempty(m) ? memoryref(m) : memoryref(m, Core.memoryrefoffset(x))
end

function zero_tangent_internal(x::MemoryRef, dict::MaybeCache)
    return construct_ref(x, zero_tangent_internal(x.mem, dict))
end

function randn_tangent_internal(rng::AbstractRNG, x::MemoryRef, dict::MaybeCache)
    return construct_ref(x, randn_tangent_internal(rng, x.mem, dict))
end

function TestUtils.has_equal_data_internal(
    x::MemoryRef{P}, y::MemoryRef{P}, equal_undefs::Bool, d::IdDict{Any,Bool}
) where {P}
    equal_refs = Core.memoryrefoffset(x) == Core.memoryrefoffset(y)
    equal_data = TestUtils.has_equal_data_internal(x.mem, y.mem, equal_undefs, d)
    return equal_refs && equal_data
end

function increment_internal!!(c::IncCache, x::P, y::P) where {P<:MemoryRef}
    return construct_ref(x, increment_internal!!(c, x.mem, y.mem))
end

function set_to_zero_internal!!(c::SetToZeroCache, x::MemoryRef)
    set_to_zero_internal!!(c, x.mem)
    return x
end

function _add_to_primal_internal(c::MaybeCache, p::MemoryRef, t::MemoryRef, unsafe::Bool)
    return construct_ref(p, _add_to_primal_internal(c, p.mem, t.mem, unsafe))
end

function tangent_to_primal_internal!!(x::MemoryRef, tx, c::MaybeCache)
    return construct_ref(x, tangent_to_primal_internal!!(x.mem, tx.mem, c))
end
function primal_to_tangent_internal!!(tx, x::MemoryRef, c::MaybeCache)
    return construct_ref(x, primal_to_tangent_internal!!(tx.mem, x.mem, c))
end

function _dot_internal(c::MaybeCache, t::T, s::T) where {T<:MemoryRef}
    @assert Core.memoryrefoffset(t) == Core.memoryrefoffset(s)
    return _dot_internal(c, t.mem, s.mem)::Float64
end

function _scale_internal(c::MaybeCache, a::Float64, t::MemoryRef)
    return construct_ref(t, _scale_internal(c, a, t.mem))
end

function populate_address_map_internal(m::TestUtils.AddressMap, p::MemoryRef, t::MemoryRef)
    return populate_address_map_internal(m, p.mem, t.mem)
end

# FData / RData Interface Implementation

fdata_type(::Type{<:MemoryRef{T}}) where {T} = MemoryRef{T}

rdata_type(::Type{<:MemoryRef}) = NoRData

@foldable tangent_type(::Type{<:MemoryRef{T}}, ::Type{NoRData}) where {T} = MemoryRef{T}

tangent(f::MemoryRef, ::NoRData) = f

function __verify_fdata_value(
    c::IdDict{Any,Nothing}, p::MemoryRef{P}, f::MemoryRef{T}
) where {P,T}
    return _verify_fdata_value(c, p.mem, f.mem)
end

#
# Rules for `Memory` and `MemoryRef`s
#

_val(::Val{c}) where {c} = c

using Core: memoryref_isassigned, memoryrefget, memoryrefset!, memoryrefnew, memoryrefoffset

@zero_derivative(
    MinimalCtx, Tuple{typeof(memoryref_isassigned),GenericMemoryRef,Symbol,Bool}
)

@inline function lmemoryrefget(
    x::MemoryRef, ::Val{ordering}, ::Val{boundscheck}
) where {ordering,boundscheck}
    return memoryrefget(x, ordering, boundscheck)
end

@is_primitive MinimalCtx Tuple{typeof(lmemoryrefget),MemoryRef,Val,Val}
@inline function frule!!(
    ::Lifted{typeof(lmemoryrefget),Nw},
    x::Lifted{MemoryRef{P},Nw,<:NDualMemoryRef},
    _ordering::Lifted{<:Val},
    _boundscheck::Lifted{<:Val},
) where {Nw,P}
    ordering = primal(_ordering)
    bc = primal(_boundscheck)
    y = memoryrefget(primal(x), _val(ordering), _val(bc))
    dy = Nfwd._read_lanes(Nfwd._column_ref(tangent(x)), Val(Nw))
    return Lifted{P,Nw}(y, Nfwd._scalar_ndual(y, dy))
end
@inline function frule!!(
    ::Lifted{typeof(lmemoryrefget),Nw},
    x::Lifted{<:MemoryRef,Nw,<:MemoryRef},
    _ordering::Lifted{<:Val},
    _boundscheck::Lifted{<:Val},
) where {Nw}
    ordering = _val(primal(_ordering))
    bc = _val(primal(_boundscheck))
    y = memoryrefget(primal(x), ordering, bc)
    v = tangent(x)
    dy = memoryref_isassigned(v, ordering, bc) ? memoryrefget(v, ordering, bc) : nothing
    return _read_lifted(Val(Nw), y, dy, x, (ordering, bc))
end
@inline function rrule!!(
    ::CoDual{typeof(lmemoryrefget)},
    x::CoDual{<:MemoryRef},
    _ordering::CoDual{<:Val},
    _boundscheck::CoDual{<:Val},
)
    ordering = primal(_ordering)
    bc = primal(_boundscheck)
    dx = x.dx
    function lmemoryrefget_adjoint(dy)
        new_tangent = increment_rdata!!(memoryrefget(dx, _val(ordering), _val(bc)), dy)
        memoryrefset!(dx, new_tangent, _val(ordering), _val(bc))
        return NoRData(), NoRData(), NoRData(), NoRData()
    end
    y = memoryrefget(x.x, _val(ordering), _val(bc))
    dy = fdata(memoryrefget(x.dx, _val(ordering), _val(bc)))
    return CoDual(y, dy), lmemoryrefget_adjoint
end

@inline Base.@propagate_inbounds function frule!!(
    ::Lifted{typeof(memoryrefget),Nw},
    x::Lifted{<:MemoryRef,Nw},
    _ordering::Lifted{Symbol},
    _boundscheck::Lifted{Bool},
) where {Nw}
    return frule!!(
        zero_lifted(Val(Nw), lmemoryrefget),
        x,
        zero_lifted(Val(Nw), Val(primal(_ordering))),
        zero_lifted(Val(Nw), Val(primal(_boundscheck))),
    )
end
@inline Base.@propagate_inbounds function rrule!!(
    ::CoDual{typeof(memoryrefget)},
    x::CoDual{<:MemoryRef},
    _ordering::CoDual{Symbol},
    _boundscheck::CoDual{Bool},
)
    out, adj = rrule!!(
        zero_fcodual(lmemoryrefget),
        x,
        zero_fcodual(Val(primal(_ordering))),
        zero_fcodual(Val(primal(_boundscheck))),
    )
    memoryrefget_adjoint(dy) = adj(dy)
    return out, memoryrefget_adjoint
end

# Core.memoryrefmodify!

@inline function frule!!(
    ::Lifted{typeof(memoryrefnew),Nw},
    x::Lifted{Memory{P},Nw,<:NDualArray},
    args::Vararg{Lifted,K},
) where {Nw,P,K}
    y = memoryrefnew(primal(x), map(primal, args)...)
    Nfwd._check_block(tangent(x))
    block = getfield(tangent(x), :partials_block)
    return Lifted{MemoryRef{P},Nw}(
        y, NDualMemoryRef{P,Nw,Memory{P}}(y, block, memoryrefoffset(y))
    )
end
@inline function rrule!!(f::CoDual{typeof(memoryrefnew)}, x::CoDual{<:Memory})
    return CoDual(memoryrefnew(x.x), memoryrefnew(x.dx)), NoPullback(f, x)
end

# JuliaLang/julia#58768 adds indexed construction directly from Memory in Julia 1.13.
@inline function frule!!(
    ::Lifted{typeof(memoryrefnew),Nw},
    x::Lifted{<:Union{Memory,MemoryRef},Nw,<:Union{Memory,MemoryRef}},
    args::Vararg{Lifted,K},
) where {Nw,K}
    y = memoryrefnew(primal(x), map(primal, args)...)
    return Lifted{typeof(y),Nw}(y, memoryrefnew(tangent(x), map(primal, args)...))
end
@inline function frule!!(
    ::Lifted{typeof(memoryrefnew),Nw},
    x::Lifted{MemoryRef{P},Nw,<:NDualMemoryRef},
    ii::Lifted,
    rest::Vararg{Lifted,K},
) where {Nw,P,K}
    y = memoryrefnew(primal(x), primal(ii), map(primal, rest)...)
    v = tangent(x)
    col = getfield(v, :col) + primal(ii) - 1
    return Lifted{MemoryRef{P},Nw}(
        y,
        NDualMemoryRef{P,Nw,Memory{P}}(
            y, getfield(v, :partials_ref), getfield(v, :ncols), col
        ),
    )
end
@inline function rrule!!(
    f::CoDual{typeof(memoryrefnew)}, x::CoDual{<:Union{Memory,MemoryRef}}, ii::CoDual{Int}
)
    return CoDual(memoryrefnew(x.x, ii.x), memoryrefnew(x.dx, ii.x)), NoPullback(f, x, ii)
end

@inline function rrule!!(
    f::CoDual{typeof(memoryrefnew)},
    x::CoDual{<:Union{Memory,MemoryRef}},
    ii::CoDual{Int},
    boundscheck::CoDual{Bool},
)
    y = memoryrefnew(x.x, ii.x, boundscheck.x)
    dy = memoryrefnew(x.dx, ii.x, boundscheck.x)
    return CoDual(y, dy), NoPullback(f, x, ii, boundscheck)
end

@zero_derivative MinimalCtx Tuple{typeof(memoryrefoffset),GenericMemoryRef}

# Core.memoryrefreplace!

@inline function lmemoryrefset!(
    x::MemoryRef, value, ::Val{ordering}, ::Val{boundscheck}
) where {ordering,boundscheck}
    return memoryrefset!(x, value, ordering, boundscheck)
end

@is_primitive MinimalCtx Tuple{typeof(lmemoryrefset!),MemoryRef,Any,Val,Val}

@inline function frule!!(
    ::Lifted{typeof(lmemoryrefset!),Nw},
    x::Lifted{MemoryRef{P},Nw,<:NDualMemoryRef},
    value::Lifted{P,Nw},
    ::Lifted{Val{ordering}},
    ::Lifted{Val{boundscheck}},
) where {Nw,P,ordering,boundscheck}
    memoryrefset!(primal(x), primal(value), ordering, boundscheck)
    dvalue = ntuple(k -> tangent(value, k), Val(Nw))
    Nfwd._write_lanes!(Nfwd._column_ref(tangent(x)), dvalue, Val(Nw))
    return value
end
@inline function frule!!(
    ::Lifted{typeof(lmemoryrefset!),Nw},
    x::Lifted{<:MemoryRef,Nw,<:MemoryRef},
    value::Lifted,
    ::Lifted{Val{ordering}},
    ::Lifted{Val{boundscheck}},
) where {Nw,ordering,boundscheck}
    memoryrefset!(primal(x), primal(value), ordering, boundscheck)
    memoryrefset!(tangent(x), tangent(value), ordering, boundscheck)
    return value
end
@inline function rrule!!(
    ::CoDual{typeof(lmemoryrefset!)},
    x::CoDual{<:MemoryRef{P},<:MemoryRef{V}},
    value::CoDual,
    _ordering::CoDual{<:Val},
    _boundscheck::CoDual{<:Val},
) where {P,V}
    ordering = primal(_ordering)
    bc = primal(_boundscheck)

    isbitstype(P) && return isbits_lmemoryrefset!_rule(x, value, ordering, bc)

    to_save = isassigned(x.x)
    old_x = Ref{Tuple{P,V}}()
    if to_save
        old_x[] = (
            memoryrefget(x.x, _val(ordering), _val(bc)),
            memoryrefget(x.dx, _val(ordering), _val(bc)),
        )
    end

    memoryrefset!(x.x, value.x, _val(ordering), _val(bc))
    dx = x.dx
    memoryrefset!(dx, tangent(value.dx, zero_rdata(value.x)), _val(ordering), _val(bc))
    function lmemoryrefset_adjoint(dy)
        dvalue = increment!!(dy, rdata(memoryrefget(dx, _val(ordering), _val(bc))))
        if to_save
            memoryrefset!(x.x, old_x[][1], _val(ordering), _val(bc))
            memoryrefset!(dx, old_x[][2], _val(ordering), _val(bc))
        end
        return NoRData(), NoRData(), dvalue, NoRData(), NoRData()
    end
    return value, lmemoryrefset_adjoint
end

function isbits_lmemoryrefset!_rule(x::CoDual, value::CoDual, ordering::Val, bc::Val)
    old_x = (
        memoryrefget(x.x, _val(ordering), _val(bc)),
        memoryrefget(x.dx, _val(ordering), _val(bc)),
    )
    memoryrefset!(x.x, value.x, _val(ordering), _val(bc))
    memoryrefset!(x.dx, zero_tangent(value.x, value.dx), _val(ordering), _val(bc))

    function isbits_lmemoryrefset!_adjoint(dy)
        dvalue = increment!!(dy, rdata(memoryrefget(x.dx, _val(ordering), _val(bc))))
        memoryrefset!(x.x, old_x[1], _val(ordering), _val(bc))
        memoryrefset!(x.dx, old_x[2], _val(ordering), _val(bc))
        return NoRData(), NoRData(), dvalue, NoRData(), NoRData()
    end
    return value, isbits_lmemoryrefset!_adjoint
end

@inline function frule!!(
    ::Lifted{typeof(memoryrefset!),Nw},
    x::Lifted{<:MemoryRef,Nw},
    value::Lifted,
    ordering::Lifted{Symbol},
    boundscheck::Lifted{Bool},
) where {Nw}
    return frule!!(
        zero_lifted(Val(Nw), lmemoryrefset!),
        x,
        value,
        zero_lifted(Val(Nw), Val(primal(ordering))),
        zero_lifted(Val(Nw), Val(primal(boundscheck))),
    )
end
@inline function rrule!!(
    ::CoDual{typeof(memoryrefset!)},
    x::CoDual{<:MemoryRef{P},<:MemoryRef{V}},
    value::CoDual,
    ordering::CoDual{Symbol},
    boundscheck::CoDual{Bool},
) where {P,V}
    y, adj = rrule!!(
        zero_fcodual(lmemoryrefset!),
        x,
        value,
        zero_fcodual(Val(primal(ordering))),
        zero_fcodual(Val(primal(boundscheck))),
    )
    memoryrefset_adjoint(dy) = adj(dy)
    return y, memoryrefset_adjoint
end

# `Base._unsetindex!` clears a slot by writing nulls through pointer arithmetic sized to the
# primal's element layout, which does not match the tangent's, so unset each separately.
@is_primitive MinimalCtx Tuple{typeof(Base._unsetindex!),MemoryRef}
function frule!!(::Lifted{typeof(Base._unsetindex!)}, x::Lifted{<:MemoryRef{P}}) where {P}
    Base._unsetindex!(primal(x))
    # `_unsetindex!` leaves isbits unions and pointer-free inline elements in place.
    arrayelem = Base.datatype_arrayelem(Memory{P})
    (arrayelem == 2 || (arrayelem == 0 && Base.datatype_pointerfree(P::DataType))) &&
        return x
    Base._unsetindex!(tangent(x))
    return x
end
function rrule!!(
    f::CoDual{typeof(Base._unsetindex!)}, x::CoDual{<:MemoryRef{P},<:MemoryRef{V}}
) where {P,V}
    # `_unsetindex!` leaves isbits unions and pointer-free inline elements in place.
    arrayelem = Base.datatype_arrayelem(typeof(x.x.mem))
    if arrayelem == 2 || (arrayelem == 0 && Base.datatype_pointerfree(P::DataType))
        Base._unsetindex!(x.x) # Preserve the primal's native bounds check.
        Base._unsetindex!(x.dx)
        return x, NoPullback(f, x)
    end
    to_save = isassigned(x.x)
    old_x = Ref{Tuple{P,V}}()
    if to_save
        old_x[] = (
            memoryrefget(x.x, :not_atomic, true), memoryrefget(x.dx, :not_atomic, true)
        )
    end
    Base._unsetindex!(x.x)
    Base._unsetindex!(x.dx)

    # Pointer-free inline elements are left in place, so their cotangent passes through.
    to_restore = to_save && !isassigned(x.x)
    function _unsetindex!_pullback!!(::NoRData)
        if to_restore
            memoryrefset!(x.x, old_x[][1], :not_atomic, true)
            memoryrefset!(x.dx, old_x[][2], :not_atomic, true)
        end
        return NoRData(), NoRData()
    end
    return x, _unsetindex!_pullback!!
end

# Core.memoryrefsetonce!
# Core.memoryrefswap!
# Core.set_binding_type!

# _new_ and _new_-adjacent rules for Memory, MemoryRef, and Array.

@static if VERSION >= v"1.12-"
    @is_primitive MinimalCtx Tuple{typeof(Core.memorynew),Type{<:Memory},Int}
    function frule!!(
        ::Lifted{typeof(Core.memorynew),Nw}, ::Lifted{Type{Memory{P}},Nw}, n::Lifted{Int}
    ) where {Nw,P}
        x = Core.memorynew(Memory{P}, primal(n))
        return Lifted{Memory{P},Nw}(x, zero_dual(Val(Nw), x))
    end
    function rrule!!(
        ::CoDual{typeof(Core.memorynew)}, ::CoDual{Type{Memory{P}}}, n::CoDual{Int}
    ) where {P}
        x = Core.memorynew(Memory{P}, primal(n))
        dx = Core.memorynew(Memory{tangent_type(P)}, primal(n))
        return CoDual(x, dx), NoPullback((NoRData(), NoRData(), NoRData()))
    end
end

@is_primitive MinimalCtx Tuple{Type{<:Memory},UndefInitializer,Int}
function frule!!(
    ::Lifted{Type{Memory{P}},Nw}, ::Lifted{UndefInitializer,Nw}, n::Lifted{Int}
) where {Nw,P}
    x = Memory{P}(undef, primal(n))
    return Lifted{Memory{P},Nw}(x, zero_dual(Val(Nw), x))
end
function rrule!!(
    ::CoDual{Type{Memory{P}}}, ::CoDual{UndefInitializer}, n::CoDual{Int}
) where {P}
    x = Memory{P}(undef, primal(n))
    dx = zero_tangent_internal(x, NoCache())
    return CoDual(x, dx), NoPullback((NoRData(), NoRData(), NoRData()))
end

function rrule!!(
    ::CoDual{typeof(_new_)},
    ::CoDual{Type{MemoryRef{P}}},
    ptr_or_offset::CoDual{Ptr{Nothing}},
    mem::CoDual{Memory{P}},
) where {P}
    y = _new_(MemoryRef{P}, ptr_or_offset.x, mem.x)
    dy = if ptr_or_offset.dx == C_NULL  # zero-sized or non-mirroring tangent storage
        Core.memoryrefnew(memoryref(mem.dx), Base.memoryrefoffset(y), false)
    else
        _new_(MemoryRef{tangent_type(P)}, bitcast(Ptr{Nothing}, ptr_or_offset.dx), mem.dx)
    end
    return CoDual(y, dy), NoPullback(ntuple(_ -> NoRData(), 4))
end

function frule!!(
    ::Lifted{typeof(_new_),Nw},
    ::Lifted{Type{Array{P,N}}},
    ref::Lifted{MemoryRef{P},Nw,<:MemoryRef},
    size::Lifted{<:NTuple{N,Int}},
) where {Nw,P,N}
    y = _new_(Array{P,N}, primal(ref), primal(size))
    dy = _new_(Array{dual_type(Val(Nw), P),N}, tangent(ref), primal(size))
    return Lifted{Array{P,N},Nw}(y, dy)
end
function frule!!(
    ::Lifted{typeof(_new_),Nw},
    ::Lifted{Type{Array{P,N}}},
    ref::Lifted{MemoryRef{P},Nw,<:NDualMemoryRef},
    size::Lifted{<:NTuple{N,Int}},
) where {Nw,P,N}
    y = _new_(Array{P,N}, primal(ref), primal(size))
    # Share the ref's backing from its column onward so array/ref V mutations alias.
    flat = _new_(Vector{P}, Nfwd._column_ref(tangent(ref)), (Nw * length(y),))
    dy = NDualArray{P,Nw,N,Array{P,N}}(y, PartialsBlock(flat, (Nw, primal(size)...)))
    return Lifted{Array{P,N},Nw}(y, dy)
end
function rrule!!(
    ::CoDual{typeof(_new_)},
    ::CoDual{Type{Array{P,N}}},
    ref::CoDual{MemoryRef{P}},
    size::CoDual{<:NTuple{N,Int}},
) where {P,N}
    y = _new_(Array{P,N}, ref.x, size.x)
    dy = _new_(Array{tangent_type(P),N}, ref.dx, size.x)
    return CoDual(y, dy), NoPullback(ntuple(_ -> NoRData(), 4))
end

function frule!!(
    ::Lifted{typeof(_foreigncall_)},
    ::Lifted{Val{:jl_genericmemory_copy}},
    ::Lifted,
    ::Lifted{Tuple{Val{Any}}},
    ::Lifted{Val{0}},
    ::Lifted{Val{:ccall}},
    x::Lifted{<:Memory},
)
    return copy(x)
end
function rrule!!(
    ::CoDual{typeof(_foreigncall_)},
    ::CoDual{Val{:jl_genericmemory_copy}},
    ::CoDual,
    ::CoDual{Tuple{Val{Any}}},
    ::CoDual{Val{0}},
    ::CoDual{Val{:ccall}},
    x::CoDual{<:Memory},
)
    dx = x.dx
    dx_copy = copy(dx)
    y = CoDual(copy(x.x), dx_copy)
    function jl_genericmemory_copy_pullback(::NoRData)
        _map_if_assigned!(increment!!, dx, dx, dx_copy)
        return tuple_fill(NoRData(), Val(7))
    end
    return y, jl_genericmemory_copy_pullback
end

# getfield / lgetfield rules for Memory, MemoryRef, and Array.

function rrule!!(
    ::CoDual{typeof(lgetfield)},
    x::CoDual{<:Memory,<:Memory},
    ::CoDual{Val{name}},
    ::CoDual{Val{order}},
) where {name,order}
    y = getfield(primal(x), name, order)
    wants_length = name === 1 || name === :length
    dy = wants_length ? NoFData() : _build_tangent_ptr(x.dx.ptr, x.x, x.dx)
    return CoDual(y, dy), NoPullback(ntuple(_ -> NoRData(), 4))
end

function rrule!!(
    ::CoDual{typeof(lgetfield)},
    x::CoDual{<:MemoryRef,<:MemoryRef},
    ::CoDual{Val{name}},
    ::CoDual{Val{order}},
) where {name,order}
    y = getfield(primal(x), name, order)
    wants_offset = name === 1 || name === :ptr_or_offset
    dy = wants_offset ? _build_tangent_ptr(x.dx.ptr_or_offset, x.x.mem, x.dx.mem) : x.dx.mem
    return CoDual(y, dy), NoPullback(ntuple(_ -> NoRData(), 4))
end

function rrule!!(
    ::CoDual{typeof(lgetfield)},
    x::CoDual{<:Array,<:Array},
    ::CoDual{Val{name}},
    ::CoDual{Val{order}},
) where {name,order}
    y = getfield(primal(x), name, order)
    wants_size = name === 2 || name === :size
    dy = wants_size ? NoFData() : x.dx.ref
    return CoDual(y, dy), NoPullback(ntuple(_ -> NoRData(), 4))
end

const _MemTypes = Union{Memory,MemoryRef,DenseArray,Array}

function rrule!!(
    f::CoDual{typeof(lgetfield)}, x::CoDual{<:_MemTypes,<:_MemTypes}, name::CoDual{<:Val}
)
    y, adj = rrule!!(f, x, name, zero_fcodual(Val(:not_atomic)))
    ternary_lgetfield_adjoint(dy) = adj(dy)[1:3]
    return y, ternary_lgetfield_adjoint
end

function rrule!!(
    ::CoDual{typeof(getfield)},
    x::CoDual{<:_MemTypes,<:_MemTypes},
    name::CoDual{<:Union{Int,Symbol}},
    order::CoDual{Symbol},
)
    y, adj = rrule!!(
        zero_fcodual(lgetfield),
        x,
        zero_fcodual(Val(primal(name))),
        zero_fcodual(Val(primal(order))),
    )
    getfield_adjoint(dy) = adj(dy)
    return y, getfield_adjoint
end

function rrule!!(
    f::CoDual{typeof(getfield)},
    x::CoDual{<:_MemTypes,<:_MemTypes},
    name::CoDual{<:Union{Int,Symbol}},
)
    y, adj = rrule!!(f, x, name, zero_fcodual(:not_atomic))
    ternary_getfield_adjoint(dy) = adj(dy)[1:3]
    return y, ternary_getfield_adjoint
end

@inline function frule!!(
    ::Lifted{typeof(lsetfield!)},
    value::Lifted{<:Array,<:Any,<:Array},
    ::Lifted{Val{name}},
    x::Lifted,
) where {name}
    setfield!(primal(value), name, primal(x))
    setfield!(tangent(value), name, (name === :size || name === 2) ? primal(x) : tangent(x))
    return x
end
# Retarget the block in place so V aliases survive; growth sets `ref` and `size` separately.
@inline function frule!!(
    ::Lifted{typeof(lsetfield!),Nw},
    value::Lifted{<:Array,Nw,<:NDualArray},
    ::Lifted{Val{name},Nw},
    x::Lifted,
) where {Nw,name}
    setfield!(primal(value), name, primal(x))
    block = getfield(tangent(value), :partials_block)
    parent = getfield(block, :parent)
    if name === :size || name === 2
        setfield!(parent, :size, (Nw * prod(primal(x)),))
    else
        setfield!(parent, :ref, Nfwd._column_ref(tangent(x)))
    end
    return x
end
@inline function rrule!!(
    ::CoDual{typeof(lsetfield!)},
    value::CoDual{<:Array,<:Array},
    ::CoDual{Val{name}},
    x::CoDual,
) where {name}
    old_x = getfield(value.x, name)
    old_dx = getfield(value.dx, name)
    setfield!(value.x, name, x.x)
    setfield!(value.dx, name, (name === :size || name === 2) ? x.x : x.dx)
    function array_lsetfield!_adjoint(::NoRData)
        setfield!(value.x, name, old_x)
        setfield!(value.dx, name, old_dx)
        return NoRData(), NoRData(), NoRData(), NoRData()
    end
    return x, array_lsetfield!_adjoint
end

# Misc. other rules which are required for correctness.

@is_primitive MinimalCtx Tuple{typeof(copy),Array}
frule!!(::Lifted{typeof(copy)}, a::Lifted{<:Array}) = copy(a)
function rrule!!(::CoDual{typeof(copy)}, a::CoDual{<:Array})
    dx = tangent(a)
    dy = copy(dx)
    y = CoDual(copy(primal(a)), dy)
    function copy_pullback!!(::NoRData)
        increment!!(dx, dy)
        return NoRData(), NoRData()
    end
    return y, copy_pullback!!
end

@is_primitive MinimalCtx Tuple{typeof(fill!),Array{<:Union{UInt8,Int8}},Integer}
@is_primitive MinimalCtx Tuple{typeof(fill!),Memory{<:Union{UInt8,Int8}},Integer}
function frule!!(
    ::Lifted{typeof(fill!),Nw}, a::Lifted{<:Union{Array{V},Memory{V}},Nw}, x::Lifted
) where {Nw,V<:Union{UInt8,Int8}}
    fill!(primal(a), primal(x))
    return a
end
function rrule!!(
    ::CoDual{typeof(fill!)}, a::CoDual{T}, x::CoDual{<:Integer}
) where {V<:Union{UInt8,Int8},T<:Union{Array{V},Memory{V}}}
    pa = primal(a)
    old_value = copy(pa)
    fill!(pa, primal(x))
    function fill!_pullback!!(::NoRData)
        pa .= old_value
        return NoRData(), NoRData(), NoRData()
    end
    return a, fill!_pullback!!
end

# Test cases

function _mems()

    # Set up memory with an undefined element.
    mem_with_single_undef = Memory{Memory{Int}}(undef, 2)
    mem_with_single_undef[1] = fill!(Memory{Int}(undef, 4), 2)

    # Return a collection of test cases.
    mems = [
        (fill!(Memory{Float64}(undef, 10), 0.0)),
        (fill!(Memory{Int}(undef, 5), 1)),
        (Memory{Vector{Float64}}([randn(1), randn(3)])),
        (Memory{Vector{Float64}}(undef, 3)),
        (Memory{Any}(randn(3))),
        (mem_with_single_undef),
        (Memory{Any}(undef, 0)),
    ]
    sample_values = [1.0, 3, randn(2), randn(2), 5.0, Memory{Int}(undef, 5), nothing]
    return mems, sample_values
end

function _mem_refs()

    # Generate test cases of arbitrary length.
    mems_1, sample_values_1 = _mems()

    # Restrict to minimum length of 2.
    _mems_2, _sample_values_2 = _mems()
    inds = findall(x -> length(x) >= 2, _mems_2)
    mems_2 = _mems_2[inds]
    sample_values_2 = _sample_values_2[inds]

    # Construct memoryref test cases.
    mem_refs = vcat([memoryref(m) for m in mems_1], [memoryref(m, 2) for m in mems_2])
    return mem_refs, vcat(sample_values_1, sample_values_2)
end

function generate_data_test_cases(rng_ctor, ::Val{:memory})
    return vcat(_mems()[1], _mem_refs()[1], [randn(2), Any[]])
end

function hand_written_rule_test_cases(rng_ctor, ::Val{:memory})
    rng = rng_ctor(123)
    mems, _ = _mems()
    mem_refs, sample_mem_ref_values = _mem_refs()

    assignable_refs = Iterators.filter(
        x -> length(x[1].mem) >= Core.memoryrefoffset(x[1]),
        zip(mem_refs, sample_mem_ref_values),
    )
    test_cases = vcat(
        @static(
            if VERSION >= v"1.12-"
                [
                    (true, :stability, nothing, Core.memorynew, Memory{Float64}, 5),
                    (true, :stability, nothing, Core.memorynew, Memory{Float64}, 10),
                    (true, :stability, nothing, Core.memorynew, Memory{Int}, 5),
                ]
            else
                []
            end
        ),

        # Rules for `Memory`
        (true, :stability, nothing, Memory{Float64}, undef, 5),
        (true, :stability, nothing, Memory{Union{}}, undef, 0),
        (true, :stability, nothing, Memory{Memory{Float64}}, undef, 5),
        # Isbits elements are seeded with zero duals.
        (true, :stability, nothing, Memory{Tuple{Float64,Int}}, undef, 4),
        [(false, :stability_and_allocs, nothing, lgetfield, m, Val(:length)) for m in mems],
        [(false, :stability_and_allocs, nothing, lgetfield, m, Val(1)) for m in mems],
        [(false, :none, nothing, getfield, m, :length) for m in mems],
        [(false, :none, nothing, getfield, m, 1) for m in mems],

        # Rules for `MemoryRef`
        [
            (false, :none, nothing, memoryref_isassigned, mem_ref, :not_atomic, bc) for
            mem_ref in mem_refs for bc in [false, true]
        ],
        [
            (false, :none, nothing, memoryrefget, mem_ref, :not_atomic, bc) for
            mem_ref in filter(isassigned, mem_refs) for bc in [false, true]
        ],
        [(false, :none, nothing, memoryrefnew, mem) for mem in mems],
        [
            (false, :none, nothing, memoryrefnew, mem, 1) for
            mem in filter(x -> length(x.mem) > Core.memoryrefoffset(x), mem_refs)
        ],
        [
            (false, :none, nothing, memoryrefnew, mem, 1, bc) for
            mem in filter(x -> length(x.mem) > Core.memoryrefoffset(x), mem_refs) for
            bc in [false, true]
        ],
        if VERSION >= v"1.13-"
            [
                (false, :none, nothing, memoryrefnew, mem, length(mem), bc...) for
                mem in filter(!isempty, mems) for bc in ((), (false,), (true,))
            ]
        else
            []
        end,
        [(false, :none, nothing, memoryrefoffset, mem_ref) for mem_ref in mem_refs],
        [
            (
                false,
                :none,
                nothing,
                lmemoryrefset!,
                mem_ref,
                sample_value,
                Val(:not_atomic),
                bc,
            ) for (mem_ref, sample_value) in assignable_refs for
            bc in [Val(false), Val(true)]
        ],
        [
            (false, :none, nothing, memoryrefset!, mem_ref, sample_value, :not_atomic, bc)
            for (mem_ref, sample_value) in assignable_refs for bc in [false, true]
        ],
        [(false, :none, nothing, Base._unsetindex!, ref) for (ref, _) in assignable_refs],
        (
            false,
            :none,
            nothing,
            Base._unsetindex!,
            memoryref(
                Memory{Tuple{Float64,Vector{Float64}}}([(1.0, [2.0]), (3.0, [4.0])]), 2
            ),
        ),
        (
            false,
            :stability,
            nothing,
            unsafe_copyto!,
            randn(rng, 10).ref,
            randn(rng, 8).ref,
            5,
        ),
        (
            false,
            :stability,
            nothing,
            unsafe_copyto!,
            memoryref(randn(rng, 10).ref, 2),
            memoryref(randn(rng, 8).ref, 3),
            4,
        ),
        (
            false,
            :stability,
            nothing,
            unsafe_copyto!,
            [randn(rng, 10), randn(rng, 5)].ref,
            [randn(rng, 10), randn(rng, 3)].ref,
            2,
        ),
        (
            false,
            :none,
            nothing,
            unsafe_copyto!,
            memoryref(fill!(Memory{Any}(undef, 3), 4.0), 1),
            memoryref(Memory{Any}(undef, 2)),
            2,
        ),

        # Rules for `Array`
        (false, :stability, nothing, _new_, Vector{Float64}, randn(rng, 10).ref, (10,)),
        (
            false,
            :stability,
            nothing,
            _new_,
            Vector{Vector{Float64}},
            [randn(rng, 10), randn(rng, 5)].ref,
            (2,),
        ),
        (false, :none, nothing, _new_, Vector{Any}, [1, randn(rng, 5)].ref, (2,)),
        (false, :stability, nothing, _new_, Matrix{Float64}, randn(rng, 12).ref, (4, 3)),
        (
            false,
            :stability,
            nothing,
            _new_,
            Array{Float64,3},
            randn(rng, 12).ref,
            (4, 1, 3),
        ),
        [
            (false, :stability, nothing, lgetfield, randn(rng, 10), f) for
            f in [Val(:ref), Val(:size), Val(1), Val(2)]
        ],
        [(false, :none, nothing, getfield, randn(rng, 10), f) for f in [:ref, :size, 1, 2]],
        [
            (false, :none, nothing, getfield, [randn(rng, 2) for _ in 1:3], f) for
            f in [:ref, :size, 1, 2]
        ],
        (
            false,
            :stability_and_allocs,
            nothing,
            lsetfield!,
            randn(rng, 10),
            Val(:ref),
            randn(rng, 10).ref,
        ),
        (
            false,
            :stability_and_allocs,
            nothing,
            lsetfield!,
            randn(rng, 10),
            Val(1),
            randn(rng, 10).ref,
        ),
        (
            false,
            :none,
            nothing,
            lsetfield!,
            [randn(rng, 2) for _ in 1:3],
            Val(1),
            [randn(rng, 2) for _ in 1:3].ref,
        ),
        (
            false,
            :stability_and_allocs,
            nothing,
            lsetfield!,
            randn(rng, 10),
            Val(:size),
            (10,),
        ),
        (false, :stability_and_allocs, nothing, lsetfield!, randn(rng, 10), Val(2), (10,)),
        (false, :none, nothing, setfield!, randn(rng, 10), :ref, randn(rng, 10).ref),
        (false, :none, nothing, setfield!, randn(rng, 10), 1, randn(rng, 10).ref),
        (false, :none, nothing, setfield!, randn(rng, 10), :size, (10,)),
        (false, :none, nothing, setfield!, randn(rng, 10), 2, (10,)),
        (false, :stability, nothing, copy, randn(10)),
        (false, :stability, nothing, fill!, fill!(Memory{Int8}(undef, 5), 0), Int8(1)),
        (false, :stability, nothing, fill!, fill!(Memory{UInt8}(undef, 5), 0), UInt8(1)),
    )
    memory = Any[]
    return test_cases, memory
end

function derived_rule_test_cases(rng_ctor, ::Val{:memory})
    rng = rng_ctor(123)
    x = Memory{Float64}(randn(rng, 10))
    test_cases = Any[
        (true, :none, nothing, Array{Float64,0}, undef),
        (true, :none, nothing, Array{Float64,1}, undef, 5),
        (true, :none, nothing, Array{Float64,2}, undef, 5, 4),
        (true, :none, nothing, Array{Float64,3}, undef, 5, 4, 3),
        (true, :none, nothing, Array{Float64,4}, undef, 5, 4, 3, 2),
        (true, :none, nothing, Array{Float64,5}, undef, 5, 4, 3, 2, 1),
        (true, :none, nothing, Array{Float64,0}, undef, ()),
        (true, :none, nothing, Array{Float64,4}, undef, (2, 3, 4, 5)),
        (true, :none, nothing, Array{Float64,5}, undef, (2, 3, 4, 5, 6)),
        (false, :none, nothing, copy, Memory{Float64}(randn(5))),
        (false, :none, nothing, copy, Memory{Any}([randn(5), 5.0])),
        (false, :none, nothing, copy, randn(5, 4)),
        (false, :none, nothing, Base._deletebeg!, randn(5), 0),
        (false, :none, nothing, Base._deletebeg!, randn(5), 2),
        (false, :none, nothing, Base._deletebeg!, randn(5), 5),
        (false, :none, nothing, Base._deleteend!, randn(5), 2),
        (false, :none, nothing, Base._deleteend!, randn(5), 5),
        (false, :none, nothing, Base._deleteend!, randn(5), 0),
        (false, :none, nothing, Base._deleteend!, [(1.0, [2.0]), (3.0, [4.0])], 1),
        (false, :none, nothing, pop!, [(1.0, [2.0]), (3.0, [4.0])]),
        (
            false,
            :none,
            nothing,
            pop!,
            [TestResources.Mixed(1.0, [2.0]), TestResources.Mixed(3.0, [4.0])],
        ),
        (false, :none, nothing, Base._deletebeg!, [(1.0, [2.0]), (3.0, [4.0])], 1),
        (
            false,
            :none,
            nothing,
            Base._deleteat!,
            [(1.0, [2.0]), (3.0, [4.0]), (5.0, [6.0])],
            2,
            1,
        ),
        (false, :none, nothing, delete!, Dict(1 => (1.0, [2.0]), 2 => (3.0, [4.0])), 2),
        (false, :none, nothing, Base._deleteat!, randn(5), 2, 2),
        (false, :none, nothing, Base._deleteat!, randn(5), 1, 5),
        (false, :none, nothing, Base._deleteat!, randn(5), 5, 1),
        (false, :none, nothing, fill!, rand(Int8, 5), Int8(2)),
        (false, :none, nothing, fill!, rand(UInt8, 5), UInt8(2)),
        (false, :none, nothing, fill!, Memory{Int8}(rand(Int8, 5)), Int8(3)),
        (false, :none, nothing, fill!, Memory{UInt8}(rand(UInt8, 5)), UInt8(5)),
        (true, :none, nothing, Base._growbeg!, randn(5), 3),
        (true, :none, nothing, Base._growend!, randn(5), 3),
        (true, :none, nothing, Base._growat!, randn(5), 2, 2),
        (false, :none, nothing, sizehint!, randn(5), 10),
        # Complex growth goes through `NDualMemoryRef`.
        (
            false,
            :none,
            nothing,
            x -> (v=ComplexF64[]; push!(v, x); push!(v, 2x); sum(abs2, v)),
            ComplexF64(1.0, 2.0),
        ),
        (false, :none, nothing, unsafe_copyto!, randn(4), 2, randn(3), 1, 2),
        (
            false,
            :none,
            nothing,
            unsafe_copyto!,
            Memory{ComplexF64}(zeros(3)),
            2,
            Memory{Float64}([1, 2, 3]),
            1,
            2,
        ),
        (
            false,
            :none,
            nothing,
            unsafe_copyto!,
            [rand(3) for _ in 1:5],
            2,
            [rand(4) for _ in 1:4],
            1,
            3,
        ),
        (
            false,
            :none,
            nothing,
            unsafe_copyto!,
            Vector{Any}(undef, 5),
            2,
            Any[rand() for _ in 1:4],
            1,
            3,
        ),
        (false, :none, nothing, copyto!, randn(ComplexF64, 3), 2, randn(2), 1, 2),
        (false, :none, nothing, copyto!, randn(ComplexF64, 1, 3), randn(1, 3)),
        (false, :none, nothing, x -> unsafe_copyto!(memoryref(x, 1), memoryref(x), 3), x),
        (false, :none, nothing, x -> unsafe_copyto!(memoryref(x), memoryref(x), 3), x),
        (false, :none, nothing, x -> unsafe_copyto!(memoryref(x), memoryref(x, 2), 3), x),
        (false, :none, nothing, x -> unsafe_copyto!(memoryref(x), memoryref(x, 4), 3), x),

        # Stores and loads of pointers through a pointer into an array whose elements have no
        # tangent (#1355).
        (
            false,
            :none,
            nothing,
            (function (x)
                v = ["a", "b"]
                p = Ptr{Ptr{Cvoid}}(pointer(v, 2))
                GC.@preserve v Core.Intrinsics.atomic_pointerset(p, C_NULL, :monotonic)
                return x * length(v)
            end),
            2.0,
        ),
        (
            false,
            :none,
            nothing,
            (function (x)
                v = ["a", "b"]
                q = GC.@preserve v unsafe_load(Ptr{Ptr{Cvoid}}(pointer(v, 2)))
                return q == C_NULL ? x : 2x
            end),
            2.0,
        ),
        # Pointer loads through memory whose tangent is laid out like the primal memory, and a
        # copy that takes pointers into memory with another layout only to check for aliasing.
        (
            false,
            :none,
            (mode=ReverseMode,),
            x -> (
                v=[(x=x, n=nothing)];
                GC.@preserve v unsafe_load(Ptr{Float64}(pointer(v)))
            ),
            2.0,
        ),
        (
            false,
            :none,
            (
                mode=ForwardMode,
                throws=(; err=ArgumentError, msg="values and partials are interleaved"),
            ),
            x -> (
                v=[(x=x, n=nothing)];
                GC.@preserve v unsafe_load(Ptr{Float64}(pointer(v)))
            ),
            2.0,
        ),
        (
            false,
            :none,
            nothing,
            x -> (
                v=Ptr{UInt8}[C_NULL];
                GC.@preserve v x * length(unsafe_wrap(Array, pointer(v), 1))
            ),
            2.0,
        ),
        (false, :none, nothing, x -> (a=Any[]; append!(a, [(1, x)]); a[1][2]), 2.0),
    ]
    for p in (Any[2.0, 3.0], [2.0, 3.0]), offset in (false, true)
        v = sizehint!(copy(p), 20)
        offset && popfirst!(v)
        push!(test_cases, (false, :none, nothing, push!, v, first(v)))
        push!(test_cases, (false, :none, nothing, pushfirst!, v, first(v)))
        push!(test_cases, (false, :none, nothing, insert!, v, 2, first(v)))
    end
    function memory_pointer_copy(m)
        y = copy(m)
        y[1] = m[2]
        GC.@preserve m y unsafe_copyto!(pointer(y), pointer(m), 1)
        return y[1]
    end
    for m in (Memory{Float64}([1, 2]), Memory{Tuple{Float64,Float64}}([(1, 2), (3, 4)]))
        push!(test_cases, (false, :none, (chunk_size=1,), memory_pointer_copy, m))
    end
    for (perf, f) in (
        (:none, memoryref_across_realloc),
        (:none, memoryref_mem_across_realloc),
        (:none, memoryref_mem_projected_then_realloc),
        (:allocs, memoryref_mem_sum),
    )
        push!(test_cases, (false, perf, (mode=ForwardMode,), f, collect(1.0:4.0)))
    end
    # Growth seeded through a tuple lift: an empty or popped vector keeps its storage offset.
    for len in (0, 1)
        v = [1.0, 2.0]
        for _ in 1:(2 - len)
            popfirst!(v)
        end
        f = ax -> (push!(ax[1], ax[2]); sum(ax[1]))
        push!(test_cases, (false, :none, (mode=ForwardMode,), f, (v, 3.0)))
    end
    # Growth into primal capacity needs structural V of the same capacity and offset.
    for p in ([2, 3], [[2.0], [3.0]]), offset in (false, true)
        v = sizehint!(copy(p), 20)
        offset && popfirst!(v)
        push!(test_cases, (false, :none, nothing, push!, v, first(v)))
        p isa Vector{Int} &&
            push!(test_cases, (false, :none, nothing, insert!, v, 2, first(v)))
    end
    memory = Any[]
    return test_cases, memory
end

# A ref held across reallocation must retain OLD derivative storage (JVP 4, not 1).
function memoryref_across_realloc(v)
    r = getfield(v, :ref)
    push!(v, 0.0)
    pop!(v)
    return 3.0 * v[1] + Core.memoryrefget(Core.memoryrefnew(r, 2), :not_atomic, false)
end

# The resize follows the projection, so the block must already be pinned to old storage.
function memoryref_mem_projected_then_realloc(v)
    r = getfield(v, :ref)
    m = getfield(r, :mem)
    push!(v, 0.0)
    pop!(v)
    v[1] = 7.0 * v[1]
    return Core.memoryrefget(Core.memoryrefnew(m), :not_atomic, false)
end

# Projecting .mem must not allocate: bounds checks can project once per element.
function memoryref_mem_sum(v)
    m = getfield(getfield(v, :ref), :mem)
    r = Core.memoryrefnew(m)
    y = 0.0
    for i in 1:length(m)
        y += Core.memoryrefget(Core.memoryrefnew(r, i, false), :not_atomic, false)
    end
    return y
end

# Projecting .mem after resizing must retain old storage (derivative 1, not 7).
function memoryref_mem_across_realloc(v)
    r = getfield(v, :ref)
    push!(v, 0.0)
    pop!(v)
    v[1] = 7.0 * v[1]
    m = getfield(r, :mem)
    return Core.memoryrefget(Core.memoryrefnew(m), :not_atomic, false)
end
