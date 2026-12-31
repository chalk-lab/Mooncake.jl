@inline function zero_tangent_internal(x::Array{P,N}, dict::MaybeCache) where {P,N}
    haskey(dict, x) && return dict[x]::tangent_type(typeof(x))

    zt = Array{tangent_type(P),N}(undef, size(x)...)
    dict[x] = zt
    return _map_if_assigned!(
        Base.Fix2(zero_tangent_internal, dict), zt, x
    )::Array{tangent_type(P),N}
end

function randn_tangent_internal(
    rng::AbstractRNG, x::Array{T,N}, dict::MaybeCache
) where {T,N}
    haskey(dict, x) && return dict[x]::tangent_type(typeof(x))

    dx = Array{tangent_type(T),N}(undef, size(x)...)
    dict[x] = dx
    return _map_if_assigned!(x -> randn_tangent_internal(rng, x, dict), dx, x)
end

function increment_internal!!(c::IncCache, x::T, y::T) where {P,N,T<:Array{P,N}}
    (haskey(c, x) || x === y) && return x
    c[x] = true
    return _map_if_assigned!((x, y) -> increment_internal!!(c, x, y), x, x, y)
end

function set_to_zero_internal!!(c::SetToZeroCache, x::Array)
    _already_tracked!(c, x) && return x
    return _map_if_assigned!(Base.Fix1(set_to_zero_internal!!, c), x, x)
end

function _scale_internal(c::MaybeCache, a::Float64, t::Array{T,N}) where {T,N}
    haskey(c, t) && return c[t]::Array{T,N}
    t′ = Array{T,N}(undef, size(t)...)
    c[t] = t′
    return _map_if_assigned!(t -> _scale_internal(c, a, t), t′, t)
end

function _dot_internal(c::MaybeCache, t::T, s::T) where {T<:Array}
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
    t::Array{<:Any,N}, x::Array{P,N}, c::MaybeCache
) where {P,N}
    haskey(c, x) && return c[x]::Array{tangent_type(P),N}
    c[x] = t
    return _map_if_assigned!(t, x, t) do xn, txn
        return primal_to_tangent_internal!!(txn, xn, c)
    end
end

@zero_derivative MinimalCtx Tuple{Type{<:Array{T,N}},typeof(undef),Vararg} where {T,N}
@zero_derivative MinimalCtx Tuple{Type{<:Array{T,N}},typeof(undef),Tuple{}} where {T,N}
@zero_derivative MinimalCtx Tuple{Type{<:Array{T,N}},typeof(undef),NTuple{N}} where {T,N}

# Shared vectors cannot be resized: detaching their tangent buffer loses reverse gradients.
# Julia 1.10 jl_array_t stores isshared in bit 14 after data and length.
# `lanes` scales `sz` for a partials block, which holds `lanes` entries per element.
@inline function _check_resizable(a::Vector, da::Vector{T}, sz=nothing, lanes=1) where {T}
    (iszero(Base.elsize(Vector{T})) || (isconcretetype(T) && ismutabletype(T))) &&
        return nothing
    flags = unsafe_load(Ptr{UInt16}(pointer_from_objref(da) + 2sizeof(Int)))
    iszero(flags & 0x4000) && return nothing
    return _check_shared_resizable(a, da, sz, flags, lanes)
end

@noinline function _check_shared_resizable(a, da, sz, da_flags, lanes)
    if sz !== nothing
        changes_storage = false
        for (x, requested) in ((a, sz), (da, lanes * sz))
            GC.@preserve x begin
                p = pointer_from_objref(x)
                flags = x === da ? da_flags : unsafe_load(Ptr{UInt16}(p + 2sizeof(Int)))
                offset = unsafe_load(Ptr{UInt32}(p + 2sizeof(Int) + 4))
                capacity = unsafe_load(Ptr{UInt}(p + 3sizeof(Int) + 8))
                n = max(UInt(requested), UInt(length(x)) + offset)
                # jl_array_sizehint shrinks owned buffers when over one eighth is released.
                how = flags & 0x0003
                changes_storage |=
                    n > capacity ||
                    (how in (0x0001, 0x0002) && capacity - n > capacity >> 3)
            end
        end
        changes_storage || return nothing
    end
    throw(
        ArgumentError(
            "cannot resize a $(summary(a)) on Julia 1.10: it shares memory with another " *
            "array (for example from `reshape` or `vec`); copy it before resizing",
        ),
    )
end

# Forward over reverse cannot trace the header reads.
@zero_derivative MinimalCtx Tuple{typeof(_check_resizable),Vector,Vector,Vararg}

# The storage that moves with a vector's elements, and its entries per element: a numeric
# vector's partials block is element-major, so `d` elements span `N * d` of its entries.
@inline _flat_storage(v::Array) = (v, 1)
@inline function _flat_storage(v::NDualArray{T,N}) where {T,N}
    Nfwd._check_block(v)
    return getfield(getfield(v, :partials_block), :parent), N
end

@is_primitive MinimalCtx Tuple{typeof(Base._deletebeg!),Vector,Integer}
function frule!!(
    ::Lifted{typeof(Base._deletebeg!),N}, a::Lifted{<:Vector,N}, d::Lifted{<:Integer,N}
) where {N}
    da, w = _flat_storage(tangent(a))
    _check_resizable(primal(a), da)
    Base._deletebeg!(primal(a), primal(d))
    Base._deletebeg!(da, w * primal(d))
    return zero_lifted(Val(N), nothing)
end
function rrule!!(
    ::CoDual{typeof(Base._deletebeg!)}, _a::CoDual{<:Vector}, _delta::CoDual{<:Integer}
)
    _check_resizable(primal(_a), tangent(_a))
    delta = primal(_delta)
    a = primal(_a)
    da = tangent(_a)

    a_beg = a[1:delta]
    da_beg = da[1:delta]

    Base._deletebeg!(a, delta)
    Base._deletebeg!(da, delta)

    function _deletebeg!_pb!!(::NoRData)
        splice!(a, 1:0, a_beg)
        splice!(da, 1:0, da_beg)
        return NoRData(), NoRData(), NoRData()
    end
    return zero_fcodual(nothing), _deletebeg!_pb!!
end

@is_primitive MinimalCtx Tuple{typeof(Base._deleteend!),Vector,Integer}
function frule!!(
    ::Lifted{typeof(Base._deleteend!),N}, a::Lifted{<:Vector,N}, d::Lifted{<:Integer,N}
) where {N}
    da, w = _flat_storage(tangent(a))
    _check_resizable(primal(a), da)
    Base._deleteend!(primal(a), primal(d))
    Base._deleteend!(da, w * primal(d))
    return zero_lifted(Val(N), nothing)
end
function rrule!!(
    ::CoDual{typeof(Base._deleteend!)}, _a::CoDual{<:Vector}, _delta::CoDual{<:Integer}
)
    _check_resizable(primal(_a), tangent(_a))
    # Extract data.
    a = primal(_a)
    da = tangent(_a)
    delta = primal(_delta)

    # Store the section to be cut for later.
    primal_tail = a[(end - delta + 1):end]
    tangent_tail = da[(end - delta + 1):end]

    # Cut the end off the primal and tangent.
    Base._deleteend!(a, delta)
    Base._deleteend!(da, delta)

    function _deleteend!_pb!!(::NoRData)
        Base._growend!(a, delta)
        a[(end - delta + 1):end] .= primal_tail

        Base._growend!(da, delta)
        da[(end - delta + 1):end] .= tangent_tail

        return NoRData(), NoRData(), NoRData()
    end
    return zero_fcodual(nothing), _deleteend!_pb!!
end

@is_primitive MinimalCtx Tuple{typeof(Base._deleteat!),Vector,Integer,Integer}
function frule!!(
    ::Lifted{typeof(Base._deleteat!),N},
    a::Lifted{<:Vector,N},
    i::Lifted{<:Integer,N},
    delta::Lifted{<:Integer,N},
) where {N}
    da, w = _flat_storage(tangent(a))
    _check_resizable(primal(a), da)
    Base._deleteat!(primal(a), primal(i), primal(delta))
    Base._deleteat!(da, w * (primal(i) - 1) + 1, w * primal(delta))
    return zero_lifted(Val(N), nothing)
end
function rrule!!(
    ::CoDual{typeof(Base._deleteat!)},
    _a::CoDual{<:Vector},
    _i::CoDual{<:Integer},
    _delta::CoDual{<:Integer},
)
    _check_resizable(primal(_a), tangent(_a))
    # Extract data.
    a, i, delta = map(primal, (_a, _i, _delta))
    da = tangent(_a)

    # Store the cut section for later.
    primal_mem = a[i:(i + delta - 1)]
    tangent_mem = da[i:(i + delta - 1)]

    # Run the primal.
    Base._deleteat!(a, i, delta)
    Base._deleteat!(da, i, delta)

    function _deleteat!_pb!!(::NoRData)
        splice!(a, i:(i - 1), primal_mem)
        splice!(da, i:(i - 1), tangent_mem)
        return NoRData(), NoRData(), NoRData(), NoRData()
    end

    return zero_fcodual(nothing), _deleteat!_pb!!
end

# Growing leaves garbage in new bits-type and bits-union entries; others start unassigned.
function _zero_new_tangents!(da::Vector, a::Vector{P}, inds) where {P}
    (isbitstype(P) || Base.isbitsunion(P)) || return nothing
    @inbounds for i in inds
        da[i] = zero_tangent_internal(a[i], NoCache())
    end
    return nothing
end

@is_primitive MinimalCtx Tuple{typeof(Base._growbeg!),Vector,Integer}
function frule!!(
    ::Lifted{typeof(Base._growbeg!),N}, a::Lifted{<:Vector,N}, d::Lifted{<:Integer,N}
) where {N}
    da, w = _flat_storage(tangent(a))
    _check_resizable(primal(a), da)
    Base._growbeg!(primal(a), primal(d))
    Base._growbeg!(da, w * primal(d))
    return zero_lifted(Val(N), nothing)
end
function rrule!!(
    ::CoDual{typeof(Base._growbeg!)}, _a::CoDual{<:Vector{T}}, _delta::CoDual{<:Integer}
) where {T}
    _check_resizable(primal(_a), tangent(_a))
    d = primal(_delta)
    a = primal(_a)
    da = tangent(_a)
    Base._growbeg!(a, d)
    Base._growbeg!(da, d)
    _zero_new_tangents!(da, a, 1:d)
    function _growbeg!_pb!!(::NoRData)
        Base._deletebeg!(a, d)
        Base._deletebeg!(da, d)
        return NoRData(), NoRData(), NoRData()
    end
    return zero_fcodual(nothing), _growbeg!_pb!!
end

@is_primitive MinimalCtx Tuple{typeof(Base._growend!),Vector,Integer}
function frule!!(
    ::Lifted{typeof(Base._growend!),N}, a::Lifted{<:Vector,N}, d::Lifted{<:Integer,N}
) where {N}
    da, w = _flat_storage(tangent(a))
    _check_resizable(primal(a), da)
    Base._growend!(primal(a), primal(d))
    Base._growend!(da, w * primal(d))
    return zero_lifted(Val(N), nothing)
end
function rrule!!(
    ::CoDual{typeof(Base._growend!)}, _a::CoDual{<:Vector}, _delta::CoDual{<:Integer}
)
    _check_resizable(primal(_a), tangent(_a))
    d = primal(_delta)
    a = primal(_a)
    da = tangent(_a)
    Base._growend!(a, d)
    Base._growend!(da, d)
    _zero_new_tangents!(da, a, (length(a) - d + 1):length(a))
    function _growend!_pullback!!(::NoRData)
        Base._deleteend!(a, d)
        Base._deleteend!(da, d)
        return NoRData(), NoRData(), NoRData()
    end
    return zero_fcodual(nothing), _growend!_pullback!!
end

@is_primitive MinimalCtx Tuple{typeof(Base._growat!),Vector,Integer,Integer}
function frule!!(
    ::Lifted{typeof(Base._growat!),N},
    a::Lifted{<:Vector,N},
    i::Lifted{<:Integer,N},
    d::Lifted{<:Integer,N},
) where {N}
    da, w = _flat_storage(tangent(a))
    _check_resizable(primal(a), da)
    Base._growat!(primal(a), primal(i), primal(d))
    Base._growat!(da, w * (primal(i) - 1) + 1, w * primal(d))
    return zero_lifted(Val(N), nothing)
end
function rrule!!(
    ::CoDual{typeof(Base._growat!)},
    _a::CoDual{<:Vector},
    _i::CoDual{<:Integer},
    _delta::CoDual{<:Integer},
)
    _check_resizable(primal(_a), tangent(_a))
    # Extract data.
    a, i, delta = map(primal, (_a, _i, _delta))
    da = tangent(_a)

    # Run the primal.
    Base._growat!(a, i, delta)
    Base._growat!(da, i, delta)
    _zero_new_tangents!(da, a, i:(i + delta - 1))

    function _growat!_pb!!(::NoRData)
        deleteat!(a, i:(i + delta - 1))
        deleteat!(da, i:(i + delta - 1))
        return NoRData(), NoRData(), NoRData(), NoRData()
    end
    return zero_fcodual(nothing), _growat!_pb!!
end

@is_primitive MinimalCtx Tuple{typeof(sizehint!),Vector,Integer}
function frule!!(
    ::Lifted{typeof(sizehint!),N}, x::Lifted{<:Vector,N}, sz::Lifted{<:Integer,N}
) where {N}
    dx, w = _flat_storage(tangent(x))
    _check_resizable(primal(x), dx, primal(sz), w)
    sizehint!(primal(x), primal(sz))
    sizehint!(dx, w * primal(sz))
    return x
end
function rrule!!(f::CoDual{typeof(sizehint!)}, x::CoDual{<:Vector}, sz::CoDual{<:Integer})
    _check_resizable(primal(x), tangent(x), primal(sz))
    sizehint!(primal(x), primal(sz))
    sizehint!(tangent(x), primal(sz))
    return x, NoPullback(f, x, sz)
end

function _tangent_array_ptr(x::Array, dx::Array{V}) where {V}
    dx_ptr = ccall(:jl_array_ptr, Ptr{V}, (Any,), dx)
    return bitcast(Ptr{V}, _build_tangent_ptr(dx_ptr, x, dx))
end

# Element-major lane partials have stride N, which a raw pointer cannot retain.
function frule!!(
    ::Lifted{typeof(_foreigncall_),N},
    ::Lifted{Val{:jl_array_ptr},N},
    ::Lifted{Val{Ptr{T}},N},
    ::Lifted{Tuple{Val{Any}},N},
    ::Lifted, # nreq
    ::Lifted, # calling convention
    a::Lifted{Array{T,D},N,<:NDualArray{T,N,D,Array{T,D}}},
) where {N,T<:FloatOrComplex,D}
    y = ccall(:jl_array_ptr, Ptr{T}, (Any,), primal(a))
    Nfwd._check_block(tangent(a))
    block_parent = getfield(getfield(tangent(a), :partials_block), :parent)
    dy = N == 1 ? ccall(:jl_array_ptr, Ptr{T}, (Any,), block_parent) : Ptr{T}(C_NULL)
    return Lifted{Ptr{T},N}(y, ntuple(_ -> dy, Val(N)))
end
# Element-wise arrays yield one Ptr{E}; non-differentiable ones prove their pointers cannot
# address partials.
function frule!!(
    ::Lifted{typeof(_foreigncall_),N},
    ::Lifted{Val{:jl_array_ptr},N},
    ::Lifted{Val{Ptr{P}},N},
    ::Lifted{Tuple{Val{Any}},N},
    ::Lifted, # nreq
    ::Lifted, # calling convention
    a::Lifted{<:Array,N,<:Array{E}},
) where {P,E,N}
    y = ccall(:jl_array_ptr, Ptr{P}, (Any,), primal(a))
    E === NoDual && return _read_lifted(Val(N), y, Ptr{NoTangent}(C_NULL))
    return _read_lifted(Val(N), y, ccall(:jl_array_ptr, Ptr{E}, (Any,), tangent(a)))
end
function rrule!!(
    ::CoDual{typeof(_foreigncall_)},
    ::CoDual{Val{:jl_array_ptr}},
    ::CoDual{Val{Ptr{T}}},
    ::CoDual{Tuple{Val{Any}}},
    ::CoDual, # nreq
    ::CoDual, # calling convention
    a::CoDual{<:Array{T},<:Array{V}},
) where {T,V}
    y = CoDual(
        ccall(:jl_array_ptr, Ptr{T}, (Any,), primal(a)),
        _tangent_array_ptr(primal(a), tangent(a)),
    )
    return y, NoPullback(ntuple(_ -> NoRData(), 7))
end

@is_primitive MinimalCtx Tuple{
    typeof(unsafe_copyto!),Array{T},Any,Array{T},Any,Any
} where {T}
@is_primitive MinimalCtx ForwardMode Tuple{
    typeof(unsafe_copyto!),Array{Any},Any,Array,Any,Any
}
function frule!!(
    ::Lifted{typeof(unsafe_copyto!),N},
    dest::Lifted{<:Array{T},N,<:NDualArray},
    doffs::Lifted,
    src::Lifted{<:Array{T},N,<:NDualArray},
    soffs::Lifted,
    n::Lifted,
) where {N,T}
    _n = primal(n)
    ddest, _ = _flat_storage(tangent(dest))
    dsrc, _ = _flat_storage(tangent(src))
    Base.unsafe_copyto!(primal(dest), primal(doffs), primal(src), primal(soffs), _n)
    Base.unsafe_copyto!(
        ddest, N * (primal(doffs) - 1) + 1, dsrc, N * (primal(soffs) - 1) + 1, N * _n
    )
    return dest
end
function frule!!(
    ::Lifted{typeof(unsafe_copyto!),N},
    dest::Lifted{<:Array,N,<:Array},
    doffs::Lifted,
    src::Lifted{<:Array,N},
    soffs::Lifted,
    n::Lifted,
) where {N}
    _n = primal(n)
    _fence_inline_store(eltype(tangent(dest)))
    Base.unsafe_copyto!(primal(dest), primal(doffs), primal(src), primal(soffs), _n)
    copyto!(tangent(dest), primal(doffs), tangent(src), primal(soffs), _n)
    return dest
end
function rrule!!(
    ::CoDual{typeof(unsafe_copyto!)},
    dest::CoDual{<:Array{T}},
    doffs::CoDual,
    src::CoDual{<:Array{T}},
    soffs::CoDual,
    n::CoDual,
) where {T}
    _n = primal(n)

    # Record values that will be overwritten.
    _doffs = primal(doffs)
    dest_idx = _doffs:(_doffs + _n - 1)
    _soffs = primal(soffs)
    pdest = primal(dest)
    ddest = tangent(dest)
    dest_copy = pdest[dest_idx]
    ddest_copy = ddest[dest_idx]

    # Run primal computation.
    dsrc = tangent(src)
    unsafe_copyto!(primal(dest), _doffs, primal(src), _soffs, _n)
    unsafe_copyto!(tangent(dest), _doffs, dsrc, _soffs, _n)

    function unsafe_copyto_pb!!(::NoRData)
        unsafe_copyto!(pdest, first(dest_idx), dest_copy, 1, _n)
        dptr, sptr = pointer(ddest, first(dest_idx)), pointer(dsrc, _soffs)
        overlap = max(dptr, sptr) - min(dptr, sptr) < _n * Base.elsize(ddest)
        # Overlapping ranges require restoring ddest before accumulating into dsrc.
        overlap && _swap_array_entries!(ddest, ddest_copy, dest_idx)

        src_idx = _soffs:(_soffs + _n - 1)
        @inbounds for (i, s) in enumerate(src_idx)
            if isassigned(dsrc, s)
                dsrc[s] = increment!!(dsrc[s], overlap ? ddest_copy[i] : ddest[dest_idx[i]])
            end
        end
        overlap || unsafe_copyto!(ddest, first(dest_idx), ddest_copy, 1, _n)

        return NoRData(), NoRData(), NoRData(), NoRData(), NoRData(), NoRData()
    end

    return dest, unsafe_copyto_pb!!
end

# Forward only: the derived rule copies through raw `jl_array_ptr` pointers.
@is_primitive MinimalCtx ForwardMode Tuple{
    typeof(complex),Array{P,D}
} where {P<:IEEEFloat,D}
function frule!!(
    ::Lifted{typeof(complex),N}, x::Lifted{Array{P,D},N,<:NDualArray}
) where {N,P<:IEEEFloat,D}
    y = complex(primal(x))
    blk = getfield(tangent(x), :partials_block)
    new_block = PartialsBlock(complex.(getfield(blk, :parent)), getfield(blk, :dims))
    return Lifted{typeof(y),N}(y, NDualArray{Complex{P},N,D,typeof(y)}(y, new_block))
end

Base.@propagate_inbounds function frule!!(
    ::Lifted{typeof(Core.arrayref),Nw},
    inbounds::Lifted{Bool,Nw},
    x::Lifted{Array{T,D},Nw,<:NDualArray},
    inds::Vararg{Lifted{Int,Nw},M},
) where {Nw,T,D,M}
    _inds = tuple_map(primal, inds)
    y = arrayref(primal(inbounds), primal(x), _inds...)
    return Lifted{T,Nw}(y, tangent(x)[_inds...])
end
Base.@propagate_inbounds function frule!!(
    ::Lifted{typeof(Core.arrayref),Nw},
    inbounds::Lifted{Bool,Nw},
    x::Lifted{<:Array,Nw,<:Array},
    inds::Vararg{Lifted{Int,Nw},M},
) where {Nw,M}
    _inds = tuple_map(primal, inds)
    y = arrayref(primal(inbounds), primal(x), _inds...)
    _check_field_storage(primal(x), tangent(x))
    v = tangent(x)
    # `resize!` leaves new entries of `v` unset, but not those of an inline-stored union.
    isassigned(v, _inds...) || return _read_fresh(Val(Nw), y)
    return _read_lifted(Val(Nw), y, arrayref(primal(inbounds), v, _inds...))
end
Base.@propagate_inbounds function rrule!!(
    ::CoDual{typeof(Core.arrayref)},
    checkbounds::CoDual{Bool},
    x::CoDual{<:Array},
    inds::Vararg{CoDual{Int},N},
) where {N}

    # Convert to linear indices to reduce amount of data required on the reverse-pass, to
    # avoid converting from cartesian to linear indices multiple times, and to perform a
    # bounds check if required by the calling context.
    lin_inds = LinearIndices(size(primal(x)))[tuple_map(primal, inds)...]

    dx = tangent(x)
    function arrayref_pullback!!(dy)
        new_tangent = increment_rdata!!(arrayref(false, dx, lin_inds), dy)
        arrayset(false, dx, new_tangent, lin_inds)
        return NoRData(), NoRData(), NoRData(), ntuple(_ -> NoRData(), N)...
    end
    _y = arrayref(false, primal(x), lin_inds)
    dy = fdata(arrayref(false, tangent(x), lin_inds))
    return CoDual(_y, dy), arrayref_pullback!!
end

function frule!!(
    ::Lifted{typeof(Core.arrayset),Nw},
    inbounds::Lifted{Bool,Nw},
    A::Lifted{<:Array,Nw},
    v::Lifted,
    inds::Vararg{Lifted{Int,Nw},M},
) where {Nw,M}
    _inds = tuple_map(primal, inds)
    _fence_inline_store(eltype(tangent(A)))
    Core.arrayset(primal(inbounds), primal(A), primal(v), _inds...)
    # An `NDualArray` writes the lanes of `v` into its partials block.
    tangent(A)[_inds...] = tangent(v)
    return A
end
function rrule!!(
    ::CoDual{typeof(Core.arrayset)},
    inbounds::CoDual{Bool},
    A::CoDual{<:Array{P},TdA},
    v::CoDual,
    inds::CoDual{Int}...,
) where {P,V,TdA<:Array{V}}
    _inbounds = primal(inbounds)
    _inds = map(primal, inds)

    if isbitstype(P)
        return isbits_arrayset_rrule(_inbounds, _inds, A, v)
    end

    to_save = isassigned(primal(A), _inds...)
    old_A = Ref{Tuple{P,V}}()
    if to_save
        old_A[] = (
            arrayref(_inbounds, primal(A), _inds...),
            arrayref(_inbounds, tangent(A), _inds...),
        )
    end

    arrayset(_inbounds, primal(A), primal(v), _inds...)
    dA = tangent(A)
    arrayset(_inbounds, dA, tangent(tangent(v), zero_rdata(primal(v))), _inds...)
    function arrayset_pullback!!(::NoRData)
        dv = rdata(arrayref(_inbounds, dA, _inds...))
        if to_save
            arrayset(_inbounds, primal(A), old_A[][1], _inds...)
            arrayset(_inbounds, dA, old_A[][2], _inds...)
        end
        return NoRData(), NoRData(), NoRData(), dv, tuple_map(_ -> NoRData(), _inds)...
    end
    return A, arrayset_pullback!!
end

function isbits_arrayset_rrule(
    boundscheck, _inds, A::CoDual{<:Array{P},TdA}, v::CoDual{P}
) where {P,V,TdA<:Array{V}}

    # Convert to linear indices
    lin_inds = LinearIndices(size(primal(A)))[_inds...]

    old_A = (arrayref(false, primal(A), lin_inds), arrayref(false, tangent(A), lin_inds))
    arrayset(false, primal(A), primal(v), lin_inds)

    _A = primal(A)
    dA = tangent(A)
    arrayset(false, dA, zero_tangent(primal(v), tangent(v)), lin_inds)
    ninds = Val(length(_inds))
    function isbits_arrayset_pullback!!(::NoRData)
        dv = rdata(arrayref(false, dA, lin_inds))
        arrayset(false, _A, old_A[1], lin_inds)
        arrayset(false, dA, old_A[2], lin_inds)
        return NoRData(), NoRData(), NoRData(), dv, tuple_fill(NoRData(), ninds)...
    end
    return A, isbits_arrayset_pullback!!
end

function frule!!(::Lifted{typeof(Core.arraysize),N}, X::Lifted, dim::Lifted) where {N}
    return zero_lifted(Val(N), Core.arraysize(primal(X), primal(dim)))
end
function rrule!!(f::CoDual{typeof(Core.arraysize)}, X, dim)
    return zero_fcodual(Core.arraysize(primal(X), primal(dim))), NoPullback(f, X, dim)
end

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

function _copy_dict_tangent(d::Dict, mt::MutableDual)
    t = getfield(mt, :fields)
    new_fields = typeof(t)((
        _copy_dict_field_v(d.slots, t.slots),
        _copy_dict_field_v(d.keys, t.keys),
        _copy_dict_field_v(d.vals, t.vals),
        tuple_fill(NoDual(), Val(5))...,
    ))
    return MutableDual(new_fields)
end
# Rebind float-array V to the copied primal; shallow-copy element-wise V so
# its elements alias the shallow-shared keys/values, matching Base.copy(::Dict).
function _copy_dict_field_v(new_arr, v::NDualArray)
    typeof(v)(new_arr, copy(getfield(v, :partials_block)))
end
_copy_dict_field_v(::Any, v::AbstractArray) = copy(v)

@is_primitive MinimalCtx Tuple{typeof(fill!),Array{<:Union{UInt8,Int8}},Integer}
function frule!!(
    ::Lifted{typeof(fill!),N}, a::Lifted{<:Array{<:Union{UInt8,Int8}},N}, x::Lifted
) where {N}
    fill!(primal(a), primal(x))
    return a
end
function rrule!!(
    ::CoDual{typeof(fill!)}, a::CoDual{T}, x::CoDual{<:Integer}
) where {V<:Union{UInt8,Int8},T<:Array{V}}
    pa = primal(a)
    old_value = copy(pa)
    fill!(pa, primal(x))
    function fill!_pullback!!(::NoRData)
        pa .= old_value
        return NoRData(), NoRData(), NoRData()
    end
    return a, fill!_pullback!!
end

function hand_written_rule_test_cases(rng_ctor, ::Val{:array_legacy})
    _x = Ref(5.0)
    _dx = randn_tangent(Xoshiro(123456), _x)

    _a, _da = randn(5), randn(5)
    _b, _db = randn(4), randn(4)

    test_cases = Any[

        # Old foreigncall wrappers.
        (true, :stability, nothing, Array{Float64,0}, undef),
        (true, :stability, nothing, Array{Float64,1}, undef, 5),
        (true, :stability, nothing, Vector{Union{}}, undef, 0),
        (true, :stability, nothing, Array{Float64,2}, undef, 5, 4),
        (true, :stability, nothing, Array{Float64,3}, undef, 5, 4, 3),
        (true, :stability, nothing, Array{Float64,4}, undef, 5, 4, 3, 2),
        (true, :stability, nothing, Array{Float64,5}, undef, 5, 4, 3, 2, 1),
        (true, :stability, nothing, Array{Float64,0}, undef, ()),
        (true, :stability, nothing, Array{Float64,4}, undef, (2, 3, 4, 5)),
        (true, :stability, nothing, Array{Float64,5}, undef, (2, 3, 4, 5, 6)),
        (false, :stability, nothing, copy, randn(5, 4)),
        (false, :stability, nothing, Base._deletebeg!, randn(5), 0),
        (false, :stability, nothing, Base._deletebeg!, randn(5), 2),
        (false, :stability, nothing, Base._deletebeg!, randn(5), 5),
        (false, :stability, nothing, Base._deleteend!, randn(5), 2),
        (false, :stability, nothing, Base._deleteend!, randn(5), 5),
        (false, :stability, nothing, Base._deleteend!, randn(5), 0),
        (false, :stability, nothing, Base._deleteat!, randn(5), 2, 2),
        (false, :stability, nothing, Base._deleteat!, randn(5), 1, 5),
        (false, :stability, nothing, Base._deleteat!, randn(5), 5, 1),
        (false, :stability, nothing, fill!, rand(Int8, 5), Int8(2)),
        (false, :stability, nothing, fill!, rand(UInt8, 5), UInt8(2)),
        (true, :stability, nothing, Base._growbeg!, randn(5), 3),
        (true, :stability, nothing, Base._growend!, randn(5), 3),
        (true, :stability, nothing, Base._growat!, randn(5), 2, 2),
        (false, :stability, nothing, sizehint!, randn(5), 10),
        # Complex vectors check that the frules cover the whole `@is_primitive`.
        (false, :stability, nothing, Base._deletebeg!, randn(ComplexF64, 5), 2),
        (false, :stability, nothing, Base._deleteat!, randn(ComplexF64, 5), 2, 2),
        (false, :stability, nothing, sizehint!, randn(ComplexF64, 5), 10),
        (false, :stability, nothing, unsafe_copyto!, randn(4), 2, randn(3), 1, 2),
        (false, :none, nothing, unsafe_copyto!, [0.0], 1, fill(2.0), 1, 1),
        (
            false,
            :stability,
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
        (
            false,
            :none,
            nothing,
            unsafe_copyto!,
            fill!(Vector{Any}(undef, 3), 4.0),
            1,
            Vector{Any}(undef, 2),
            1,
            2,
        ),
        (
            true,
            :none,
            (skip_chunked=true,),
            _foreigncall_,
            Val(:jl_array_ptr),
            Val(Ptr{Float64}),
            (Val(Any),),
            Val(0), # nreq
            Val(:ccall), # calling convention
            randn(5),
        ),

        # Old builtins.
        (false, :stability, nothing, IntrinsicsWrappers.arraylen, randn(10)),
        (false, :stability, nothing, IntrinsicsWrappers.arraylen, randn(10, 7)),
        (false, :stability, nothing, Base.arrayref, true, randn(5), 1),
        (false, :stability, nothing, Base.arrayref, false, randn(4), 1),
        (false, :stability, nothing, Base.arrayref, true, randn(5, 4), 1, 1),
        (false, :stability, nothing, Base.arrayref, false, randn(5, 4), 5, 4),
        (false, :stability, nothing, Base.arrayref, true, randn(5, 4), 1),
        (false, :stability, nothing, Base.arrayref, false, randn(5, 4), 5),
        (false, :stability, nothing, Base.arrayref, false, [1, 2, 3], 1),
        (false, :stability, nothing, Base.arrayset, false, [1, 2, 3], 4, 2),
        (false, :stability, nothing, Base.arrayset, false, randn(5), 4.0, 3),
        (false, :stability, nothing, Base.arrayset, false, randn(5, 4), 3.0, 1, 3),
        (false, :stability, nothing, Base.arrayset, true, randn(5), 4.0, 3),
        (false, :stability, nothing, Base.arrayset, true, randn(5, 4), 3.0, 1, 3),
        (
            false,
            :stability,
            nothing,
            Base.arrayset,
            false,
            [randn(3) for _ in 1:5],
            randn(4),
            1,
        ),
        (
            false,
            :stability,
            nothing,
            Base.arrayset,
            true,
            [(5.0, rand(1))],
            (4.0, rand(1)),
            1,
        ),
        (
            false,
            :stability,
            nothing,
            Base.arrayset,
            false,
            setindex!(Vector{Vector{Float64}}(undef, 3), randn(3), 1),
            randn(4),
            1,
        ),
        (
            false,
            :stability,
            nothing,
            Base.arrayset,
            false,
            setindex!(Vector{Vector{Float64}}(undef, 3), randn(3), 2),
            randn(4),
            1,
        ),
        (false, :stability, nothing, Core.arraysize, randn(5, 4, 3), 2),
        (false, :stability, nothing, Core.arraysize, randn(5, 4, 3, 2, 1), 100),
        (false, :none, (mode=ForwardMode,), complex, randn(3)),
    ]
    memory = Any[_x, _dx, _a, _da, _b, _db]
    # Arrays grown or filled by a call without a derivative have no partials to read.
    grown = zero_lifted(Val(1), [1.0])
    push!(primal(grown), 2.0)
    filled = zero_lifted(Val(1), Vector{Vector{Float64}}(undef, 1))
    primal(filled)[1] = [1.0]
    throws = (; err=ArgumentError, msg="no longer matches its forward derivative storage")
    opts = (; mode=ForwardMode, chunk_size=1, throws)
    push!(test_cases, (false, :none, opts, unsafe_copyto!, zeros(2), 1, grown, 1, 2))
    push!(test_cases, (false, :none, opts, Base.arrayref, true, filled, 1))
    return test_cases, memory
end

function derived_rule_test_cases(rng_ctor, ::Val{:array_legacy})
    unsafe_copyto_overlap_tester(x, doffs, soffs, n) = unsafe_copyto!(x, doffs, x, soffs, n)
    test_cases = Any[
        (
            false,
            :none,
            (skip_chunked=true,),
            Base._unsafe_copyto!,
            fill!(Matrix{Real}(undef, 5, 4), 1.0),
            3,
            randn(10),
            2,
            4,
        ),
        (false, :none, nothing, copyto!, randn(ComplexF64, 3), 2, randn(2), 1, 2),
        (false, :none, nothing, copyto!, randn(ComplexF64, 1, 3), randn(1, 3)),
        (false, :none, nothing, unsafe_copyto_overlap_tester, randn(4), 1, 1, 4),
        (false, :none, nothing, unsafe_copyto_overlap_tester, randn(4), 2, 1, 3),
        (false, :none, nothing, unsafe_copyto_overlap_tester, randn(4), 1, 2, 3),
        (false, :none, nothing, unsafe_copyto_overlap_tester, randn(4), 3, 1, 2),
        (false, :none, nothing, unsafe_copyto_overlap_tester, randn(4), 1, 3, 2),
    ]
    # Resizing one header of a block shared with another detaches it from the other's partials.
    resize_shared(f, x, args) = f(vec(reshape(x, 1, 2)), args...)
    for (f, args) in
        ((Base._growbeg!, (1,)), (Base._deleteat!, (2, 1)), (sizehint!, (100,)))
        opts = (throws=(; msg="shares memory with another array"), mode=ForwardMode)
        push!(test_cases, (false, :none, opts, resize_shared, f, [2.0, 3.0], args))
    end
    return test_cases, Any[]
end
