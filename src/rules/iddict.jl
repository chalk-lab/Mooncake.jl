# We're going to use `IdDict`s to represent tangents for `IdDict`s.

@foldable tangent_type(::Type{<:IdDict{K,V}}) where {K,V} = IdDict{K,tangent_type(V)}

function zero_tangent_internal(d::P, dict::MaybeCache) where {P<:IdDict}
    T = tangent_type(P)
    if haskey(dict, d)
        return dict[d]::T
    else
        t = T([k => zero_tangent_internal(v, dict) for (k, v) in d])
        dict[d] = t
        return t
    end
end

function randn_tangent_internal(rng::AbstractRNG, d::P, dict::MaybeCache) where {P<:IdDict}
    T = tangent_type(P)
    if haskey(dict, d)
        return dict[d]::T
    else
        t = T([k => randn_tangent_internal(rng, v, dict) for (k, v) in d])
        dict[d] = t
        return t
    end
end

function _tangent_internal(
    x::Lifted{P,N,<:IdDict}, lane::Integer, cache::IdDict
) where {P<:IdDict,N}
    p = primal(x)
    haskey(cache, p) && return cache[p]
    t = tangent_type(P)()
    cache[p] = t
    for (k, v) in tangent(x)
        pk = p[k]
        t[k] = _tangent_internal(Lifted{typeof(pk),N}(pk, v), lane, cache)
    end
    return t
end

function tangent_dim(t::IdDict, seen::IdDict{Any,Any})
    haskey(seen, t) && return 0
    seen[t] = nothing
    return sum(v -> tangent_dim(v, seen), values(t); init=0)
end
function _basis_lifted_internal!!(v::IdDict, slots::NTuple, cursor, dict)
    haskey(dict, v) && return v
    dict[v] = v
    for k in keys(v)
        v[k] = _basis_lifted_internal!!(v[k], slots, cursor, dict)
    end
    return v
end

function increment_internal!!(c::IncCache, p::T, q::T) where {T<:IdDict}
    (p === q || haskey(c, p)) && return p
    c[p] = true
    for k in keys(p)
        p[k] = increment_internal!!(c, p[k], q[k])
    end
    return p
end
function set_to_zero_internal!!(c::SetToZeroCache, t::IdDict)
    _already_tracked!(c, t) && return t
    foreach(keys(t)) do k
        t[k] = set_to_zero_internal!!(c, t[k])
    end
    return t
end
function _scale_internal(c::MaybeCache, a::Float64, t::IdDict{K,V}) where {K,V}
    haskey(c, t) && return c[t]::IdDict{K,V}
    t′ = IdDict{K,V}()
    c[t] = t′
    for (k, v) in t
        t′[k] = _scale_internal(c, a, v)
    end
    return t′
end
function _dot_internal(c::MaybeCache, p::T, q::T) where {T<:IdDict}
    key = (p, q)
    haskey(c, key) && return c[key]::Float64
    c[key] = 0.0
    return sum(keys(p); init=0.0) do k
        _dot_internal(c, p[k], q[k])::Float64
    end
end
function _add_to_primal_internal(
    c::MaybeCache, p::IdDict{K,V}, t::IdDict{K}, unsafe::Bool
) where {K,V}
    key = (p, t, unsafe)
    haskey(c, key) && return c[key]::IdDict{K,V}
    p′ = IdDict{K,V}()
    c[key] = p′
    ks = intersect(keys(p), keys(t))
    for k in ks
        p′[k] = _add_to_primal_internal(c, p[k], t[k], unsafe)
    end
    return p′
end
function tangent_to_primal_internal!!(x::P, t, c::MaybeCache) where {P<:IdDict}
    haskey(c, x) && return c[x]::P
    @assert union(keys(x), keys(t)) == keys(x)
    c[x] = x
    for k in keys(x)
        x[k] = tangent_to_primal_internal!!(x[k], t[k], c)
    end
    return x
end
function primal_to_tangent_internal!!(t, x::P, c::MaybeCache) where {P<:IdDict}
    haskey(c, x) && return c[x]::tangent_type(P)
    @assert union(keys(t), keys(x)) == keys(t)
    c[x] = t
    for k in keys(t)
        t[k] = primal_to_tangent_internal!!(t[k], x[k], c)
    end
    return t
end
function TestUtils.populate_address_map_internal(
    m::TestUtils.AddressMap, p::IdDict, t::IdDict
)
    k = pointer_from_objref(p)
    v = pointer_from_objref(t)
    if haskey(m, k)
        @assert m[k] == v
        return m
    end
    m[k] = v
    foreach(n -> TestUtils.populate_address_map_internal(m, p[n], t[n]), keys(p))
    return m
end
function TestUtils.has_equal_data_internal(
    p::P, q::P, equal_undefs::Bool, d::IdDict{Any,Bool}
) where {P<:IdDict}
    ks = union(keys(p), keys(q))
    ks != keys(p) && return false
    return all([TestUtils.has_equal_data_internal(p[k], q[k], equal_undefs, d) for k in ks])
end

fdata_type(::Type{T}) where {T<:IdDict} = T
fdata(t::IdDict) = t
rdata_type(::Type{<:IdDict}) = NoRData
rdata(t::IdDict) = NoRData()

__verify_fdata_value(::IdDict{Any,Nothing}, p::IdDict, f::IdDict) = nothing

@foldable tangent_type(::Type{T}, ::Type{NoRData}) where {T<:IdDict} = T
tangent(f::IdDict, ::NoRData) = f

# All of the rules in here are provided in order to avoid nasty `:ccall`s, and to support
# standard built-in functionality on `IdDict`s.

@is_primitive MinimalCtx Tuple{typeof(Base.rehash!),IdDict,Any}

@foldable @inline function dual_type(::Val{N}, ::Type{IdDict{K,V}}) where {N,K,V}
    return IdDict{K,dual_type(Val(N), V)}
end
# The structural fallback would lift the internal hash table instead of the values.
for f in (:_zero_dual_internal, :_uninit_dual_internal, :_randn_dual_internal)
    rng_args = f === :_randn_dual_internal ? (:(rng::AbstractRNG),) : ()
    rng_vals = f === :_randn_dual_internal ? (:rng,) : ()
    @eval function $f(
        w::Val{N}, $(rng_args...), x::IdDict{K,V}, c::MaybeCache
    ) where {N,K,V}
        DV = dual_type(Val(N), V)
        haskey(c, x) && return c[x]::IdDict{K,DV}
        out = IdDict{K,DV}()
        c[x] = out
        for (k, v) in x
            out[k] = $f(w, $(rng_vals...), v, c)
        end
        return out
    end
end
@inline function _check_seed_size(x::IdDict, ẋ::IdDict)
    length(ẋ) == length(x) && all(k -> haskey(ẋ, k), keys(x)) && return nothing
    throw(DimensionMismatch("an `IdDict` seed must have exactly its primal's keys"))
end
# `isequal` on dicts compares mutable tangents by identity and does not terminate on a cycle.
function _seed_eq(a::IdDict, b::IdDict, seen)
    (a === b || haskey(seen, (a, b))) && return true
    seen[(a, b)] = nothing
    length(a) == length(b) || return false
    return all(k -> haskey(b, k) && _seed_eq(a[k], b[k], seen), keys(a))
end
# Register the shell before recursion to preserve aliases and terminate cycles.
function _lift_internal(x::IdDict{K,V}, ẋ::IdDict, d::IdDict) where {K,V}
    _check_seed_size(x, ẋ)
    if haskey(d, x)
        lifted, seed = d[x]::Tuple{Lifted{IdDict{K,V},1},IdDict}
        seed === ẋ || _seed_eq(seed, ẋ, IdDict{Any,Nothing}()) || _throw_conflicting_seeds()
        return lifted
    end
    DV = dual_type(Val(1), V)
    out = IdDict{K,DV}()
    lifted = Lifted{IdDict{K,V},1}(x, out)
    d[x] = (lifted, ẋ)  # `_check_seed!` would allocate for every dict, even one reached once
    for (k, v) in x
        out[k] = tangent(_lift_internal(v, ẋ[k], d))
    end
    return lifted
end

function frule!!(
    ::Lifted{typeof(Base.rehash!),Nw}, d::Lifted{<:IdDict,Nw}, newsz::Lifted
) where {Nw}
    Base.rehash!(primal(d), primal(newsz))
    Base.rehash!(tangent(d), primal(newsz))
    return d
end
function rrule!!(::CoDual{typeof(Base.rehash!)}, d::CoDual{<:IdDict}, newsz::CoDual)
    Base.rehash!(primal(d), primal(newsz))
    Base.rehash!(tangent(d), primal(newsz))
    return d, NoPullback((NoRData(), NoRData(), NoRData()))
end

# Rebuild `val`'s dual over `stored` so the primal and its dual share storage. Converting a
# dual's element type would allocate a new primal, severing it from the stored object.
@inline function _fwd_dual_over_stored(
    ::Val{N}, stored::Array{E}, val::Lifted{<:Array{T},N}
) where {N,E<:FloatOrComplex,T<:FloatOrComplex}
    out = zero_dual(Val(N), stored)
    isconcretetype(E) && isconcretetype(T) && return _copy_lanes!(out, tangent(val))
    # Otherwise a numeric union holds one dual per element: rebuild each from `val`'s lanes.
    lanes = ntuple(k -> tangent(val, k), Val(N))
    for i in eachindex(stored)
        s = stored[i]
        out[i] = tangent(lift_lanes(s, map(t -> convert(typeof(s), t[i]), lanes)))
    end
    return out
end

@is_primitive MinimalCtx Tuple{typeof(setindex!),IdDict,Any,Any}
function frule!!(
    ::Lifted{typeof(setindex!),Nw},
    d::Lifted{IdDict{K,V},Nw,IdDict{K,Vdv}},
    val::Lifted,
    key::Lifted,
) where {Nw,K,V,Vdv}
    setindex!(primal(d), primal(val), primal(key))
    # The stored slot follows convert(V, val), not val's original type.
    dslot = if Vdv == NoDual
        NoDual()
    elseif dual_type(Val(Nw), typeof(primal(val))) == NoDual
        zero_dual(Val(Nw), primal(d)[primal(key)])
    else
        stored = primal(d)[primal(key)]
        if stored === primal(val) || !ismutable(stored)
            tangent(val)
        else
            _fwd_dual_over_stored(Val(Nw), stored, val)
        end
    end
    setindex!(tangent(d), dslot, primal(key))
    return d
end
function rrule!!(::CoDual{typeof(setindex!)}, d::CoDual{IdDict{K,V}}, val, key) where {K,V}
    k = primal(key)
    restore_state = in(k, keys(primal(d)))
    if restore_state
        old_primal_val = primal(d)[k]
        old_tangent_val = tangent(d)[k]
    end

    setindex!(primal(d), primal(val), k)
    # `setindex!` above stored `convert(V, val)`, so the slot is `tangent_type(V)`. The
    # two-arg `zero_tangent` reuses `val`'s fdata to preserve aliasing for mutable values.
    dslot = if tangent_type(V) == NoTangent
        NoTangent()
    elseif tangent_type(typeof(primal(val))) == NoTangent
        zero_tangent(primal(d)[k])
    else
        zero_tangent(primal(val), tangent(val))
    end
    setindex!(tangent(d), dslot, k)

    dval = lazy_zero_rdata(primal(val))
    dkey = lazy_zero_rdata(primal(key))
    function setindex_pb!!(::NoRData)

        # Map the slot cotangent back to `val`: zero if either side is non-diff, a direct
        # increment for matched/abstract `V`, else undo the widening (`fptrunc` for floats).
        S = tangent_type(typeof(primal(val)))
        _dval = if tangent_type(V) == NoTangent || S == NoTangent
            instantiate(dval)
        elseif S <: tangent_type(V)
            increment!!(instantiate(dval), rdata(tangent(d)[k]))
        else
            # The slot holds `convert(V, val)`, a fresh object, so what accumulates there
            # reaches `val`'s fdata only by an explicit copy-back. The result is discarded
            # because every gradient carrier in fdata is mutable, so this lands in place.
            increment!!(tangent(val), convert(fdata_type(S), fdata(tangent(d)[k])))
            increment!!(instantiate(dval), convert(rdata_type(S), rdata(tangent(d)[k])))
        end

        # Restore previous state if necessary.
        if restore_state
            primal(d)[k] = old_primal_val
            tangent(d)[k] = old_tangent_val
        else
            delete!(primal(d), k)
            delete!(tangent(d), k)
        end

        return NoRData(), NoRData(), _dval, instantiate(dkey)
    end
    return d, setindex_pb!!
end

@is_primitive MinimalCtx Tuple{typeof(get),IdDict,Any,Any}
function frule!!(
    ::Lifted{typeof(get),Nw}, d::Lifted{IdDict{K,V},Nw}, key::Lifted, default::Lifted
) where {Nw,K,V}
    _key = primal(key)
    haskey(primal(d), _key) || return default
    # Use the stored type: V may be Any, which would break downstream slot dispatch.
    y = primal(d)[_key]
    return _read_lifted(Val(Nw), y, get(tangent(d), _key, NoDual()))
end
function rrule!!(
    ::CoDual{typeof(get)}, d::CoDual{IdDict{K,V}}, key::CoDual, default::CoDual
) where {K,V}
    k = primal(key)
    has_key = in(k, keys(primal(d)))
    y = has_key ? CoDual(primal(d)[k], fdata(tangent(d)[k])) : default

    dd = tangent(d)
    dkey = lazy_zero_rdata(primal(key))
    rdefault = lazy_zero_rdata(primal(default))
    function get_pb!!(dy)
        if has_key
            dd[k] = increment_rdata!!(dd[k], dy)
            _rdefault = instantiate(rdefault)
        else
            # Key absent: `y === default`, so `dy` is exactly `default`'s cotangent.
            _rdefault = dy
        end
        return NoRData(), NoRData(), instantiate(dkey), _rdefault
    end
    return y, get_pb!!
end

@is_primitive MinimalCtx Tuple{typeof(getindex),IdDict,Any}
function frule!!(
    ::Lifted{typeof(getindex),Nw}, d::Lifted{IdDict{K,V},Nw}, key::Lifted
) where {Nw,K,V}
    y = getindex(primal(d), primal(key))
    return _read_lifted(Val(Nw), y, get(tangent(d), primal(key), NoDual()))
end
function rrule!!(
    ::CoDual{typeof(getindex)}, d::CoDual{IdDict{K,V}}, key::CoDual
) where {K,V}
    k = primal(key)
    y = CoDual(getindex(primal(d), k), fdata(getindex(tangent(d), k)))
    dkey = lazy_zero_rdata(primal(key))
    dd = tangent(d)
    function getindex_pb!!(dy)
        dd[k] = increment_rdata!!(dd[k], dy)
        return NoRData(), NoRData(), instantiate(dkey)
    end
    return y, getindex_pb!!
end

@is_primitive MinimalCtx ForwardMode Tuple{
    typeof(get!),F,IdDict,Any
} where {F<:Base.Callable}
function frule!!(
    ::Dual{typeof(get!)}, default::Dual{F}, d::Dual{IdDict{K,V}}, key::Dual
) where {F<:Base.Callable,K,V}
    if haskey(primal(d), primal(key))
        return frule!!(zero_dual(getindex), d, key)
    end
    interp = get_interpreter(ForwardMode)
    value = build_frule(interp, Tuple{F})(default)
    if !(primal(value) isa V)
        convert_rule = build_frule(
            interp, Tuple{typeof(convert),Type{V},typeof(primal(value))}
        )
        value = convert_rule(zero_dual(convert), zero_dual(V), value)
    end
    frule!!(zero_dual(setindex!), d, value, key)
    return value
end

@zero_derivative MinimalCtx Tuple{typeof(length),IdDict} ForwardMode

@is_primitive MinimalCtx ForwardMode Tuple{
    typeof(iterate),Base.ValueIterator{<:IdDict},Vararg{Int}
}
function frule!!(
    ::Dual{typeof(iterate)},
    v::Dual{<:Base.ValueIterator{<:IdDict}},
    state::Vararg{Dual{Int}},
)
    entry = iterate(primal(v).dict, map(primal, state)...)
    entry === nothing && return zero_dual(nothing)
    (key, value), next = entry
    dvalue = _get_tangent_field(tangent(v), :dict)[key]
    return frule!!(zero_dual(tuple), Dual(value, dvalue), zero_dual(next))
end

for name in
    [:(:jl_idtable_rehash), :(:jl_eqtable_put), :(:jl_eqtable_get), :(:jl_eqtable_nextind)]
    @eval function frule!!(
        ::Lifted{typeof(_foreigncall_),Nw}, ::Lifted{Val{$name},Nw}, args...
    ) where {Nw}
        return unexpected_foreigncall_error($name)
    end
    @eval function rrule!!(::CoDual{typeof(_foreigncall_)}, ::CoDual{Val{$name}}, args...)
        return unexpected_foreigncall_error($name)
    end
end

@is_primitive MinimalCtx Tuple{Type{IdDict{K,V}} where {K,V}}
function frule!!(::Lifted{Type{IdDict{K,V}},Nw}) where {Nw,K,V}
    return Lifted{IdDict{K,V},Nw}(IdDict{K,V}(), IdDict{K,dual_type(Val(Nw), V)}())
end
function rrule!!(f::CoDual{Type{IdDict{K,V}}}) where {K,V}
    return CoDual(IdDict{K,V}(), IdDict{K,tangent_type(V)}()), NoPullback(f)
end

function hand_written_rule_test_cases(rng_ctor, ::Val{:iddict})
    test_cases = Any[
        (false, :stability, nothing, Base.rehash!, IdDict(true => 5.0, false => 4.0), 10),
        (false, :none, nothing, setindex!, IdDict(true => 5.0, false => 4.0), 3.0, false),
        (false, :none, nothing, setindex!, IdDict(true => 5.0), 3.0, false),
        # type-mismatched stores (typeof(val) ≠ V): non-diff/diff slots, mutable & abstract
        # values (aliasing), and a floating-point width change (fpext/fptrunc).
        (false, :none, nothing, setindex!, IdDict(:a => 1.0), 2, :b),
        # interface_only: the finite-difference perturbation would break `convert(Int, ...)`.
        (true, :none, nothing, setindex!, IdDict(:a => 1), 3.0, :b),
        (
            false,
            :none,
            nothing,
            setindex!,
            IdDict{Symbol,Vector{Float64}}(:a => [1.0, 2.0]),
            [3.0, 4.0],
            :b,
        ),
        (false, :none, nothing, setindex!, IdDict{Symbol,Any}(:a => 1.0), 2.0, :b),
        (false, :none, nothing, setindex!, IdDict{Symbol,Any}(:a => [1.0]), [2.0, 3.0], :b),
        (false, :none, nothing, setindex!, IdDict{Symbol,Float64}(:a => 1.0), 2.0f0, :b),
        # the same width change for an array, where the gradient rides fdata, not rdata
        (
            false,
            :none,
            nothing,
            setindex!,
            IdDict{Symbol,Vector{Float64}}(:a => [1.0, 2.0]),
            Float32[3.0, 4.0],
            :b,
        ),
        (
            false,
            :none,
            nothing,
            setindex!,
            IdDict{Symbol,Vector{Union{Float32,Float64}}}(:a => [1.0, 2.0f0]),
            [3.0, 4.0],
            :b,
        ),
        (false, :none, nothing, get, IdDict(true => 5.0, false => 4.0), false, 2.0),
        (false, :none, nothing, get, IdDict(true => 5.0), false, 2.0),
        (false, :none, nothing, get, IdDict(true => 5.0), false, 2.0f0),
        # `get` returning a default (absent key) whose rdata type differs from its tangent type.
        (
            false,
            :none,
            nothing,
            get,
            IdDict{Symbol,Vector{Float64}}(:a => [1.0]),
            :b,
            [2.0, 3.0],
        ),
        # interface_only: the non-differentiable default carries no derivative.
        (true, :none, nothing, get, IdDict{Symbol,Float64}(:a => 1.0), :b, 2),
        (false, :none, nothing, getindex, IdDict(true => 5.0, false => 4.0), true),
        (false, :none, nothing, getindex, IdDict{Symbol,Any}(:a => 2.0), :a),
        (false, :none, nothing, get, IdDict{Symbol,Any}(:a => 2.0), :a, 0.0),
        (
            false,
            :none,
            nothing,
            getindex,
            IdDict{Symbol,TestResources.TypeStableMutableStruct{Float64}}(
                :a => TestResources.TypeStableMutableStruct{Float64}(5.0, 4.0)
            ),
            :a,
        ),
        (false, :none, nothing, IdDict{Any,Any}),
    ]
    memory = Any[]
    return test_cases, memory
end

derived_rule_test_cases(rng_ctor, ::Val{:iddict}) = Any[], Any[]
