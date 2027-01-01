module MooncakeFunctionWrappersExt

using Random
using Mooncake: Mooncake
using FunctionWrappers: FunctionWrapper
import Mooncake:
    TestUtils,
    _basis_lifted_internal!!,
    _lift_internal,
    _randn_dual_internal,
    _tangent_internal,
    _uninit_dual_internal,
    _zero_dual_internal,
    _add_to_primal_internal,
    tangent_to_primal_internal!!,
    primal_to_tangent_internal!!,
    _dot_internal,
    _scale_internal,
    __verify_fdata_value,
    fdata,
    has_equal_data_internal,
    increment_internal!!,
    randn_tangent_internal,
    set_to_zero_internal!!,
    zero_tangent_internal,
    build_frule,
    build_rrule,
    dual_type,
    fcodual_type,
    fdata_type,
    frule!!,
    get_interpreter,
    increment_rdata!!,
    lifted_type,
    primal,
    pullback_type,
    rdata_type,
    tangent,
    tangent_type,
    to_cr_tangent,
    rdata,
    rrule!!,
    zero_tangent,
    @foldable,
    @is_primitive,
    CoDual,
    ForwardMode,
    IncCache,
    Lifted,
    MaybeCache,
    MinimalCtx,
    NoRData,
    SetToZeroCache,
    Stack

# Tangent type for FunctionWrapper. Also serves as fdata since FunctionWrapper is mutable.
# Fields:
# - fwds_wrapper: reverse-mode forward pass (OpaqueClosure capturing rrule)
# - dobj_ref: tangent of the wrapped callable
mutable struct FunctionWrapperTangent{Tfwds_oc}
    fwds_wrapper::Tfwds_oc
    dobj_ref::Ref
end

# Forward value: `frule_wrapper` captures `dobj_ref`, which holds the callable's `Lifted`.
mutable struct FunctionWrapperDual{N,Tfrule_oc}
    frule_wrapper::Tfrule_oc
    dobj_ref::Ref
end

# Derivative storage belongs to the callable it was built for.
@inline function _check_callable(fw, obj::P) where {P}
    ref = fw.obj
    ref isa Base.RefValue{P} && ref[] === obj && return nothing
    throw(
        ArgumentError(
            "cannot rebind FunctionWrapper storage to a different callable; " *
            "use lift, or prepare a new cache, with the new primal",
        ),
    )
end

function _construct_rrule_types(R, A)
    # Convert signature into a tuple of types.
    primal_arg_types = (A.parameters...,)

    # Signature and OpaqueClosure type for reverse pass.
    rvs_sig = Tuple{rdata_type(tangent_type(R))}
    primal_rdata_sig = Tuple{map(rdata_type ∘ tangent_type, primal_arg_types)...}
    pb_ret_type = Tuple{NoRData,primal_rdata_sig.parameters...}
    rvs_oc_type = Core.OpaqueClosure{rvs_sig,pb_ret_type}

    # Signature and OpaqueClosure type for forwards pass.
    fwd_sig = Tuple{FunctionWrapper{R,A},map(fcodual_type, primal_arg_types)...}
    fwd_oc_type = Core.OpaqueClosure{fwd_sig,Tuple{fcodual_type(R),rvs_oc_type}}
    return fwd_oc_type, rvs_oc_type, fwd_sig, rvs_sig
end

function _construct_frule_types(R, A, ::Val{N}) where {N}
    # Convert signature into a tuple of types.
    primal_arg_types = (A.parameters...,)

    # Signature and OpaqueClosure type for forward pass.
    fwd_sig = Tuple{
        FunctionWrapper{R,A},map(P -> lifted_type(Val(N), P), primal_arg_types)...
    }
    fwd_ret_type = lifted_type(Val(N), R)
    fwd_oc_type = Core.OpaqueClosure{fwd_sig,fwd_ret_type}
    return fwd_oc_type, fwd_sig, fwd_ret_type
end

@foldable function tangent_type(::Type{FunctionWrapper{R,A}}) where {R,A<:Tuple}
    rrule_oc_type = _construct_rrule_types(R, A)[1]
    return FunctionWrapperTangent{rrule_oc_type}
end
@foldable function dual_type(::Val{N}, ::Type{FunctionWrapper{R,A}}) where {N,R,A<:Tuple}
    return FunctionWrapperDual{N,_construct_frule_types(R, A, Val(N))[1]}
end

function Mooncake.tangent_dim(t::FunctionWrapperTangent, seen::IdDict{Any,Any})
    haskey(seen, t) && return 0
    seen[t] = nothing
    return Mooncake.tangent_dim(t.dobj_ref[], seen)
end
function _basis_lifted_internal!!(v::FunctionWrapperDual, slots::NTuple, cursor, dict)
    haskey(dict, v) && return v
    dict[v] = v
    v.dobj_ref[] = _basis_lifted_internal!!(v.dobj_ref[], slots, cursor, dict)
    return v
end
function _lift_internal(
    x::FunctionWrapper{R,A}, ẋ::FunctionWrapperTangent, d::IdDict
) where {R,A}
    Mooncake._check_seed!(d, x, 0, ẋ)
    haskey(d, x) && return d[x]::lifted_type(Val(1), typeof(x))
    v = _function_wrapper_dual(R, A, _lift_internal(x.obj[], ẋ.dobj_ref[], d))
    return d[x] = Lifted{typeof(x),1}(x, v)
end
function _tangent_internal(
    x::Lifted{FunctionWrapper{R,A},N}, lane::Integer, cache::IdDict
) where {R,A,N}
    haskey(cache, primal(x)) && return cache[primal(x)]
    slot = tangent(x).dobj_ref[]
    t, _ = _function_wrapper_tangent(
        R, primal(slot), A, _tangent_internal(slot, lane, cache)
    )
    return cache[primal(x)] = t
end

# A prepared cache's tangent fits when its callable's does, which `dobj_ref` hides.
function Mooncake._is_reusable_tangent(
    seen::IdDict{Any,Any}, p::FunctionWrapper, t::FunctionWrapperTangent, exact::Bool
)
    sig = Tuple{IdDict{Any,Any},Any,Any,Bool}
    return invoke(Mooncake._is_reusable_tangent, sig, seen, p, t, exact) &&
           Mooncake._is_reusable_tangent(seen, p.obj[], t.dobj_ref[], exact)
end

# The compiled closures hold no derivatives, so tangents agree when their callables' do.
function Mooncake._seed_eq(a::FunctionWrapperTangent, b::FunctionWrapperTangent, seen)
    return Mooncake._seed_eq(a.dobj_ref[], b.dobj_ref[], seen)
end

import .TestUtils: has_equal_data_internal
function has_equal_data_internal(
    p::P, q::P, equal_undefs::Bool, d::IdDict{Any,Bool}
) where {P<:FunctionWrapper}
    return has_equal_data_internal(p.obj, q.obj, equal_undefs, d)
end
function has_equal_data_internal(
    t::T, s::T, equal_undefs::Bool, d::IdDict{Any,Bool}
) where {T<:FunctionWrapperTangent}
    return has_equal_data_internal(t.dobj_ref[], s.dobj_ref[], equal_undefs, d)
end

function _function_wrapper_tangent(R, obj::Tobj, A, obj_tangent) where {Tobj}

    # Analyse types for rrule.
    rrule_fwd_oc_type, rvs_oc_type, _, _ = _construct_rrule_types(R, A)
    (fwd_sig, fwd_ret) = rrule_fwd_oc_type.parameters
    (rvs_sig, rvs_ret) = rvs_oc_type.parameters

    # Construct reference to obj_tangent that we can read / write-to.
    obj_tangent_ref = Ref{tangent_type(Tobj)}(obj_tangent)

    # Construct a rule for `obj`, applied to its declared argument types.
    rrule = build_rrule(Tuple{Tobj,A.parameters...})

    # Construct stack which can hold pullbacks generated by `rrule`. The forwards-pass will
    # run `rrule` and push the pullback to `pb_stack`. The reverse-pass will pop and run it.
    pb_stack = Stack{pullback_type(typeof(rrule), (Tobj, A.parameters...))}()

    # Construct reverse-pass. Note: this closes over `pb_stack`.
    @static if VERSION ≥ v"1.12-"
        run_rvs_pass = Base.Experimental.@opaque rvs_sig -> rvs_ret dy -> begin
            obj_rdata, dx... = pop!(pb_stack)(dy)
            obj_tangent_ref[] = increment_rdata!!(obj_tangent_ref[], obj_rdata)
            return NoRData(), dx...
        end
    else
        run_rvs_pass = Base.Experimental.@opaque rvs_sig dy -> begin
            obj_rdata, dx... = pop!(pb_stack)(dy)
            obj_tangent_ref[] = increment_rdata!!(obj_tangent_ref[], obj_rdata)
            return NoRData(), dx...
        end
    end

    # Construct fowards-pass for rrule. Note: this closes over the reverse-pass and `pb_stack`.
    @static if VERSION ≥ v"1.12-"
        run_fwds_pass = Base.Experimental.@opaque fwd_sig -> fwd_ret (fw, x...) -> begin
            _check_callable(fw, obj)
            y, pb = rrule(CoDual(obj, fdata(obj_tangent_ref[])), x...)
            push!(pb_stack, pb)
            return y, run_rvs_pass
        end
    else
        run_fwds_pass = Base.Experimental.@opaque fwd_sig (fw, x...) -> begin
            _check_callable(fw, obj)
            y, pb = rrule(CoDual(obj, fdata(obj_tangent_ref[])), x...)
            push!(pb_stack, pb)
            return y, run_rvs_pass
        end
    end

    return FunctionWrapperTangent(run_fwds_pass, obj_tangent_ref), obj_tangent_ref
end

@inline function _call_frule(frule, ref, ::Val{Y}, fw, x...) where {Y}
    slot = ref[]
    _check_callable(fw, primal(slot))
    # Never taken, but keeps the inferred return type at `Y` when `frule` returns a subtype or
    # throws: before Julia 1.12 that inferred type becomes the opaque closure's own.
    Base.compilerbarrier(:const, false) && return Base.compilerbarrier(:type, nothing)::Y
    return frule(slot, x...)::Y
end

function _function_wrapper_dual(
    ::Type{R}, ::Type{A}, obj::Lifted{Tobj,N}
) where {R,A,Tobj,N}
    _, frule_sig, frule_ret = _construct_frule_types(R, A, Val(N))
    sig = Tuple{Tobj,A.parameters...}
    frule = build_frule(get_interpreter(ForwardMode), sig; chunk_size=N)
    ref, ret_type = Ref(obj), Val(frule_ret)
    @static if VERSION ≥ v"1.12-"
        run_frule = Base.Experimental.@opaque frule_sig -> frule_ret (fw, x...) ->
            _call_frule(frule, ref, ret_type, fw, x...)
    else
        run_frule = Base.Experimental.@opaque frule_sig (fw, x...) ->
            _call_frule(frule, ref, ret_type, fw, x...)
    end
    return dual_type(Val(N), FunctionWrapper{R,A})(run_frule, ref)
end

function zero_tangent_internal(p::FunctionWrapper{R,A}, dict::MaybeCache) where {R,A}

    # If we've seen this primal before, then we must return that tangent.
    haskey(dict, p) && return dict[p]::tangent_type(typeof(p))

    # We have not seen this primal before, create it and log it.
    obj_tangent = zero_tangent_internal(p.obj[], dict)
    t, _ = _function_wrapper_tangent(R, p.obj[], A, obj_tangent)
    dict === nothing || setindex!(dict, t, p)
    return t
end

function randn_tangent_internal(
    rng::AbstractRNG, p::FunctionWrapper{R,A}, dict::MaybeCache
) where {R,A}

    # If we've seen this primal before, then we must return that tangent.
    haskey(dict, p) && return dict[p]::tangent_type(typeof(p))

    # We have not seen this primal before, create it and log it.
    obj_tangent = randn_tangent_internal(rng, p.obj[], dict)
    t, _ = _function_wrapper_tangent(R, p.obj[], A, obj_tangent)
    dict === nothing || setindex!(dict, t, p)
    return t
end

# Thread the seed cache through: a fresh one would split aliases with the rest of the seed.
for (internal, rng, args) in (
    (:_zero_dual_internal, (), ()),
    (:_uninit_dual_internal, (), ()),
    (:_randn_dual_internal, (:(rng::AbstractRNG),), (:rng,)),
)
    @eval function $internal(
        ::Val{N}, $(rng...), p::FunctionWrapper{R,A}, d::MaybeCache
    ) where {N,R,A}
        haskey(d, p) && return d[p]::dual_type(Val(N), typeof(p))
        obj = p.obj[]
        v = $internal(Val(N), $(args...), obj, d)
        return d[p] = _function_wrapper_dual(R, A, Lifted{typeof(obj),N}(obj, v))
    end
end

function increment_internal!!(c::IncCache, t::T, s::T) where {T<:FunctionWrapperTangent}
    (t === s || haskey(c, t)) && return t
    c[t] = true
    t.dobj_ref[] = increment_internal!!(c, t.dobj_ref[], s.dobj_ref[])
    return t
end

function set_to_zero_internal!!(c::SetToZeroCache, t::FunctionWrapperTangent)
    t.dobj_ref[] = set_to_zero_internal!!(c, t.dobj_ref[])
    return t
end

function _add_to_primal_internal(
    c::MaybeCache, p::FunctionWrapper, t::FunctionWrapperTangent, unsafe::Bool
)
    return typeof(p)(_add_to_primal_internal(c, p.obj[], t.dobj_ref[], unsafe))
end

function tangent_to_primal_internal!!(
    p::FunctionWrapper, t::FunctionWrapperTangent, c::MaybeCache
)
    haskey(c, p) && return c[p]::typeof(p)
    c[p] = p
    p.obj[] = tangent_to_primal_internal!!(p.obj[], t.dobj_ref[], c)
    return p
end
function primal_to_tangent_internal!!(
    t::FunctionWrapperTangent, p::FunctionWrapper, c::MaybeCache
)
    haskey(c, p) && return c[p]::typeof(t)
    c[p] = t
    t.dobj_ref[] = primal_to_tangent_internal!!(t.dobj_ref[], p.obj[], c)
    return t
end

function _dot_internal(c::MaybeCache, t::T, s::T) where {T<:FunctionWrapperTangent}
    return _dot_internal(c, t.dobj_ref[], s.dobj_ref[])::Float64
end

function _scale_internal(c::MaybeCache, a::Float64, t::T) where {T<:FunctionWrapperTangent}
    return T(t.fwds_wrapper, Ref(_scale_internal(c, a, t.dobj_ref[])))
end

function TestUtils.populate_address_map_internal(
    m::TestUtils.AddressMap,
    p::FunctionWrapper,
    t::Union{FunctionWrapperTangent,FunctionWrapperDual},
)
    k = pointer_from_objref(p)
    v = pointer_from_objref(t)
    haskey(m, k) && (@assert m[k] == v)
    m[k] = v
    return m
end

fdata_type(T::Type{<:FunctionWrapperTangent}) = T
rdata_type(::Type{FunctionWrapperTangent}) = NoRData
@foldable tangent_type(F::Type{<:FunctionWrapperTangent}, ::Type{NoRData}) = F
tangent(f::FunctionWrapperTangent, ::NoRData) = f

function __verify_fdata_value(
    ::IdDict{Any,Nothing}, p::FunctionWrapper, t::FunctionWrapperTangent
)
    return nothing
end

# Will: to the best of my knowledge, no one has ever actually worked with FunctionWrappers
# before in the ChainRules ecosystem. Consequently, it shouldn't matter what type we use
# here. We might need to revise this is people start making use of FunctionWrappers in a
# meaningful way inside of ChainRules, but it seems unlikely that this will ever happen.
to_cr_tangent(t::FunctionWrapperTangent) = t

@is_primitive MinimalCtx Tuple{Type{<:FunctionWrapper},Any}
function rrule!!(::CoDual{Type{FunctionWrapper{R,A}}}, obj::CoDual{P}) where {R,A,P}
    t, obj_tangent_ref = _function_wrapper_tangent(R, obj.x, A, zero_tangent(obj.x, obj.dx))
    function_wrapper_pb(::NoRData) = NoRData(), rdata(obj_tangent_ref[])
    return CoDual(FunctionWrapper{R,A}(obj.x), t), function_wrapper_pb
end

function frule!!(::Lifted{Type{FunctionWrapper{R,A}},N}, obj::Lifted{P,N}) where {R,A,P,N}
    y = FunctionWrapper{R,A}(primal(obj))
    return Lifted{typeof(y),N}(y, _function_wrapper_dual(R, A, obj))
end

@is_primitive MinimalCtx Tuple{<:FunctionWrapper,Vararg}
function rrule!!(f::CoDual{<:FunctionWrapper}, x::Vararg{CoDual})
    y, pb = f.dx.fwds_wrapper(primal(f), x...)
    function_wrapper_eval_pb(dy) = pb(dy)
    return y, function_wrapper_eval_pb
end

function frule!!(f::Lifted{<:FunctionWrapper}, x::Vararg{Lifted})
    return tangent(f).frule_wrapper(primal(f), x...)
end

end
