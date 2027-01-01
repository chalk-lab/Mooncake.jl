# Tasks are recursively-defined, so their tangent type needs to be done manually.
# Occassionally one encountered tasks in code, but they don't actually get called. For
# example, calls to `rand` with a `TaskLocalRNG` will query the local task, purely for the
# sake of getting random number generator state associated to it.
# The goal of the code in this file is to ensure that this kind of usage of tasks is handled
# well, rather than attempting to properly handle tasks.

mutable struct TaskTangent end

tangent_type(::Type{Task}) = TaskTangent

function zero_tangent_internal(p::Task, dict::MaybeCache)
    if haskey(dict, p)
        return dict[p]::TaskTangent
    else
        t = TaskTangent()
        dict[p] = t
        return t
    end
end

# A `TaskTangent` holds no values to randomise.
function randn_tangent_internal(::AbstractRNG, p::Task, dict::MaybeCache)
    return zero_tangent_internal(p, dict)
end

increment_internal!!(::IncCache, t::TaskTangent, s::TaskTangent) = t

set_to_zero_internal!!(::SetToZeroCache, t::TaskTangent) = t

_add_to_primal_internal(::MaybeCache, p::Task, t::TaskTangent, ::Bool) = p

tangent_to_primal_internal!!(x::Task, t, ::MaybeCache) = x
primal_to_tangent_internal!!(t, x::Task, ::MaybeCache) = t

_dot_internal(::MaybeCache, ::TaskTangent, ::TaskTangent) = 0.0

_scale_internal(::MaybeCache, ::Float64, t::TaskTangent) = t

TestUtils.populate_address_map_internal(m::TestUtils.AddressMap, ::Task, ::TaskTangent) = m

fdata_type(::Type{TaskTangent}) = TaskTangent

rdata_type(::Type{TaskTangent}) = NoRData

tangent(t::TaskTangent, ::NoRData) = t

# Fields that could carry a derivative, such as task-local storage, have none in `TaskTangent`,
# so refuse to read them, as forward mode does.
@inline function _get_fdata_field(t, ::TaskTangent, f)
    T = typeof(getfield(t, f))
    tangent_type(T) === NoTangent && return NoFData()
    throw(ArgumentError("cannot differentiate a read of a `$T` from a task"))
end

@inline increment_field_rdata!(::TaskTangent, ::NoRData, ::Val) = nothing

get_tangent_field(::TaskTangent, f) = NoTangent()

const TaskDual = Lifted{Task,<:Any,TaskTangent}
const TaskCoDual = CoDual{Task,TaskTangent}

# Task support is limited to RNG-state queries. Its fieldless V is width-independent.
@foldable @inline dual_type(::Val{N}, ::Type{Task}) where {N} = TaskTangent

# Task fields have no counterparts in TaskTangent, so bypass structural lifting.
for f in (:_zero_dual_internal, :_uninit_dual_internal)
    @eval @inline $f(::Val{N}, ::Task, ::MaybeCache) where {N} = TaskTangent()
end
@inline function _randn_dual_internal(
    ::Val{N}, ::AbstractRNG, ::Task, ::MaybeCache
) where {N}
    return TaskTangent()
end
@inline function _tangent_internal(
    x::Lifted{Task,N,TaskTangent}, ::Integer, cache
) where {N}
    return _register_leaf(primal(x), TaskTangent(), cache)
end
@inline _lift_internal(x::Task, ẋ::TaskTangent, _) = Lifted{Task,1}(x, ẋ)
# `==` on this fieldless mutable type compares identity.
@inline _seed_eq(::TaskTangent, ::TaskTangent, _) = true
@inline tangent_dim(::TaskTangent, ::IdDict{Any,Any}) = 0
@inline _basis_lifted_internal!!(v::TaskTangent, ::NTuple, _, _) = v

# `task_local_storage()` throws here, because values kept in it would lose derivatives.
function frule!!(::Lifted{typeof(lgetfield),N}, x::TaskDual, ::Lifted{Val{f}}) where {N,f}
    y = getfield(primal(x), f)
    return Lifted{typeof(y),N}(y, NoDual())
end
function rrule!!(::CoDual{typeof(lgetfield)}, x::TaskCoDual, ::CoDual{Val{f}}) where {f}
    dx = x.dx
    function mutable_lgetfield_pb!!(dy)
        increment_field_rdata!(dx, dy, Val{f}())
        return NoRData(), NoRData(), NoRData()
    end
    y = CoDual(getfield(x.x, f), _get_fdata_field(x.x, x.dx, f))
    return y, mutable_lgetfield_pb!!
end

function frule!!(::Lifted{typeof(getfield),N}, x::TaskDual, f::Lifted) where {N}
    y = getfield(primal(x), primal(f))
    return Lifted{typeof(y),N}(y, NoDual())
end
function rrule!!(::CoDual{typeof(getfield)}, x::TaskCoDual, f::CoDual)
    return rrule!!(zero_fcodual(lgetfield), x, zero_fcodual(Val(primal(f))))
end

function frule!!(::Lifted{typeof(lsetfield!)}, task::TaskDual, name::Lifted, val::Lifted)
    return lsetfield_frule(task, name, val)
end
function rrule!!(::CoDual{typeof(lsetfield!)}, task::TaskCoDual, name::CoDual, val::CoDual)
    return lsetfield_rrule(task, name, val)
end

set_tangent_field!(t::TaskTangent, f, ::NoTangent) = NoTangent()

@zero_derivative MinimalCtx Tuple{typeof(current_task)}

__verify_fdata_value(::IdDict{Any,Nothing}, ::Task, ::TaskTangent) = nothing

function hand_written_rule_test_cases(rng_ctor, ::Val{:tasks})
    test_cases = Any[
        (false, :none, nothing, lgetfield, Task(() -> nothing), Val(:rngState1)),
        (false, :none, nothing, getfield, Task(() -> nothing), :rngState1),
        (
            false,
            :none,
            nothing,
            lsetfield!,
            Task(() -> nothing),
            Val(:rngState1),
            UInt64(5),
        ),
        (false, :none, nothing, setfield!, Task(() -> nothing), :rngState1, UInt64(5)),
        (false, :stability, nothing, current_task),
    ]
    memory = Any[]
    return test_cases, memory
end

function derived_rule_test_cases(rng_ctor, ::Val{:tasks})
    test_cases = Any[(
        false,
        :none,
        nothing,
        (rng) -> (Random.seed!(rng, 0); rand(rng)),
        Random.default_rng(),
    ),]
    memory = Any[]
    return test_cases, memory
end
