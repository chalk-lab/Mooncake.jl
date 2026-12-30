# `lock` sets `locked_by`, so a tangent built from the fields would go stale.
tangent_type(::Type{ReentrantLock}) = NoTangent
@is_primitive MinimalCtx Tuple{Union{typeof(lock),typeof(unlock)},ReentrantLock}
function frule!!(f::Lifted{<:Union{typeof(lock),typeof(unlock)}}, l::Lifted{ReentrantLock})
    return zero_derivative(f, l)
end
function rrule!!(::CoDual{<:Union{typeof(lock),typeof(unlock)}}, ::CoDual{ReentrantLock})
    return error(
        "Reverse mode does not support `lock` or `unlock` of a `ReentrantLock`: the " *
        "pullback would use the protected data after the lock is released. " *
        "Use forward mode.",
    )
end

@inline function _threading_foreigncall_frule(w::Val, name::Val, args...)
    return zero_lifted(w, _foreigncall_(name, tuple_map(primal, args)...))
end

function _threading_foreigncall_rrule()
    throw(
        ErrorException(
            "Differentiating through threading is not safe and is unsupported " *
            "in reverse mode. Use forward mode instead.",
        ),
    )
end

for name in [
    :jl_enter_threaded_region,
    :jl_exit_threaded_region,
    :jl_in_threaded_region,
    :jl_set_task_tid,
    :jl_set_task_threadpoolid,
    :jl_get_task_tid,
    :jl_get_task_threadpoolid,
    :jl_is_task_started,
    :jl_wakeup_thread,
    :jl_set_next_task,
    :jl_switch,
    :jl_get_next_task,
    :jl_task_get_next,
]
    @eval frule!!(::Lifted{typeof(_foreigncall_),N}, ::Lifted{Val{$(QuoteNode(name))}}, args...) where {N} = _threading_foreigncall_frule(
        Val(N), Val($(QuoteNode(name))), args...
    )

    @eval rrule!!(::CoDual{typeof(_foreigncall_)}, ::CoDual{Val{$(QuoteNode(name))}}, args...) = _threading_foreigncall_rrule()
end

# Must refuse: the task would run the undifferentiated closure. A forward rule for it would
# also need `schedule` to reject other tasks and `@sync`'s `Channel` to carry derivatives.
for (f, D) in ((:frule!!, :Lifted), (:rrule!!, :CoDual))
    @eval function $f(::$D{typeof(_foreigncall_)}, ::$D{Val{:jl_new_task}}, args...)
        return error(
            "Differentiating code that creates a `Task` (`Threads.@spawn`, `@async`, " *
            "`Channel(f)`) is unsupported. `Threads.@threads` works in forward mode, " *
            "except with `:greedy`.",
        )
    end
end

@is_primitive MinimalCtx ForwardMode Tuple{
    typeof(Base.Threads.threading_run),F,Bool
} where {F}

function frule!!(
    ::Lifted{typeof(Base.Threads.threading_run),Nw}, fun::Lifted{F}, static::Lifted{Bool}
) where {Nw,F}
    worker_rule = build_frule(get_interpreter(ForwardMode), Tuple{F,Int}; chunk_size=Nw)
    worker_rules = [_copy(worker_rule) for _ in 1:Threads.threadpoolsize()]
    Base.Threads.threading_run(primal(static)) do tid
        # `threading_run` hands worker ids in the default pool's 1-based tid space.
        1 <= tid <= length(worker_rules) ||
            throw(ArgumentError("unexpected thread id $tid"))
        worker_rules[tid](fun, zero_lifted(Val(Nw), tid))
        nothing
    end
    return zero_lifted(Val(Nw), nothing)
end
