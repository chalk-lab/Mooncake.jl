module MooncakeLogExpFunctionsExt

using LinearAlgebra: dot
using LogExpFunctions
using Base: IEEEFloat
import Mooncake:
    DefaultCtx,
    @from_chainrules,
    frule!!,
    rrule!!,
    Lifted,
    CoDual,
    primal,
    tangent,
    @is_primitive,
    densify_tangent,
    increment_densified_tangent!!,
    zero_fcodual,
    NoRData,
    nan_tangent_guard,
    arrayify,
    _lift_from_lanes
using Mooncake.Nfwd: NDual, _promote_matching_nduals

# ── NDual performance fixes ───────────────────────────────────────────────────
# logistic(x::Real) = inv(exp(-x) + one(x)) produces a zero-partial NDual from
# one(x), making the + dispatch to NDual+NDual and generating `fadd 0.0, p[i]`
# per partial slot that LLVM cannot fold (IEEE -0.0).  Use one(T) (plain scalar)
# so the + hits the NDual+Real path whose partials are just copied, not added.
@inline function LogExpFunctions.logistic(x::NDual{T,N}) where {T<:IEEEFloat,N}
    return inv(exp(-x) + one(T))
end

# Scalar log1pexp delegation avoids dependence on private approximation thresholds.
@inline function LogExpFunctions.log1pexp(x::NDual{T,N}) where {T<:IEEEFloat,N}
    z = log1pexp(x.value)
    d = logistic(x.value)
    return NDual(z, ntuple(i -> d * x.partials[i], Val(N)))
end

@inline function LogExpFunctions.logcosh(x::NDual{T,N}) where {T<:IEEEFloat,N}
    z = logcosh(x.value)
    d = tanh(x.value)
    return NDual(z, ntuple(i -> d * x.partials[i], Val(N)))
end

# logsumexp(x::AbstractVector{NDual}): direct scalar-then-differentiate implementation.
# The generic LogExpFunctions path runs _logsumexp_onepass_reduce which calls reduce()
# with a Tuple{NDual,NDual} accumulator — one _logsumexp_onepass_op call per element
# that internally does isnan checks, real() calls, and exp() on full NDual values.
# This implementation extracts the scalar primal values once, computes the primal
# logsumexp in scalar T, then propagates partials in a single additional pass.
# Result: same answer, no Tuple boxing, and the inner loop operates on plain T and
# NTuple{N,T} fields rather than full NDual dispatch.
#
# _nf_logsumexp_accum is a separate @inline function (not a closure) so that `grad` is a
# function parameter rather than a variable that is both captured and reassigned.  Julia
# would otherwise box `grad` in a Core.Box, forcing heap reads for every grad[k] access
# inside the ntuple closure.
@inline function _nf_logsumexp_accum(
    grad::NTuple{N,T}, w::T, partials::NTuple{N,T}
) where {N,T}
    return ntuple(k -> grad[k] + w * partials[k], Val(N))
end

@inline function _nf_logsumexp_scale(grad::NTuple{N,T}, inv_sw::T) where {N,T}
    return ntuple(k -> grad[k] * inv_sw, Val(N))
end

@inline function _nf_logsumexp_inf(x::AbstractVector{NDual{T,N}}, u::T) where {T,N}
    count_u = 0
    grad = ntuple(_ -> zero(T), Val(N))
    @inbounds for xi in x
        if xi.value == u
            count_u += 1
            grad = _nf_logsumexp_accum(grad, one(T), xi.partials)
        end
    end
    return NDual{T,N}(u, _nf_logsumexp_scale(grad, inv(T(count_u))))
end

function LogExpFunctions.logsumexp(x::AbstractVector{NDual{T,N}}) where {T<:IEEEFloat,N}
    isempty(x) && return NDual{T,N}(typemin(T))
    # Pass 1: find maximum primal value for numerical stability.
    u = @inbounds x[begin].value
    @inbounds for i in (firstindex(x) + 1):lastindex(x)
        v = x[i].value
        v > u && (u = v)
    end
    isinf(u) && return _nf_logsumexp_inf(x, u)
    # Pass 2: accumulate sum(exp(xᵢ − u)) and partial-slot weighted sums.
    # Both _nf_logsumexp_accum and _nf_logsumexp_scale take grad as a function parameter
    # rather than capturing it as a closure variable.  If any ntuple closure captured grad
    # while it is also reassigned in this scope, Julia would box grad in a Core.Box and
    # force heap access on every grad[k] read.
    sum_w = zero(T)
    grad = ntuple(_ -> zero(T), Val(N))
    @inbounds for xi in x
        w = exp(xi.value - u)
        sum_w += w
        grad = _nf_logsumexp_accum(grad, w, xi.partials)
    end
    y_val = u + log(sum_w)
    inv_sw = inv(sum_w)
    return NDual{T,N}(y_val, _nf_logsumexp_scale(grad, inv_sw))
end

# The zero-value branch preserves the primal limit, not its derivative.
function xlogx_value_and_partial(x)
    lx = log(x)
    z = x * lx
    return iszero(x) ? zero(z) : z, lx + one(x)
end

@inline function LogExpFunctions.xlogx(x::NDual{T,N}) where {T<:IEEEFloat,N}
    z, d = xlogx_value_and_partial(x.value)
    return NDual(z, ntuple(i -> scale_partial(d, x.partials[i]), Val(N)))
end

@is_primitive DefaultCtx Tuple{typeof(xlogx),IEEEFloat}
function frule!!(::Lifted{typeof(xlogx),N}, x::Lifted{<:IEEEFloat,N}) where {N}
    dz = xlogx(tangent(x))
    return Lifted{typeof(dz.value),N}(dz.value, dz)
end
function rrule!!(::CoDual{typeof(xlogx)}, x::CoDual{<:IEEEFloat})
    z, d = xlogx_value_and_partial(primal(x))
    xlogx_pb!!(dz) = (NoRData(), scale_partial(d, dz))
    return zero_fcodual(z), xlogx_pb!!
end

# These rules avoid saturation in logistic and the equal-input branch in logaddexp.
@from_chainrules DefaultCtx Tuple{typeof(logistic),IEEEFloat}
@from_chainrules DefaultCtx Tuple{typeof(logaddexp),IEEEFloat,IEEEFloat}

# Preserve the quotients at regular points, including x=0, to retain mixed derivatives.
xlogy_partials(x, y, z) = (log(y), iszero(x) && iszero(y) ? zero(x / y) : x / y)
function xlog1py_partials(x, y, z)
    v = one(y) + y
    return log1p(y), iszero(x) && iszero(v) ? zero(x / v) : x / v
end
xexpy_partials(x, y, z) = (exp(y), z)

@inline scale_partial(p, d) = isfinite(p) ? p * d : nan_tangent_guard(d, p * d)

# The zero-multiplier branches require rules; evaluate the original primal separately.
for f in (:xlogy, :xlog1py, :xexpy)
    partials = Symbol(f, :_partials)
    @eval begin
        @is_primitive DefaultCtx Tuple{typeof($f),IEEEFloat,Union{IEEEFloat,Integer}}
        function frule!!(
            ::Lifted{typeof($f),N}, _x::Lifted{T,N}, _y::Lifted{S,N}
        ) where {N,T<:IEEEFloat,S<:Union{IEEEFloat,Integer}}
            dz = $f(tangent(_x), S <: Integer ? primal(_y) : tangent(_y))
            return Lifted{typeof(dz.value),N}(dz.value, dz)
        end
        function rrule!!(
            ::CoDual{typeof($f)}, _x::CoDual{T}, _y::CoDual{S}
        ) where {T<:IEEEFloat,S<:Union{IEEEFloat,Integer}}
            x, y = primal(_x), primal(_y)
            z = $f(x, y)
            a, b = $partials(x, y, z)
            function pb!!(dz)
                dy = S <: Integer ? NoRData() : S(scale_partial(b, dz))
                return NoRData(), T(scale_partial(a, dz)), dy
            end
            return zero_fcodual(z), pb!!
        end
        @inline function LogExpFunctions.$f(x::NDual{T,N}, y::NDual{S,M}) where {T,S,N,M}
            xp, yp = _promote_matching_nduals($(QuoteNode(f)), x, y)
            z = $f(x.value, y.value)
            a, b = $partials(x.value, y.value, z)
            dz = ntuple(
                i -> scale_partial(a, xp.partials[i]) + scale_partial(b, yp.partials[i]),
                Val(N),
            )
            return NDual(z, dz)
        end
        @inline function LogExpFunctions.$f(x::NDual{T,N}, y::Real) where {T,N}
            z = $f(x.value, y)
            a, _ = $partials(x.value, y, z)
            return NDual(z, ntuple(i -> scale_partial(a, x.partials[i]), Val(N)))
        end
        @inline function LogExpFunctions.$f(x::Real, y::NDual{T,N}) where {T,N}
            z = $f(x, y.value)
            _, b = $partials(x, y.value, z)
            return NDual(z, ntuple(i -> scale_partial(b, y.partials[i]), Val(N)))
        end
    end
end

# logsumexp and logsumexp! need a custom rule to avoid incorrect derivatives due to
# branching in the primal implementation. (In principle, the forward-mode rule for logsumexp
# could be imported from ChainRulesCore, but that leads to extra allocations, so we
# reimplement them.)
@is_primitive DefaultCtx Tuple{typeof(logsumexp),AbstractArray{<:IEEEFloat}}
@is_primitive DefaultCtx Tuple{
    typeof(Core.kwcall),NamedTuple,typeof(logsumexp),AbstractArray{<:IEEEFloat}
}
function frule!!(
    ::Lifted{typeof(Core.kwcall),N},
    kwargs::Lifted{<:NamedTuple,N},
    ::Lifted{typeof(logsumexp),N},
    x::Lifted{<:AbstractArray{P},N},
) where {N,P<:IEEEFloat}
    _x, _dxs = arrayify(x)
    y = logsumexp(_x; primal(kwargs)...)
    w = exp.(_x .- y)
    return _lift_from_lanes(y, map(_dx -> sum(_dx .* w; primal(kwargs)...), _dxs))
end
function frule!!(
    ::Lifted{typeof(logsumexp),N}, x::Lifted{<:AbstractArray{P},N}
) where {N,P<:IEEEFloat}
    _x, _dxs = arrayify(x)
    y = logsumexp(_x)
    dys = map(_dxs) do _dx
        dy = zero(P)
        # same as dy = dot(_dx, exp.(_x .- y)) but manually looped over to avoid allocations
        for i in eachindex(_dx)
            @inbounds dy += _dx[i] * exp(_x[i] - y)
        end
        return dy
    end
    return _lift_from_lanes(y, dys)
end
function rrule!!(
    ::CoDual{typeof(Core.kwcall)},
    kwargs::CoDual{<:NamedTuple{(:dims,),<:Tuple{Colon}}},
    ::CoDual{typeof(logsumexp)},
    x::CoDual{<:AbstractArray{P}},
) where {P<:IEEEFloat}
    _x, _dx = arrayify(x)
    y = logsumexp(_x; primal(kwargs)...)
    function logsumexp_pb!!(dy::P)
        dense = densify_tangent(_dx)
        dense .+= dy .* exp.(_x .- y)
        increment_densified_tangent!!(_dx, dense)
        return NoRData(), NoRData(), NoRData(), NoRData()
    end
    return zero_fcodual(y), logsumexp_pb!!
end
function rrule!!(
    ::CoDual{typeof(Core.kwcall)},
    # all other dim arguments - i.e. ints or tuples thereof
    kwargs::CoDual{<:NamedTuple{(:dims,),<:Tuple{Any}}},
    ::CoDual{typeof(logsumexp)},
    x::CoDual{<:AbstractArray{P}},
) where {P<:IEEEFloat}
    _x, _dx = arrayify(x)
    y = logsumexp(_x; primal(kwargs)...)
    dy = zero(y)
    function logsumexp_pb!!(::NoRData)
        dense = densify_tangent(_dx)
        dense .+= dy .* exp.(_x .- y)
        increment_densified_tangent!!(_dx, dense)
        return NoRData(), NoRData(), NoRData(), NoRData()
    end
    return CoDual(y, dy), logsumexp_pb!!
end
function rrule!!(
    ::CoDual{typeof(logsumexp)}, x::CoDual{<:AbstractArray{P}}
) where {P<:IEEEFloat}
    _x, _dx = arrayify(x)
    y = logsumexp(_x)
    function logsumexp_pb!!(dy::P)
        dense = densify_tangent(_dx)
        dense .+= dy .* exp.(_x .- y)
        increment_densified_tangent!!(_dx, dense)
        return NoRData(), NoRData()
    end
    return zero_fcodual(y), logsumexp_pb!!
end

@is_primitive DefaultCtx Tuple{
    typeof(logsumexp!),AbstractArray{P},AbstractArray{P}
} where {P<:IEEEFloat}
function frule!!(
    ::Lifted{typeof(logsumexp!),N},
    out::Lifted{<:AbstractArray{P},N},
    x::Lifted{<:AbstractArray{P},N},
) where {N,P<:IEEEFloat}
    _x, _dxs = arrayify(x)
    y, _dys = arrayify(out)
    logsumexp!(y, _x)
    w = exp.(_x .- y)
    s = similar(w)
    foreach((_dy, _dx) -> sum!(_dy, broadcast!(*, s, _dx, w)), _dys, _dxs)
    return out
end
function rrule!!(
    ::CoDual{typeof(logsumexp!)},
    out::CoDual{<:AbstractArray{P}},
    x::CoDual{<:AbstractArray{P}},
) where {P<:IEEEFloat}
    _x, _dx = arrayify(x)
    y, _dy = arrayify(out)
    old_out = copy(y)
    logsumexp!(y, _x)
    function logsumexp!_pb!!(::NoRData)
        dense = densify_tangent(_dx)
        dense .+= _dy .* exp.(_x .- y)
        increment_densified_tangent!!(_dx, dense)
        copyto!(y, old_out)
        fill!(_dy, zero(P))
        return NoRData(), NoRData(), NoRData()
    end
    return out, logsumexp!_pb!!
end

end
