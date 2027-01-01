#
# Broadcasts, reductions and `map` over CPU arrays
#
# Each rule computes the derivative of the mapped function `f` directly, instead of
# differentiating Base's loops, which is usually much faster.
#
# The rules apply only if `f` is pure, captures no numbers that could need a gradient, such
# as `w` in `a -> w * a`, and has a method of `scalarrule_internal`, whose docstring says
# what happens otherwise.
#
# Other functions are excluded because, for an arbitrary `f`, such a rule could
#
# - evaluate `f` more than once, which is incorrect if `f` is random or has side effects;
# - fail, if `f` does not accept the number type used to differentiate it.
#

using Base.Broadcast: Broadcasted, DefaultArrayStyle, Extruded, materialize, materialize!

##
## Derivatives of scalar functions
##

"""
    scalarrule_internal(f, xs...)

Return `f(xs...)` and a tuple with the derivative of `f` with respect to each argument.

Broadcasts, reductions and `map` over CPU arrays use it to differentiate `f` quickly. To
add a function, define a method, with `@inline` so that the loops can vectorise:

```julia
xexp(x) = x * exp(x)
@inline function Mooncake.scalarrule_internal(::typeof(xexp), x::Real)
    y = @inline exp(x)
    return x * y, (y + x * y,)
end
```

`f` must be pure, as it may be called more than once. It must not capture numbers: in
`a -> w * a`, `w` could need a gradient too. Return `nothing` for an argument without a
derivative, such as an integer.

Without a method, Mooncake differentiates the loop over the elements, applying the
`frule!!` or `rrule!!` of `f`, or differentiating its code if it has none. This gives the
same derivatives, but more slowly.
"""
scalarrule_internal(@nospecialize(f), @nospecialize(xs...)) = nothing

# Besides numbers, the methods here return tuples of factors, `Val(±1)`, or the function
# itself if it is `conj`, `imag` or `real`.
const _ScalarRuleZero = Union{map(typeof, (!, &, |, <, <=, >, >=, ==, !=))...}
const _ScalarRuleLinear = Union{map(typeof, (conj, imag, real))...}

@inline scalarrule_internal(f::typeof(+), xs::Number...) = f(xs...), map(_ -> Val(1), xs)
@inline scalarrule_internal(f::typeof(-), x::Number) = f(x), (Val(-1),)
@inline scalarrule_internal(f::typeof(-), x::Number, y::Number) = f(x, y), (Val(1), Val(-1))
@inline scalarrule_internal(f::typeof(identity), x::Number) = f(x), (Val(1),)
@inline scalarrule_internal(f::_ScalarRuleLinear, x::Number) = f(x), (f,)
@inline scalarrule_internal(f::typeof(abs2), x::Real) = f(x), (2x,)
@inline scalarrule_internal(f::typeof(abs2), x::Complex) = f(x), ((real, 2conj(x)),)
@inline function scalarrule_internal(f::Union{map(typeof, (*, max, min))...}, x::Number)
    return f(x), (Val(1),)
end
@inline function scalarrule_internal(f::typeof(*), x::Number, y::Number)
    z = f(x, y)
    return z, (_scalarrule_float(z, y), _scalarrule_float(z, x))
end
@inline function scalarrule_internal(
    f::Union{map(typeof, (*, max, min))...}, x::Number, y::Number, zs::Number...
)
    xy, (cx, cy) = scalarrule_internal(f, x, y)
    out, (c, cs...) = scalarrule_internal(f, xy, zs...)
    return out, (_scalarrule_compose(c, cx), _scalarrule_compose(c, cy), cs...)
end
@inline function scalarrule_internal(f::typeof(/), x::Number, y::Number)
    z = f(x, y)
    return z, (inv(_scalarrule_float(z, y)), -(z / y))
end
@inline function scalarrule_internal(f::_ScalarRuleZero, xs::Real...)
    return f(xs...), map(_ -> nothing, xs)
end
@inline scalarrule_internal(f::typeof(abs), x::Real) = f(x), (sign(x),)
@inline scalarrule_internal(f::typeof(inv), x::Real) = (y=f(x); (y, (-(y * y),)))
@inline function scalarrule_internal(f::typeof(ifelse), c::Bool, x::Real, y::Real)
    return f(c, x, y), (nothing, c, !c)
end
@inline scalarrule_internal(f::typeof(max), x::Real, y::Real) =
    (c=Nfwd._ndual_pick_max(promote(x, y)...); (f(x, y), (c, !c)))
@inline scalarrule_internal(f::typeof(min), x::Real, y::Real) =
    (c=Nfwd._ndual_pick_min(promote(x, y)...); (f(x, y), (c, !c)))
@inline function scalarrule_internal(f::typeof(clamp), x::Real, lo::Real, hi::Real)
    # At a bound, the rule for equal types gives the derivative to the bound, and Base's
    # code, which is differentiated for other types, gives it to `x`.
    equal = typeof(x) === typeof(lo) === typeof(hi)
    at_lo = equal ? x <= lo : (x < lo) & !(x > hi)
    at_hi = equal ? !at_lo & (x >= hi) : x > hi
    return f(x, lo, hi), (!(at_lo | at_hi), at_lo, at_hi)
end
@inline function scalarrule_internal(f::typeof(muladd), x::Real, y::Real, z::Real)
    out = f(x, y, z)
    return out, (_scalarrule_float(out, y), _scalarrule_float(out, x), Val(1))
end
@inline function scalarrule_internal(f::typeof(^), x::Integer, n::Integer)
    return f(x, n), (nothing, nothing)
end
@inline function scalarrule_internal(f::typeof(^), x::Real, p::Real)
    y = f(x, p)
    P = typeof(y)
    return y, (Nfwd._nfwd_pow_grad_x(P(x), P(p), y), Nfwd._nfwd_pow_grad_p(P(x), P(p), y))
end
@inline function scalarrule_internal(f::typeof(^), x::IEEEFloat, n::Integer)
    y = f(x, n)
    iszero(n) && return y, (zero(y), nothing)
    # Dividing saves a second power where `y` is accurate. It also serves the two lowest
    # `n`, whose `n - 1` wraps or, on Julia 1.10, is no valid exponent.
    divide = floatmin(y) <= abs(y) <= floatmax(y) || n < 0 < n - 2
    return y, (n * (divide ? y / x : f(x, n - 1)), nothing)
end
@inline function scalarrule_internal(
    f::typeof(Base.literal_pow), ::typeof(^), x::Number, ::Val{n}
) where {n}
    y = f(^, x, Val(n))
    return y, (nothing, n == 0 ? zero(y) : n * f(^, x, Val(n - 1)), nothing)
end
@inline function scalarrule_internal(::typeof(exp), x::Number)
    y = @inline exp(x)
    return y, (y,)
end
@inline scalarrule_internal(f::typeof(exp2), x::Real) =
    (y=f(x); (y, (y * oftype(y, log(2)),)))
@inline scalarrule_internal(f::typeof(exp10), x::Real) =
    (y=f(x); (y, (y * oftype(y, log(10)),)))
@inline scalarrule_internal(f::typeof(expm1), x::Real) = f(x), (exp(x),)
@inline scalarrule_internal(f::typeof(log), x::Real) = f(x), (inv(x),)
@inline scalarrule_internal(f::typeof(log1p), x::Real) = f(x), (inv(1 + x),)
@inline scalarrule_internal(f::typeof(log2), x::Real) =
    (y=f(x); (y, (inv(x * oftype(y, log(2))),)))
@inline scalarrule_internal(f::typeof(log10), x::Real) =
    (y=f(x); (y, (inv(x * oftype(y, log(10))),)))
# Without the inlining here, `sincos` can differ from `sin` or `cos` in the last bit.
@inline function scalarrule_internal(::typeof(cos), x::Real)
    s, c = @inline sincos(x)
    return c, (-s,)
end
@inline function scalarrule_internal(::typeof(sin), x::Number)
    s, c = @inline sincos(x)
    return s, (c,)
end
@inline scalarrule_internal(f::typeof(sqrt), x::Number) = (y=f(x); (y, (inv(2y),)))
@inline function scalarrule_internal(::typeof(tanh), x::Real)
    # Not `1 - y^2`, which vanishes once `tanh` rounds to one, before `sech(x)^2` does.
    u = @inline exp(-2 * abs(x))
    return tanh(x), (4u / (one(u) + u)^2,)
end
# Base's `tanh`, sharing its exponential with the coefficient; `t` is `1 - abs(tanh(x))`.
@static if all(n -> isdefined(Base.Math, n), (:TANH_LARGE_X, :TANH_SMALL_X, :tanh_kernel))
    @inline function scalarrule_internal(
        ::typeof(tanh), x::T
    ) where {T<:Union{Float32,Float64}}
        a = abs(2x)
        k = @inline exp(a)
        t = 2 / (k + 1)
        y = copysign(ifelse(a >= Base.Math.TANH_LARGE_X(T), one(T), 1 - t), x)
        small = a <= Base.Math.TANH_SMALL_X(T)
        # The coefficient is zero for an infinite `k`, but its derivative would be `NaN`.
        c = ifelse(isinf(k), zero(T), t * (2 - t))
        return ifelse(small, x * Base.Math.tanh_kernel(x * x), y), (c,)
    end
end

# Coefficients have at least the result's precision, also where they are products. Integers
# take just that, so that they do not widen one, and as floats they cannot overflow there.
@inline _scalarrule_float(z, x) = x * one(real(z))
@inline _scalarrule_float(z, x::Integer) = oftype(float(real(z)), x)
# A condition stays a strong zero, also beside an infinite derivative.
@inline _scalarrule_float(z, x::Bool) = x

# `c * d` for a derivative `d`, which stays zero when `c` is not finite.
@inline _scalarrule_times(c::Number, d::FloatOrComplex) = nan_tangent_guard(d, c * d)
@inline function _scalarrule_times(c::IEEEFloat, d::Complex{<:IEEEFloat})
    return complex(_scalarrule_times(c, real(d)), _scalarrule_times(c, imag(d)))
end
@inline _scalarrule_times(c::Bool, d::FloatOrComplex) = ifelse(c, d, zero(d))
@inline _scalarrule_times(::Val{s}, d::FloatOrComplex) where {s} = s * d
@inline _scalarrule_times(f::_ScalarRuleLinear, d) = f(d)
@inline _scalarrule_times(c::Tuple, d) = _scalarrule_times(c[1], _scalarrule_times(c[2], d))
@inline _scalarrule_times(c, d) = false  # an integer argument has no derivative

# Keep factors separate: their product can overflow before scaling a tangent.
@inline _scalarrule_compose(c, cx) = (c, cx)
@inline _scalarrule_compose(c::Bool, cx::Bool) = c & cx

# The adjoint of a derivative, for the cotangent of the argument.
@inline _scalarrule_adjoint(c) = c
@inline _scalarrule_adjoint(c::Complex) = conj(c)
@inline _scalarrule_adjoint(::typeof(imag)) = (im, real)
@inline _scalarrule_adjoint(c::Tuple) = reverse(map(_scalarrule_adjoint, c))

##
## Broadcasts
##

# Leaves are scalars, integer ranges, `Array`s, and their views and transposes. Lanes go
# forward, and the cotangent back, through the coefficients of every call at each element.

# ── Eligibility ───────────────────────────────────────────────────────────────

const _BcastInteger = Union{Bool,Base.BitInteger}
# Not `Float16`: its coefficients overflow where Base's `Float32` arithmetic does not.
const _BcastReal = Union{Float32,Float64}
const _BcastFloat = Union{_BcastReal,Complex{Float32},Complex{Float64}}

# The type of the elements of `x`, or `Nothing` if the rules here do not cover `x`.
_bcast_eltype(::Type) = Nothing
function _bcast_eltype(::Type{T}) where {T<:Union{_BcastFloat,_BcastInteger}}
    return isconcretetype(T) ? T : Nothing
end
_bcast_eltype(::Type{<:Array{T}}) where {T<:Number} = _bcast_eltype(T)
# Other ranges can have axes that no `Array` has, or make the output another array type.
const _BcastRange = Union{
    UnitRange{Int},StepRange{Int,Int},Base.OneTo{Int},Base.Slice{Base.OneTo{Int}}
}
_bcast_eltype(::Type{<:BitArray}) = Bool
_bcast_eltype(::Type{<:_BcastRange}) = Int
_bcast_eltype(::Type{<:Transpose{<:Any,A}}) where {A} = _bcast_eltype(A)
_bcast_eltype(::Type{<:Adjoint{<:Real,A}}) where {A} = _bcast_eltype(A)
function _bcast_eltype(::Type{<:SubArray{<:Any,<:Any,A,I}}) where {A,I}
    I <: Tuple{Vararg{Union{Int,Vector{Int},_BcastRange}}} || return Nothing
    return _bcast_eltype(A)
end
# `x .^ 2` broadcasts `literal_pow` over `(Ref(^), x, Ref(Val(2)))`.
_bcast_eltype(::Type{Base.RefValue{typeof(^)}}) = typeof(^)
function _bcast_eltype(::Type{Base.RefValue{Val{n}}}) where {n}
    return n isa Int && n > typemin(Int) + 1 ? Val{n} : Nothing
end
Base.@nospecializeinfer function _bcast_eltype(
    @nospecialize(B::Type{<:Broadcasted{<:DefaultArrayStyle}})
)
    isconcretetype(B) && isconcretetype(fieldtype(B, :args)) || return Nothing
    tangent_type(fieldtype(B, :f)) === NoTangent || return Nothing
    # Julia stops inferring `_bcast_eval` where it splats more coefficients than this.
    _bcast_ncoefs(B) <= 32 || return Nothing
    Ts = map(_bcast_eltype, fieldtypes(fieldtype(B, :args)))
    Nothing in Ts && return Nothing
    S = Tuple{fieldtype(B, :f),Ts...}
    # Without the barrier, Julia 1.10 can give older worlds the answer of a newer one.
    infer = Base.inferencebarrier(Core.Compiler.return_type)
    R = infer(Tuple{typeof(scalarrule_internal),fieldtypes(S)...})
    R <: Tuple && R !== Union{} || return Nothing
    T = fieldtype(R, 1)
    return T === infer(S) ? _bcast_eltype(T) : Nothing
end

function _is_primitive(
    ::Type{DefaultCtx}, ::Type{<:Mode}, ::Type{Tuple{typeof(materialize),B}}
) where {D,B<:Broadcasted{DefaultArrayStyle{D}}}
    return D > 0 && _bcast_eltype(B) <: _BcastFloat && tangent_type(B) != NoTangent
end

# A view through a `Vector` of indices could take several values at one address.
const _BcastDest{T} = Union{
    Array{T},SubArray{T,<:Any,<:Array,<:Tuple{Vararg{Union{Int,_BcastRange}}}}
}
function _is_primitive(
    ::Type{DefaultCtx}, ::Type{<:Mode}, ::Type{Tuple{typeof(materialize!),A,B}}
) where {T<:_BcastFloat,A<:_BcastDest{T},D,B<:Broadcasted{DefaultArrayStyle{D}}}
    return isconcretetype(A) &&
           isconcretetype(T) &&
           # Views and adjoints with more dimensions than `A` would fail in `_bcast_at`.
           ndims(A) >= max(D, 1) &&
           _bcast_eltype(B) <: (T <: Complex ? Number : Real)
end

# ── One output element ────────────────────────────────────────────────────────

# Tuples are walked by recursion: inference gives up on nested broadcasts under `map`.

# The value at `I` and the coefficients of every call: its own, then those of its arguments
# in order. One flat tuple: Julia 1.10 cannot infer forward mode over nested ones.
Base.@propagate_inbounds _bcast_eval(x, I) = Base.Broadcast._broadcast_getindex(x, I), ()
Base.@propagate_inbounds function _bcast_eval(bc::Broadcasted, I)
    xs, cs = _bcast_evals(bc.args, I)
    y, c = scalarrule_internal(bc.f, xs...)
    return y, (c..., cs...)
end
@inline _bcast_evals(::Tuple{}, I) = (), ()
Base.@propagate_inbounds function _bcast_evals(args::Tuple, I)
    x, c = _bcast_eval(first(args), I)
    xs, cs = _bcast_evals(Base.tail(args), I)
    return (x, xs...), (c..., cs...)
end
_bcast_ncoefs(::Type) = 0
function _bcast_ncoefs(::Type{B}) where {B<:Broadcasted}
    A = fieldtypes(fieldtype(B, :args))
    return length(A) + sum(_bcast_ncoefs, A; init=0)
end

const _BcastArray = Extruded{<:AbstractArray{<:FloatOrComplex}}

# The derivative storage of the `Array` under the wrappers of `x`, and the linear index
# there of the element that `x` has at the output's index `I`.
@inline function _bcast_at(x::Extruded, dx, I)
    return _bcast_at(x.x, dx, Base.Broadcast.newindex(I, x.keeps, x.defaults))
end
@inline _bcast_at(x::Array, dx, i) = dx, @inbounds LinearIndices(x)[i]
@inline function _bcast_at(x::SubArray, dx, i)
    j = @inbounds Base.reindex(x.indices, Tuple(CartesianIndex(i)))
    return _bcast_at(x.parent, _bcast_fields(dx).parent, CartesianIndex(j))
end
@inline function _bcast_at(x::Union{Adjoint,Transpose}, dx, i)
    j = ntuple(d -> i[3 - d], Val(ndims(x.parent)))
    return _bcast_at(x.parent, _bcast_fields(dx).parent, CartesianIndex(j))
end
@inline _bcast_fields(v::ImmutableDual) = v.fields
@inline _bcast_fields(dx::Union{FData,RData}) = dx.data

# The code for each argument's own coefficients, which follow the call's `n`.
function _bcast_inner_coefs(::Type{A}) where {A<:Tuple}
    n = fieldcount(A)
    return map(fieldtypes(A)) do T
        inner = (n + 1):(n += _bcast_ncoefs(T))
        return Expr(:tuple, (:(cs[$j]) for j in inner)...)
    end
end

# The derivatives at `I`, one per lane. All are read before any is written, so that LLVM can
# vectorise over the lanes without a proof that the output is apart from the inputs.
@inline _bcast_jvp(x, v, cs, I, ::Val{N}) where {N} = ntuple(
    k -> Nfwd._nfwd_dual_partial(v, k), Val(N)
)
@inline function _bcast_jvp(x::_BcastArray, v, cs, I, ::Val{N}) where {N}
    dual, i = _bcast_at(x, v, I)
    block = Nfwd._block_storage(getfield(dual, :partials_block))
    return ntuple(k -> @inbounds(block[Nfwd._lane_index(dual, i, k)]), Val(N))
end
@generated function _bcast_jvp(
    bc::Broadcasted{<:Any,<:Any,<:Any,A}, v, cs, I, ::Val{N}
) where {A<:Tuple,N}
    dxs = map(enumerate(_bcast_inner_coefs(A))) do (i, csi)
        return :(_bcast_jvp(bc.args[$i], vs[$i], $csi, I, Val(N)))
    end
    dys = map(1:N) do k
        terms = map(i -> :(_scalarrule_times(cs[$i], dxs[$i][$k])), eachindex(dxs))
        return :(+($(terms...)))
    end
    return quote
        $(Expr(:meta, :inline))
        vs = _bcast_args(bc, v)
        dxs = ($(dxs...),)
        return ($(dys...),)
    end
end

# Add the cotangent `dy` at `I` to the arrays' `dx`, and return the rdata plus the scalars'.
@inline _bcast_vjp(x, dx, r, cs, dy, I) = r
@inline function _bcast_vjp(x::FloatOrComplex, dx, r, cs, dy, I)
    return r + _bcast_project(typeof(x), dy)
end
@inline function _bcast_vjp(x::_BcastArray, dx, r, cs, dy, I)
    dz, i = _bcast_at(x, dx, I)
    @inbounds dz[i] += _bcast_project(eltype(dz), dy)
    return r
end
# A cotangent of `false` comes from below a condition.
@inline _bcast_vjp(bc::Broadcasted, dx, r, cs, ::Bool, I) = r
@generated function _bcast_vjp(
    bc::Broadcasted{<:Any,<:Any,<:Any,A}, dx, r, cs, dy, I
) where {A<:Tuple}
    args = map(enumerate(_bcast_inner_coefs(A))) do (i, csi)
        dyi = :(_scalarrule_times(_scalarrule_adjoint(cs[$i]), dy))
        return :(_bcast_vjp(bc.args[$i], dxs[$i], rs[$i], $csi, $dyi, I))
    end
    return quote
        $(Expr(:meta, :inline))
        dxs, rs = _bcast_args(bc, dx), _bcast_args(bc, r)
        args = ($(args...),)
        r isa Tuple && return args
        return r isa NoRData ? r : RData(merge(r.data, (; args)))
    end
end

# An array expanded along the first dimension would take each column's cotangents at one
# address, which does not vectorise. There, `r` holds a total for every array instead.
_bcast_expanded(x) = false
_bcast_expanded(x::_BcastArray) = isempty(x.keeps) || !first(x.keeps)
_bcast_expanded(bc::Broadcasted) = any(map(_bcast_expanded, bc.args))
@inline function _bcast_vjp(x::_BcastArray, dx, r::FloatOrComplex, cs, dy, I)
    expanded = _bcast_expanded(x)
    expanded || _bcast_vjp(x, dx, NoRData(), cs, dy, I)
    return r + ifelse(expanded, _bcast_project(typeof(r), dy), zero(r))
end
_bcast_totals(x, r) = r
_bcast_totals(x::_BcastArray, r) = zero(eltype(x.x))
@inline _bcast_totals(bc::Broadcasted, r) = map(_bcast_totals, bc.args, _bcast_args(bc, r))
# Add the totals to the arrays' `dx`, and return the rdata with the scalars' totals.
_bcast_store!(x, dx, r, total, I) = total
function _bcast_store!(x::_BcastArray, dx, r, total, I)
    _bcast_expanded(x) && _bcast_vjp(x, dx, r, nothing, total, I)
    return r
end
@generated function _bcast_store!(
    bc::Broadcasted{<:Any,<:Any,<:Any,A}, dx, r, totals, I
) where {A<:Tuple}
    args = map(1:fieldcount(A)) do i
        return :(_bcast_store!(bc.args[$i], dxs[$i], rs[$i], totals[$i], I))
    end
    return quote
        dxs, rs = _bcast_args(bc, dx), _bcast_args(bc, r)
        args = ($(args...),)
        return r isa NoRData ? r : RData(merge(r.data, (; args)))
    end
end

# Add the cotangents `dy` at the indices `inds`.
@inline function _bcast_vjps(bc, dx, r, coefs, dy, inds)
    @inbounds @simd for I in inds
        cs = coefs === nothing ? last(_bcast_eval(bc, I)) : coefs[I]
        r = _bcast_vjp(bc, dx, r, cs, dy[I], I)
    end
    return r
end
function _bcast_columns(bc)
    Js = CartesianIndices(Base.tail(axes(bc)))
    return (CartesianIndices((axes(bc)[1], map(j -> j:j, Tuple(J))...)) for J in Js)
end
@noinline function _bcast_vjps_by_column(bc, dx, r, coefs, dy)
    for inds in _bcast_columns(bc)
        totals = _bcast_vjps(bc, dx, _bcast_totals(bc, r), coefs, dy, inds)
        r = _bcast_store!(bc, dx, r, totals, first(inds))
    end
    return r
end
@inline _bcast_project(::Type{T}, d) where {T} = convert(T, T <: Real ? real(d) : d)

@inline _bcast_args(bc, v::Union{ImmutableDual,FData,RData}) = _bcast_fields(v).args
@inline _bcast_args(bc, rs::Tuple) = rs
@inline _bcast_args(bc, v) = map(_ -> v, bc.args)

# ── Rules ─────────────────────────────────────────────────────────────────────

@inline function _bcast_prepare(p::Broadcasted)
    bc = Base.Broadcast.instantiate(p)
    y = similar(bc, Base.Broadcast.combine_eltypes(p.f, p.args))
    return Base.Broadcast.preprocess(nothing, bc), y
end

# `dest .= p` prepared twice: with `p`'s own arrays, which locate the derivatives, and, as
# in Base, with copies of the arrays that share memory with `dest`, to read values from.
@inline function _bcast_unalias(dest, p::Broadcasted)
    bc = Base.Broadcast.instantiate(Broadcasted(p.style, p.f, p.args, axes(dest)))
    return Base.Broadcast.preprocess(nothing, bc), Base.Broadcast.preprocess(dest, bc)
end

@inline function _bcast_jvps!(y, dy, vals, bc, v, ::Val{N}) where {N}
    @inbounds @simd for I in eachindex(bc)
        y[I], cs = _bcast_eval(vals, I)
        dual, i = _bcast_at(y, dy, I)
        block = Nfwd._block_storage(getfield(dual, :partials_block))
        dys = _bcast_jvp(bc, v, cs, I, Val(N))
        for k in 1:N
            block[Nfwd._lane_index(dual, i, k)] = dys[k]
        end
    end
    return nothing
end

@inline function _bcast_frule((bc, y), v, ::Val{N}) where {N}
    out = NDualArray{eltype(y),N,ndims(y),typeof(y)}(y, Nfwd._allocate_block(Val(N), y))
    _bcast_jvps!(y, out, bc, bc, v, Val(N))
    return Lifted{typeof(y),N}(y, out)
end
@inline function frule!!(
    ::Lifted{typeof(materialize),N}, x::Lifted{<:Broadcasted{<:DefaultArrayStyle},N}
) where {N}
    return _bcast_frule(_bcast_prepare(primal(x)), tangent(x), Val(N))
end
function frule!!(
    ::Lifted{typeof(materialize!),N},
    dest::Lifted{<:_BcastDest,N},
    x::Lifted{<:Broadcasted{<:DefaultArrayStyle},N},
) where {N}
    y, dy = primal(dest), tangent(dest)
    bc, vals = _bcast_unalias(y, primal(x))
    if vals === bc
        _bcast_jvps!(y, dy, vals, bc, tangent(x), Val(N))
    else
        # `tangent(x)` shares memory with `dy`, so compute into `z` and `dz` first. If `f`
        # throws, `dest` stays unchanged, but Base may have updated some elements already.
        z = similar(y)
        dz = zero_dual(Val(N), z)
        _bcast_jvps!(z, dz, bc, bc, tangent(x), Val(N))
        copied, _ = _bcast_unalias(y, Base.broadcasted(identity, z))
        _bcast_jvps!(y, dy, copied, copied, (dz,), Val(N))
    end
    return dest
end

# Recomputing these coefficients in the pullback is cheaper than storing them.
const _BcastCheap = Union{
    _ScalarRuleZero,
    _ScalarRuleLinear,
    map(typeof, (+, -, *, /, abs, abs2, clamp, identity, ifelse, inv, max, min, muladd))...,
    typeof(Base.literal_pow),
}
_bcast_ischeap(::Type) = true
Base.@assume_effects :foldable function _bcast_ischeap(::Type{B}) where {B<:Broadcasted}
    fieldtype(B, :f) <: _BcastCheap || return false
    return all(_bcast_ischeap, fieldtypes(fieldtype(B, :args)))
end

# Evaluate `bc` into `y`, and return the coefficients that the pullback needs stored.
@inline function _bcast_evals!(y, bc, ::Type{P}) where {P}
    coefs = if _bcast_ischeap(P)
        nothing
    else
        R = Base.promote_op(_bcast_eval, typeof(bc), eltype(eachindex(bc)))
        similar(y, fieldtype(R, 2))
    end
    @inbounds @simd for I in eachindex(bc)
        y[I], cs = _bcast_eval(bc, I)
        coefs === nothing || (coefs[I] = cs)
    end
    return coefs
end
# Add all the cotangents `dy`, and return the rdata.
@inline function _bcast_pullback(bc, dx, ::Type{P}, coefs, dy) where {P}
    r = zero_rdata_from_type(P)
    if size(dy, 1) > 16 && _bcast_expanded(bc)
        return _bcast_vjps_by_column(bc, dx, r, coefs, dy)
    end
    return _bcast_vjps(bc, dx, r, coefs, dy, eachindex(bc))
end

@inline function _bcast_rrule((bc, y), dx, ::Type{P}) where {P}
    coefs = _bcast_evals!(y, bc, P)
    dy = zero(y)
    return CoDual(y, dy), () -> _bcast_pullback(bc, dx, P, coefs, dy)
end
function rrule!!(
    ::CoDual{typeof(materialize)}, x::CoDual{P}
) where {P<:Broadcasted{<:DefaultArrayStyle}}
    y, pb!! = _bcast_rrule(_bcast_prepare(primal(x)), tangent(x), P)
    broadcast_pb!!(::NoRData) = NoRData(), pb!!()
    return y, broadcast_pb!!
end
function rrule!!(
    ::CoDual{typeof(materialize!)}, dest::CoDual{<:_BcastDest}, x::CoDual{P}
) where {P<:Broadcasted{<:DefaultArrayStyle}}
    dx = tangent(x)
    y, dy = arrayify(dest)
    bc, vals = _bcast_unalias(y, primal(x))
    old = copy(y)
    coefs = _bcast_evals!(y, vals, P)
    function broadcast!_pb!!(::NoRData)
        copyto!(y, old)
        # `dx` can share memory with `dy`, so move its cotangents to the spare array.
        d = copyto!(old, dy)
        fill!(dy, zero(eltype(dy)))
        return NoRData(), NoRData(), _bcast_pullback(bc, dx, P, coefs, d)
    end
    return dest, broadcast!_pb!!
end

##
## Reductions and `map`
##

@inline function _map_broadcast(f, axs, xs...)
    return Base.Broadcast.preprocess(
        nothing, Broadcasted(DefaultArrayStyle{length(axs)}(), f, xs, axs)
    )
end
# The type of `f(x)` for elements `x` of the `D`-dimensional `As`, or `Nothing` as above.
function _map_eltype(::Type{F}, ::Val{D}, As...) where {F,D}
    tangent_type(Tuple{As...}) == NoTangent && return Nothing
    return _bcast_eltype(Broadcasted{DefaultArrayStyle{D},Nothing,F,Tuple{As...}})
end

# ── Sums ──────────────────────────────────────────────────────────────────────

# `sum(f, x; dims)`, `reduce(+, x)` and others call this function if there is no `init`.
const _MapReduce = typeof(Base._mapreduce_dim)
const _ReduceSum = Union{typeof(+),typeof(Base.add_sum)}

function _is_primitive(
    ::Type{DefaultCtx}, ::Type{M}, ::Type{Tuple{_MapReduce,F,O,Base._InitialValue,A,Dims}}
) where {M<:Mode,F,O<:_ReduceSum,D,A<:AbstractArray{<:Any,D},Dims}
    # In forward mode, the ordinary path is as fast for other functions.
    cheap = F <: Union{typeof(identity),typeof(abs2)}
    cheap && A <: Union{Array{Float16},ContiguousSubVector{Float16}} && return Dims <: Colon
    # These are evaluated again in the pullback, which costs more than the rule saves.
    F <: Union{map(typeof, (exp10, log, log10, log1p, log2))...} && return false
    return (cheap || M <: ReverseMode) && _map_eltype(F, Val(D), A) <: _BcastFloat
end
# The sums of the derivatives at `inds`, one per lane.
@inline function _bcast_jvp_sum(::Type{T}, bc, v, inds, ::Val{N}) where {T,N}
    dys = ntuple(_ -> zero(promote_type(T, Float64)), Val(N))
    @inbounds @simd for I in inds
        dys = dys .+ _bcast_jvp(bc, v, last(_bcast_eval(bc, I)), I, Val(N))
    end
    # Without the `map`, LLVM does not vectorise the loop.
    return map(dy -> convert(T, dy), dys)
end
function frule!!(
    ::Lifted{_MapReduce,N},
    f::Lifted,
    op::Lifted{<:_ReduceSum},
    init::Lifted,
    x::Lifted,
    dims::Lifted,
) where {N}
    px, v = primal(x), (tangent(x),)
    y = Base._mapreduce_dim(primal(f), primal(op), primal(init), px, primal(dims))
    bc = _map_broadcast(primal(f), axes(px), px)
    if !(y isa Array)
        return lift_lanes(y, _bcast_jvp_sum(typeof(y), bc, v, eachindex(bc), Val(N)))
    end
    dy = zero_dual(Val(N), y)
    ys = only(_map_broadcast(identity, axes(px), y).args)
    block = Nfwd._block_storage(getfield(dy, :partials_block))
    @inline function add!(I, dys)
        _, i = _bcast_at(ys, dy, I)
        for k in 1:N
            @inbounds block[Nfwd._lane_index(dy, i, k)] += dys[k]
        end
    end
    if ndims(y) > 0 && size(y, 1) == 1
        for inds in _bcast_columns(bc)
            isempty(inds) && continue
            add!(first(inds), _bcast_jvp_sum(eltype(y), bc, v, inds, Val(N)))
        end
    else
        @inbounds @simd for I in eachindex(bc)
            add!(I, _bcast_jvp(bc, v, last(_bcast_eval(bc, I)), I, Val(N)))
        end
    end
    return Lifted{typeof(y),N}(y, dy)
end
function rrule!!(
    ::CoDual{_MapReduce},
    f::CoDual,
    op::CoDual{<:_ReduceSum},
    init::CoDual,
    x::CoDual,
    dims::CoDual,
)
    px, dx = primal(x), (tangent(x),)
    y = Base._mapreduce_dim(primal(f), primal(op), primal(init), px, primal(dims))
    out = CoDual(y, y isa Array ? zero(y) : NoFData())
    bc = _map_broadcast(primal(f), axes(px), px)
    function sum_pb!!(dy)
        dys = _map_broadcast(identity, axes(px), dy isa NoRData ? tangent(out) : dy)
        _bcast_vjps(bc, dx, NoRData(), nothing, dys, eachindex(bc))
        return ntuple(_ -> NoRData(), Val(6))
    end
    return out, sum_pb!!
end

# ── Extrema ───────────────────────────────────────────────────────────────────

const _ReduceExtremum = Union{typeof(max),typeof(min),typeof(Base._extrema_rf)}

function _is_primitive(
    ::Type{DefaultCtx},
    ::Type{<:Mode},
    ::Type{Tuple{_MapReduce,F,O,Base._InitialValue,A,Colon}},
) where {F,O<:_ReduceExtremum,D,A<:AbstractArray{<:Any,D}}
    G = O <: typeof(Base._extrema_rf) ? fieldtype(F, :f) : F
    return _map_eltype(G, Val(D), A) <: _BcastReal
end

# The index of the last element at which `f` has the maximum `y`, or of the first for `min`.
function _extremum_index(op, f, x, y)
    inds = op === max ? reverse(eachindex(x)) : eachindex(x)
    for i in inds
        isequal(f(@inbounds x[i]), y) && return CartesianIndices(x)[i]
    end
    # `f` can round differently here than in Base's loop.
    better(i, j) = isequal(op(f(x[i]), f(x[j])), f(x[i])) ? i : j
    return CartesianIndices(x)[foldl(better, inds; init=first(inds))]
end
@inline function _extremum(op, f, x, y)
    bc, I = _map_broadcast(f, axes(x), x), _extremum_index(op, f, x, y)
    return bc, last(_bcast_eval(bc, I)), I
end
@inline function _extremum_jvp(op, f, x, y, N::Val)
    bc, cs, I = _extremum(op, f, primal(x), y)
    return map(dy -> oftype(y, dy), _bcast_jvp(bc, (tangent(x),), cs, I, N))
end
@inline function _extremum_jvp(::typeof(Base._extrema_rf), f, x, y, N::Val)
    los = _extremum_jvp(min, f.f, x, first(y), N)
    return map(tuple, los, _extremum_jvp(max, f.f, x, last(y), N))
end
@inline function _extremum_vjp(op, f, x, y, dy)
    bc, cs, I = _extremum(op, f, primal(x), y)
    return _bcast_vjp(bc, (tangent(x),), NoRData(), cs, dy, I)
end
@inline function _extremum_vjp(::typeof(Base._extrema_rf), f, x, y, dy)
    _extremum_vjp(min, f.f, x, first(y), first(dy))
    return _extremum_vjp(max, f.f, x, last(y), last(dy))
end

function frule!!(
    ::Lifted{_MapReduce,N},
    f::Lifted,
    op::Lifted{<:_ReduceExtremum},
    init::Lifted,
    x::Lifted,
    ::Lifted{Colon},
) where {N}
    y = Base._mapreduce_dim(primal(f), primal(op), primal(init), primal(x), :)
    return lift_lanes(y, _extremum_jvp(primal(op), primal(f), x, y, Val(N)))
end
function rrule!!(
    ::CoDual{_MapReduce},
    f::CoDual,
    op::CoDual{<:_ReduceExtremum},
    init::CoDual,
    x::CoDual,
    ::CoDual{Colon},
)
    y = Base._mapreduce_dim(primal(f), primal(op), primal(init), primal(x), :)
    function extremum_pb!!(dy)
        _extremum_vjp(primal(op), primal(f), x, y, dy)
        return ntuple(_ -> NoRData(), Val(6))
    end
    return zero_fcodual(y), extremum_pb!!
end

# ── `map` ─────────────────────────────────────────────────────────────────────

function _is_primitive(
    ::Type{DefaultCtx}, ::Type{<:Mode}, ::Type{S}
) where {D,S<:Tuple{typeof(map),Any,Array{<:Any,D},Vararg{Array{<:Any,D}}}}
    isconcretetype(S) || return false
    return _map_eltype(fieldtype(S, 2), Val(D), fieldtypes(S)[3:end]...) <: _BcastFloat
end

# Unlike a broadcast, `map` stops at the end of the shortest vector, as `zip` does.
@inline function _map_prepare(f, xs...)
    bc = _map_broadcast(f, axes(zip(xs...)), xs...)
    return bc, similar(bc, Base.promote_op(f, map(eltype, xs)...))
end
function frule!!(::Lifted{typeof(map),N}, f::Lifted, xs::Lifted...) where {N}
    return _bcast_frule(
        _map_prepare(primal(f), map(primal, xs)...), map(tangent, xs), Val(N)
    )
end
function rrule!!(::CoDual{typeof(map)}, f::CoDual, xs::CoDual...)
    bc, y = _map_prepare(primal(f), map(primal, xs)...)
    out, pb!! = _bcast_rrule((bc, y), map(tangent, xs), typeof(bc))
    map_pb!!(::NoRData) = (pb!!(); (NoRData(), NoRData(), map(_ -> NoRData(), xs)...))
    return out, map_pb!!
end

function hand_written_rule_test_cases(rng_ctor, ::Val{:broadcast_and_mapreduce})
    rng = rng_ctor(123)
    b = Base.broadcasted
    X = rand(rng, 2, 3)
    x, y, y32 = rand(rng, 3) .+ 0.3, rand(rng, 3) .+ 0.3, rand(rng, Float32, 3)
    z, w = randn(rng, ComplexF64, 3), randn(rng, ComplexF64, 3)
    square(x) = b(Base.literal_pow, Ref(^), x, Ref(Val(2)))
    expanded(f, x, n) = Broadcasted{DefaultArrayStyle{1}}(f, (x,), (Base.OneTo(n),))
    bcs = Any[
        # Recomputed coefficients, scalars and mixed precision.
        b(+, b(*, 0.7, x, y32, 2), b(identity, y), 1),
        b(/, b(-, b(-, x, y)), b(+, 2.0f0, square(y32))),
        b(+, b(*, x, b(+, 2, 1)), b(*, 0x02, Int8(-1), y, b(^, true, 3))),
        b(+, b(real, b(*, z, w, 2.0 + im)), b(imag, b(conj, z)), b(abs2, b(/, x, w))),
        # Conditions, whose arguments get no derivative, and an integer inside a call.
        b(ifelse, b(&, b(>, x, 0.5), b(!, b(<, b(imag, b(*, z, w)), 0))), b(inv, x), y),
        b(muladd, b(max, x, 0.5, y), b(abs, b(-, b(min, y, x))), b(+, 2, 3)),
        b(clamp, b(*, 2, x), y, 1.2),
        # Stored coefficients.
        b(tanh, b(+, b(sin, x), b(exp, b(sqrt, y)))),
        b(+, b(^, x, y), b(^, y, 3), b(^, 2, x)),
        b(*, b(exp, z), b(sin, w), b(sqrt, b(*, z, x))),
        b(+, b(cos, x), b(exp2, x), b(exp10, y), b(expm1, x)),
        b(+, b(log, x), b(log1p, x), b(log2, y), b(log10, x)),
        # Views, transposes and integer arrays.
        b(+, b(*, view(X', 1:3, 2), view(y, [2, 1, 2])), b(*, x, [1, 2, 3], x .> 0.5, 1:3)),
        b(*, transpose(z), view(X, :, 3:-1:1)),
        # One array twice, singleton expansion, explicit axes and no elements.
        b(*, x, x),
        b(+, b(*, rand(rng, 2, 1, 3), rand(rng, 1, 2)), 0.4),
        # Columns long enough for the pullback to sum each one before storing it.
        b(*, b(+, b(*, rand(rng, 17, 2), rand(rng, 1, 2)), [0.7]), b(+, fill(0.3), 0.4)),
        b(+, expanded(tanh, [0.2], 3), x),
        b(*, zeros(0), [1.0], 2.0),
    ]
    # The axes hold a `OneTo`, which only `unsafe_perturb` lets finite differences rebuild.
    opts = (; unsafe_perturb=true)
    cases = Any[(false, :stability, opts, materialize, bc) for bc in bcs]
    # Into an input, another precision, a view, and all of an array from a scalar.
    dests = Any[
        (x, b(*, x, y)),
        (y32, b(sin, x)),
        (view(X, 1:1, :), b(*, x', 0.5)),
        (z, b(identity, 2.0)),
    ]
    append!(cases, (false, :stability, opts, materialize!, d, bc) for (d, bc) in dests)
    # Reductions. In forward mode, only `identity` and `abs2` have a rule for sums.
    function reduce_args(f, op, x, dims=:)
        return Base._mapreduce_dim, f, op, Base._InitialValue(), x, dims
    end
    for P in (Float64, Float32, Float16)
        flags = (P == Float16, :stability_and_allocs, nothing)
        for (f, sz) in ((identity, (11,)), (abs2, (11, 3)))
            push!(cases, (flags..., reduce_args(f, Base.add_sum, randn(rng, P, sz...))...))
        end
        v = view(randn(rng, P, 11), 2:9)
        push!(cases, (flags..., reduce_args(identity, Base.add_sum, v)...))
    end
    flags = (false, :stability_and_allocs)
    for (f, x) in ((identity, z), (abs2, w), (abs2, X'), (abs2, fill(0.3)))
        push!(cases, (flags..., nothing, reduce_args(f, +, x)...))
    end
    for (f, x) in ((exp, z), (sin, view(X, 1:1, :)))
        push!(cases, (flags..., (; mode=ReverseMode), reduce_args(f, +, x)...))
    end
    for (x, dims) in ((X, 1), (X, 2), (z, 1), (rand(rng, 2, 3, 2), (1, 3)))
        push!(cases, (false, :stability, nothing, reduce_args(abs2, +, x, dims)...))
    end
    for (f, op, x) in (
        (identity, max, x),
        (exp, min, X'),
        (Base.ExtremaMap(cos), Base._extrema_rf, view(X, 1:1, :)),
    )
        push!(cases, (flags..., nothing, reduce_args(f, op, x)...))
    end
    # Other element types, stored coefficients, and arrays that differ in length.
    for args in ((*, z, [1, 2, 3]), (tanh, X), (+, x, y32[1:2]), (exp, fill(0.3)))
        push!(cases, (false, :stability, nothing, map, args...))
    end
    return cases, Any[]
end

function derived_rule_test_cases(rng_ctor, ::Val{:broadcast_and_mapreduce})
    fs = Any[
        x -> sum((*).(x .* 1e-200, 1e200, 1e200)) * 1e-200,
        # The pullback recomputes from `x`, which must hold its old value again.
        x -> (y=x .^ 2; x.=0; y),
        # Inputs that share memory with each other or with the destination.
        x -> view(x, 2:-1:1) .* x .* x',
        x -> (y=2x; y.=view(y, 2:-1:1) .* x; view(y, 2:2) .+= view(y, 1:1); y .*= y; y),
        # The ordinary path: more dimensions than the destination, closures, tuples and
        # zero-dimensional arrays.
        x -> (y=copy(x); y.=view(reshape(x, 2, 1, 1),:,:,(1:1)) .* x; y),
        x -> (y=exp.(x); y .*= x; (a -> a * x[1]).(y)),
        x -> x .* Ref(2.0) .+ (1.0, 2.0),
        x -> fill(x[1]) .+ 2.0,
        x -> x .+ (() -> 2.0).(),
        x -> (y=copy(x); view(y, [1, 1]).=2 .* x; y),
        x -> (im .* x)' .* 2,
        # The test file gives `Fix1` a scalar rule, which would miss the derivative of `x[1]`.
        x -> Base.Fix1(*, x[1]).(x),
    ]
    cases = Any[(false, :none, nothing, f, [0.4, 0.7]) for f in fs]
    # Finite differences miss small errors and cannot select a derivative at ties.
    for (f, x, dx) in Any[
        (x -> sum(log.(x) .* (x .> 0) .+ sqrt.(x .* (x .> 0))), [0.0, 1.0], [0, 1.5]),
        (x -> sum(tanh.(x)), [20.0], [4exp(-40.0)]),
        (x -> sum(x ./ 3.0f0), [1.0], [1 / 3]),
        (x -> maximum(x) - minimum(x), [0.0, -0.0, 0.0, -0.0], [0, -1, 1, 0]),
    ]
        function check(mode, f, x)
            prepare =
                mode == ForwardMode ? prepare_derivative_cache : prepare_gradient_cache
            return value_and_gradient!!(prepare(f, x), f, x)[2][2] ≈ dx
        end
        push!(cases, (false, :none, (; correctness_check=check), f, x))
    end
    # The zero cotangent of `x / 2` varies with `x`; `exp(800)` overflows in `tanh`.
    hessian(_, f, x) =
        value_gradient_and_hessian!!(prepare_hessian_cache(f, x), f, x)[3] ≈ [1 0; 0 1]
    opts = (; mode=ReverseMode, correctness_check=hessian)
    push!(cases, (false, :none, opts, x -> sum((x ./ 2) .* x .+ tanh.(x)), [0.0, 400.0]))
    return cases, Any[]
end
