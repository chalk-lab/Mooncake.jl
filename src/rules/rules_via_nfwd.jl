#
# Primitive rules for scalar functions: the `frule!!`s run the nfwd engine on `NDual`
# numbers, and the `rrule!!`s are analytic pullbacks.
#
# MinimalCtx is used throughout here rather than DefaultCtx: several of these
# functions (e.g. tanpi, sincosd, sincospi) contain try/catch internally, which
# Mooncake's IR-transform-based AD cannot handle.  Registering as MinimalCtx
# primitives ensures that the nfwd rule is dispatched directly, bypassing
# any problematic IR transforms.
#
# This file intentionally uses direct primitive wrappers rather than
# `build_primitive_*`: Mooncake still has direct primitive call sites, notably
# public `rrule!!` / `frule!!` examples and rule-to-rule forwarding paths such
# as `getfield -> lgetfield` and `setfield! -> lsetfield!`.
#
# Warning: avoid using `Rule` / `RRule` as hidden cached state for primitive rules.
# Those wrapper types own mutable workspace and are safe to reuse only when the caller
# explicitly owns the instance. Primitive rules are entered through ordinary dispatch, so
# caching a wrapper here would hide shared mutable state behind a plain rule method and
# make thread-safety hazards much less obvious.
#
# Each pullback scales the cotangent through `nan_tangent_guard`, so a zero cotangent
# stays zero at a nonfinite derivative, and its forward rule keeps the cotangent's
# perturbation alive under forward-over-reverse.
# Beside an infinite argument, `atan`/`atan_fast` and `hypot` can use zero limits.
# Adding each result to `+0.0` gives a zero derivative the sign that accumulating into
# a zero gradient gives.
#

# The inner-value invariant makes the dual result's value the primal output, so read it there.
@inline function _ndual_frule(
    f::Lifted, x::Lifted{P,N}, xs::Vararg{Lifted{P,N}}
) where {P<:IEEEFloat,N}
    dy = primal(f)(tangent(x), map(tangent, xs)...)
    y = map(Nfwd._nfwd_dual_value, dy)
    return Lifted{_typeof(y),N}(y, map(d -> _ndual_rep(Val(N), d), dy))
end
@inline _ndual_rep(::Val, dy::NDual) = dy
@inline _ndual_rep(w::Val, y::IEEEFloat) = zero_dual(w, y)

# ── nfwd-backed unary scalar rules ─────────────────────────────────────────────
for (f, derivative) in (
    (exp, :y),
    (exp2, :(y * oftype(y, log(2)))),
    (exp10, :(y * oftype(y, log(10)))),
    (expm1, :(exp(x))),
    (log, :(inv(x))),
    (log10, :(inv(x * oftype(x, log(10))))),
    (log2, :(inv(x * oftype(x, log(2))))),
    (log1p, :(inv(one(x) + x))),
    (sqrt, :(inv(2 * y))),
    (cbrt, :(inv(3 * y^2))),
    (sin, :(cos(x))),
    (cos, :(-sin(x))),
    (cospi, :(-oftype(x, π) * sinpi(x))),
    (tan, :(inv(cos(x))^2)),
    (sec, :(y * tan(x))),
    (csc, :(-y * cot(x))),
    (cot, :(-(one(y) + y^2))),
    (sind, :(deg2rad(cosd(x)))),
    (cosd, :(-deg2rad(sind(x)))),
    (tand, :(deg2rad(one(y) + y^2))),
    (secd, :(deg2rad(y * tand(x)))),
    (cscd, :(-deg2rad(y * cotd(x)))),
    (cotd, :(-deg2rad(one(y) + y^2))),
    (sinpi, :(oftype(x, π) * cospi(x))),
    (asin, :(inv(sqrt(one(x) - x^2)))),
    (acos, :(-inv(sqrt(one(x) - x^2)))),
    (atan, :(inv(one(x) + x^2))),
    (asec, :(inv(abs(x) * sqrt(x^2 - one(x))))),
    (acsc, :(-inv(abs(x) * sqrt(x^2 - one(x))))),
    (acot, :(-inv(one(x) + x^2))),
    (asind, :(inv(deg2rad(sqrt(one(x) - x^2))))),
    (acosd, :(-inv(deg2rad(sqrt(one(x) - x^2))))),
    (atand, :(inv(deg2rad(one(x) + x^2)))),
    (asecd, :(inv(deg2rad(abs(x) * sqrt(x^2 - one(x)))))),
    (acscd, :(-inv(deg2rad(abs(x) * sqrt(x^2 - one(x)))))),
    (acotd, :(-inv(deg2rad(one(x) + x^2)))),
    (sinh, :(cosh(x))),
    (cosh, :(sinh(x))),
    # Not `1 - y^2`, which vanishes once `tanh` rounds to one, before `sech(x)^2` does.
    (tanh, :(
        let u = exp(-2 * abs(x))
            4u / (one(u) + u)^2
        end
    )),
    (sech, :(-tanh(x) * y)),
    (csch, :(-coth(x) * y)),
    (coth, :(-csch(x)^2)),
    (asinh, :(inv(sqrt(x^2 + one(x))))),
    (acosh, :(inv(sqrt(x^2 - one(x))))),
    (atanh, :(inv(one(x) - x^2))),
    (asech, :(-inv(x * sqrt(one(x) - x^2)))),
    (acsch, :(-inv(abs(x) * sqrt(one(x) + x^2)))),
    (acoth, :(inv(one(x) - x^2))),
    (sinc, :(cosc(x))),
    (deg2rad, :(deg2rad(one(x)))),
    (rad2deg, :(rad2deg(one(x)))),
    (mod2pi, :(Nfwd._nfwd_mod2pi_grad(x))),
    (Base.eps, :(zero(x))),
    (nextfloat, :(one(x))),
    (prevfloat, :(one(x))),
    (Base.FastMath.exp_fast, :(exp(x))),
    (Base.FastMath.exp2_fast, :(exp2(x) * oftype(x, log(2)))),
    (Base.FastMath.exp10_fast, :(exp10(x) * oftype(x, log(10)))),
    (Base.FastMath.atan_fast, :(inv(one(x) + x^2))),
    (Base.FastMath.sincos, :((y[2], -y[1]))),
    (tanpi, :(oftype(x, π) * (one(y) + y^2))),
    (sincosd, :((deg2rad(y[2]), -deg2rad(y[1])))),
    (sincospi, :((oftype(x, π) * y[2], -oftype(x, π) * y[1]))),
    # At ±Inf, `modf` returns `x` itself as the integral part.
    (
        modf,
        :(ifelse(
            isinf(x), (zero(x), one(x)), (ifelse(isnan(x), oftype(x, NaN), one(x)), zero(x))
        )),
    ),
)
    @eval begin
        @is_primitive MinimalCtx Tuple{typeof($f),P} where {P<:IEEEFloat}
        frule!!(f::Lifted{typeof($f)}, x::Lifted{<:IEEEFloat}) = _ndual_frule(f, x)
        function rrule!!(::CoDual{typeof($f)}, x_codual::CoDual{P}) where {P<:IEEEFloat}
            x = primal(x_codual)
            y = $f(x)
            c = $derivative
            # `map` over numbers applies the function once, so scalar outputs share this.
            pullback(ȳ) = (
                NoRData(),
                zero(P) + sum(map((ȳi, ci) -> nan_tangent_guard(ȳi, ȳi * ci), ȳ, c)),
            )
            return zero_fcodual(y), pullback
        end
    end
end

# ── nfwd-backed fixed-arity scalar rules ──────────────────────────────────────
for (f, derivatives) in (
    (atan, :((inv(a^2 + b^2) * b, inv(a^2 + b^2) * -a))),
    (Base.FastMath.atan_fast, :((inv(a^2 + b^2) * b, inv(a^2 + b^2) * -a))),
    (log, :((-y / (a * log(a)), inv(b * log(a))))),
    (^, :((Nfwd._nfwd_pow_grad_x(a, b, y), Nfwd._nfwd_pow_grad_p(a, b, y)))),
    # As in the `NDual` partial, a nonfinite `b` coefficient makes the `a` derivative NaN.
    (mod, :(
        let (ca, cb) = Nfwd._nfwd_mod_grad_coeffs(a, b)
            (ca + zero(ca) * cb, cb)
        end
    )),
    (max, :(ifelse(Nfwd._ndual_pick_max(a, b), (one(a), zero(a)), (zero(a), one(a))))),
    (min, :(ifelse(Nfwd._ndual_pick_min(a, b), (one(a), zero(a)), (zero(a), one(a))))),
)
    @eval begin
        @is_primitive MinimalCtx Tuple{typeof($f),P,P} where {P<:IEEEFloat}
        function frule!!(
            f::Lifted{typeof($f)}, x1::Lifted{P}, x2::Lifted{P}
        ) where {P<:IEEEFloat}
            return _ndual_frule(f, x1, x2)
        end
        function rrule!!(
            fcodual::CoDual{typeof($f)}, x1::CoDual{P}, x2::CoDual{P}
        ) where {P<:IEEEFloat}
            a, b = primal(x1), primal(x2)
            y = $f(a, b)
            c = $derivatives
            pullback(ȳ::P) = (
                NoRData(), map(ci -> zero(P) + nan_tangent_guard(ȳ, ȳ * ci), c)...
            )
            return zero_fcodual(y), pullback
        end
    end
end

# On aarch64, Julia 1.10 and 1.11 call LLVM directly in minmax, bypassing our min/max rules.
@is_primitive MinimalCtx Tuple{typeof(minmax),P,P} where {P<:IEEEFloat}
function frule!!(
    ::Lifted{typeof(minmax),N}, x::Lifted{P,N}, y::Lifted{P,N}
) where {P<:IEEEFloat,N}
    # Base reaches the `NDual` `min` and `max`, so NaNs and signed zeros select as the primal.
    dz = minmax(tangent(x), tangent(y))
    z = map(d -> d.value, dz)
    return Lifted{typeof(z),N}(z, dz)
end
function rrule!!(::CoDual{typeof(minmax)}, x::CoDual{P}, y::CoDual{P}) where {P<:IEEEFloat}
    a, b = primal(x), primal(y)
    # Reuse Nfwd's scalar selectors so ties and signed zeros follow the min/max rules.
    a_min, a_max = Nfwd._ndual_pick_min(a, b), Nfwd._ndual_pick_max(a, b)
    function minmax_pb((dmin, dmax))
        # If only one input is NaN, min and max both return it, so it receives dmin + dmax.
        da = ifelse(a_min, dmin, zero(P)) + ifelse(a_max, dmax, zero(P))
        db = ifelse(a_min, zero(P), dmin) + ifelse(a_max, zero(P), dmax)
        return NoRData(), da, db
    end
    return zero_fcodual(minmax(a, b)), minmax_pb
end

# Integer-power fastmath rules share the same local derivative as scalar `pow_fast`,
# but only the floating-point base is differentiable.
@is_primitive MinimalCtx Tuple{
    typeof(Base.FastMath.pow_fast),P,I
} where {P<:IEEEFloat,I<:Integer}
function frule!!(
    ::Lifted{typeof(Base.FastMath.pow_fast),N}, x::Lifted{P,N}, n::Lifted{I,N}
) where {P<:IEEEFloat,I<:Integer,N}
    _x, _n = primal(x), primal(n)
    y = Base.FastMath.pow_fast(_x, _n)
    g = Nfwd._nfwd_pow_grad_x(_x, P(_n), float(y))
    # A zero lane stays zero where `g` is infinite (x == 0, n < 0).
    return Lifted{P,N}(y, NDual{P,N}(y, Nfwd._pt_guarded_scale(tangent(x).partials, g)))
end
function rrule!!(
    ::CoDual{typeof(Base.FastMath.pow_fast)}, x::CoDual{P}, n::CoDual{I}
) where {P<:IEEEFloat,I<:Integer}
    _x = primal(x)
    _n = primal(n)
    y = Base.FastMath.pow_fast(_x, _n)
    c = Nfwd._nfwd_pow_grad_x(_x, P(_n), float(y))
    pow_fast_pb!!(dy::P) = (NoRData(), nan_tangent_guard(dy, dy * c), NoRData())
    return zero_fcodual(y), pow_fast_pb!!
end

for f in (clamp,)
    @eval begin
        @is_primitive MinimalCtx Tuple{typeof($f),P,P,P} where {P<:IEEEFloat}
        function frule!!(
            f::Lifted{typeof($f)}, x1::Lifted{P}, x2::Lifted{P}, x3::Lifted{P}
        ) where {P<:IEEEFloat}
            return _ndual_frule(f, x1, x2, x3)
        end
        function rrule!!(
            fcodual::CoDual{typeof($f)}, x1::CoDual{P}, x2::CoDual{P}, x3::CoDual{P}
        ) where {P<:IEEEFloat}
            a, lo, hi = primal(x1), primal(x2), primal(x3)
            # As in the `NDual` method, the lower bound is tested first.
            at_lo = a <= lo
            at_hi = !at_lo & (a >= hi)
            c = (
                ifelse(at_lo | at_hi, zero(P), one(P)),
                ifelse(at_lo, one(P), zero(P)),
                ifelse(at_hi, one(P), zero(P)),
            )
            clamp_pb(ȳ::P) = (
                NoRData(), map(ci -> zero(P) + nan_tangent_guard(ȳ, ȳ * ci), c)...
            )
            return zero_fcodual(clamp(a, lo, hi)), clamp_pb
        end
    end
end

# angle_fast is constant on real inputs, so dispatch directly to the zero-derivative path.
@zero_derivative MinimalCtx Tuple{typeof(Base.FastMath.angle_fast),P} where {P<:IEEEFloat}

# ── hypot(x, xs...) ───────────────────────────────────────────────────────────

@is_primitive MinimalCtx Tuple{typeof(hypot),P,Vararg{P}} where {P<:IEEEFloat}
function frule!!(
    f::Lifted{typeof(hypot)}, x::Lifted{P}, xs::Vararg{Lifted{P},M}
) where {P<:IEEEFloat,M}
    return _ndual_frule(f, x, xs...)
end
function rrule!!(
    f::CoDual{typeof(hypot)}, x::CoDual{P}, xs::Vararg{CoDual{P},M}
) where {P<:IEEEFloat,M}
    v = (primal(x), map(primal, xs)...)
    h = hypot(v...)
    # Unary `hypot` is `abs`, so `sign` gives ±1 at ±Inf, where `v / h` is NaN. Otherwise
    # fold pairwise as the `NDual` method does, `hypot(hypot(a, b), c, ...)`, chaining each
    # step's coefficients, which are zero at the origin, where `v / h` is `0 / 0`.
    # An entry not yet folded in holds that argument's partial: zero, or NaN once `hp`
    # overflows, as in the `NDual` method; an infinite argument contributes no such NaN.
    c =
        let c = if M == 0
                map(sign, v)
            else
                ntuple(j -> ifelse(j == 1, one(P), zero(P)), Val(M + 1))
            end,
            hp = v[1],
            finite = all(isfinite, v)

            for i in 2:(M + 1)
                hi = hypot(hp, v[i])
                k, ki = ifelse(iszero(hi), (zero(P), zero(P)), (hp / hi, v[i] / hi))
                c = map(cj -> k * cj, c)
                c = Base.setindex(c, ki + ifelse(finite, c[i], zero(P)), i)
                hp = hi
            end
            c
        end
    hypot_pb(ȳ::P) = (NoRData(), map(ci -> zero(P) + nan_tangent_guard(ȳ, ȳ * ci), c)...)
    return zero_fcodual(h), hypot_pb
end
