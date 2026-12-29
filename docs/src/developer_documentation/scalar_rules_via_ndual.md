# Scalar And Low-Dimensional Rules Via `NDual`

For many scalar and low-dimensional primitives, the simplest strategy in Mooncake is:

1. define the local derivative behavior once on `NDual`, and then
1. expose that behavior to Mooncake through `_ndual_frule`.

This keeps the forward-mode scalar semantics in one place.

## Core Idea

If a primitive is fundamentally "a few scalar inputs in, a few scalar outputs out", it is often better to teach `NDual` how that primitive behaves than to hand-write separate Mooncake rules for it.

In this setup:

- `src/nfwd/Nfwd.jl` owns the scalar derivative semantics, and
- `src/rules/rules_via_nfwd.jl` lifts them into Mooncake's `Lifted` interface through `_ndual_frule` and decides which primitive signatures should use that path.

That gives forward mode one source of truth for:

- ordinary derivatives,
- strong-zero behavior, and
- awkward points such as discontinuities or removable singularities.

## Concrete MWE

Here is the full pattern for a simple scalar primitive such as `cospi(x)`.

The `NDual` method owns the local derivative behavior. Outside `src/nfwd/Nfwd.jl`,
the internal helper names need to be imported or qualified explicitly:

```julia
const NDual = Mooncake.Nfwd.NDual
const _pt_scale = Mooncake.Nfwd._pt_scale

@inline function Base.cospi(x::NDual{T,N}) where {T,N}
    return NDual{T,N}(cospi(x.value), _pt_scale(x.partials, -T(π) * sinpi(x.value)))
end
```

Key details:

- `x.value` is the primal scalar value.
- `x.partials` is the `N`-lane tuple of tangent directions carried by `NDual`.
- `_pt_scale(x.partials, s)` multiplies every tangent lane by the same local scalar derivative `s`.
- The returned `NDual` therefore contains both the primal `cospi(x)` value and the propagated tangent lanes.

Once that exists, the Mooncake primitive wrapper can stay thin:

```julia
@is_primitive MinimalCtx Tuple{typeof(cospi),P} where {P<:IEEEFloat}
frule!!(f::Lifted{typeof(cospi)}, x::Lifted{<:IEEEFloat}) = _ndual_frule(f, x)
```

The real registrations live in `src/rules/rules_via_nfwd.jl`.

`_ndual_frule` runs `cospi` on the input's `NDual`, which carries all `N` tangent lanes,
and reads the primal from the result. It is an internal helper for `IEEEFloat` inputs
returning a scalar or a tuple of scalars, not a general public rule interface.

The important part is that the `frule!!` does not re-encode the derivative.

## Why This Is Useful

This approach works well because it keeps the local numerical semantics close to the scalar arithmetic.

That usually gives:

- less duplicated rule code,
- one place to handle edge cases such as `log`, `sqrt`, `hypot`, `^`, `mod`, or `mod2pi`, and
- thinner primitive wrappers in `rules_via_nfwd.jl`.

## Where It Is A Good Fit

This approach is a good fit when:

- the primitive is scalar or low-dimensional,
- the derivative behavior is local and numerical,
- the output is a floating-point scalar or a tuple of them.

Typical examples are unary scalar functions, binary scalar functions, small tuple-output functions, and a few carefully chosen low-arity vararg cases.

## Where It Is Not A Good Fit

It is usually not the right abstraction when:

- mutation or alias restoration is the main difficulty,
- the rule depends on array canonicalisation such as `arrayify` or `matrixify`,
- the tangent structure matters more than the scalar arithmetic, or
- performance depends on a custom reverse implementation that should not be reconstructed from scalar forward propagation.

In those cases, a hand-written Mooncake rule is usually clearer.

## Practical Rule Of Thumb

If a primitive's AD behavior can be described as "small numerical semantics on a few scalar slots", start by asking whether `NDual` should own that behavior.

If yes, implement it there first and expose it through `_ndual_frule`.
If not, write the Mooncake rule directly.
