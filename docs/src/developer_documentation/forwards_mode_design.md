# Forwards-Mode Design

The purpose of this document is to explain how forwards-mode AD in Mooncake.jl is implemented.
It should do so to a sufficient level of depth to enable the interested reader to read the forwards-mode AD code in Mooncake.jl and understand what is going on.

This document
1. specifies the semantics of a "rule" for forwards-mode AD,
1. specifies how to implement rules by-hand for primitives,
1. specifies how to derive rules from `IRCode` algorithmically in general,
1. discusses batched forwards-mode,
1. discusses some notable technical differences between our forwards-mode AD implementation details and reverse-mode AD implementation details, and
1. concludes with a brief comparison with ForwardDiff.jl.

## Forwards-Rule Interface

Loosely, a rule for a function simultaneously
1. performs the same computation as the original function, and
1. computes the Fréchet derivative.

This is best explained through a worked example.
Consider a function call
```julia
z = f(x, y)
```
where `f` itself may contain data / state which is modified by executing `f`.
`rule_for_f` is _some_ callable which claims to be a forwards-rule for `f`.
For `rule_for_f` to be a valid forwards-rule for `f`, it must be applicable to `Lifted`s as follows:
```julia
z_dz = rule_for_f(lift(f, df), lift(x, dx), lift(y, dy))::Lifted
```
where:
1. `rule_for_f` is a callable. It might be written by-hand, or derived algorithmically.
1. The input slots carry the initial directions `df`, `dx`, and `dy` for `f`, `x`, and `y`.
   The result slot `z_dz` carries the primal `z` and its derivative in those directions.
   If the call mutates an argument or captured field, the rule must also update its
   tangent storage to represent the derivative of the resulting state.
1. running `rule_for_f` leaves `f`, `x`, and `y` in the same state that running `f` does.

We refer readers to [Algorithmic Differentiation](@ref) to explain what we mean when we talk about the "derivative" above.

Note that `rule_for_f` is an as-yet-unspecified callable which we introduced purely to specify the interface that a forwards-rule must satisfy.
In [Hand-Written Rules](@ref) and [Derived Rules](@ref) below, we introduce two concrete ways to produce rules for `f`.

### The `Lifted` slot and its representation

Forward rules use `Lifted{P,N,V}` slots (see [`Mooncake.Lifted`](@ref)): `P` is
the primal type and `N` the number of tangent lanes. Each lane carries one
derivative direction. `Mooncake.dual_type(Val(N), P)` determines the canonical
representation type; when it is concrete, it is exactly `V`. Wider annotations
use `lifted_type(Val(N), P)`. The slot stores `primal::P` and `rep::V`; rules
access them through `primal(x)` and `tangent(x)`.

The representation depends on the primal type:

| Primal type                                            | Forward representation                            |
|--------------------------------------------------------|---------------------------------------------------|
| IEEE floating-point scalar `P`                         | `NDual{P,N}`, containing the value and partials   |
| `Complex{P}` with IEEE floating-point `P`              | `Complex{NDual{P,N}}`                             |
| `Array{T,D}` with concrete `T <: FloatOrComplex`       | `NDualArray`                                      |
| `Memory{T}` with concrete `T <: FloatOrComplex`        | `NDualArray`                                      |
| `MemoryRef{T}` with concrete `T <: FloatOrComplex`     | `NDualMemoryRef`                                  |
| `Base.RefValue{T}` with concrete `T <: FloatOrComplex` | `NDualRef{T,N}`                                   |
| Other `Array{T,D}`                                     | `Array{dual_type(Val(N), T),D}`                   |
| Other `Memory{T}` or `MemoryRef{T}`                    | `Memory` or `MemoryRef` of `dual_type(Val(N), T)` |
| `Ptr{T}`                                               | `PointerDual{N}`                                  |
| Differentiable tuple or named tuple                    | Per-element forward representations               |
| Struct with the default structural representation      | `ImmutableDual` or `MutableDual` over fields      |
| Fieldless differentiable `P`, e.g. `Core.BFloat16`     | `NTuple{N,tangent_type(P)}`, one per lane         |
| Concrete type whose tangent is `NoTangent`             | `NoDual`                                          |

The representation of a struct field that may be uninitialised is wrapped in
`PossiblyUninitTangent`, as in the struct's tangent type. A non-concrete primal
type gives an upper bound, often `Any`.

`FloatOrComplex` includes IEEE floats and their complex counterparts. Thus a
`Vector{Int}` has a `Vector{NoDual}` representation, while a
`Vector{Vector{Float64}}` contains `NDualArray` representations of its elements.
Default structural representations recurse through fields; specialised types can
supply their own representation, with the methods listed under
[Forward-mode counterpart](@ref custom-forward-representation). `dual_type` defines the
forward contract, while `tangent_type` defines the reverse tangent contract.

At width one, `lift(p, dp)` and `unlift(x)` convert to and from a primal and an
ordinary Mooncake tangent. `tangent(slot, k)` materialises lane `k` as a reverse
tangent of type `tangent_type(P)`. For a numeric array this is a copy; use
`tangent_view(slot, k)` for writable access to the lane's storage.

Structural `lift` and the cache-threaded seed factories key each `Array` or `Memory` on
its owning storage, so distinct headers over one buffer (`reshape`, an `Array` beside
its `Memory`) use shared partial storage while keeping their own shapes. Seed wrappers
are registered by header as well, so a header's V object remains stable when another
header uses the same window. `lift` refuses two seeds that differ where they reach one
storage, since the shared partials can hold only one of them. Without a cache, it builds
storage whose elements are all `NoDual` afresh at each visit; a cached `lift` shares one
such storage among the positions of the slot that reach it. Lane materialisation shares
a representation when the first header's allocated window reaches the later header;
callers should put the widest header first when that sharing is required. A lane is
allocated up to the end of its header's window, not to the owner's capacity.

Array, Memory, MemoryRef, and Ref factories select numeric or structural storage
through `_storage_kind` before dispatching to their implementations.
`Union{}`-element storage uses the structural representation: bottom is a subtype
of every numeric type, but has no values or numeric partials. Its container shape
is preserved, including when nested inside tuples or structs.

### Array block layout

An `NDualArray` holds a primal array and its partials separately. The primal is the
user's own array, with its concrete type, not a copy: the two alias, meaning they
share memory, so a write through either is visible through the other. Forward mode
relies on this, because a function that updates an array in place must update the
caller's array. An `Array{NDual}` would copy the primal values out, breaking the
alias, and BLAS cannot multiply it.

On the CPU, the partials live in a `PartialsBlock` of shape `(N, size(primal)...)`,
where `N` is the chunk width. Each element's `N` partials are adjacent, and each
lane, one of the `N` directions, occupies every `N`-th entry. For `x = [x₁, x₂, x₃]`
at width 2, the block is 2×3 and stores, writing `∂ₖxᵢ` for lane `k` of element `i`,

    [∂₁x₁, ∂₂x₁, ∂₁x₂, ∂₂x₂, ∂₁x₃, ∂₂x₃]

so lane 1 occupies entries 1, 3 and 5.

`PartialsBlock` pairs a flat `Vector` with the shape it presents:

    struct PartialsBlock{T,D} <: DenseArray{T,D}
        parent::Vector{T}
        dims::NTuple{D,Int}
    end

Because a `DenseArray` is a strided array, BLAS-backed methods such as `mul!` accept
a `PartialsBlock`. Reshaping one returns a new `PartialsBlock` over the same `parent`.
The flat `Vector` also lets the partials grow with the primal: `parent` grows by `N`
entries per element, and `size` derives the last dimension from its length. A
`Matrix` cannot be resized, and on Julia 1.10 reshaping a `Vector` into one marks
the vector as shared, after which `push!` throws.

A rule builds a constant's representation once, but the constant's fields and elements can
be replaced between calls. Each read therefore goes through [`Mooncake._read_lifted`](@ref),
which compares the representation with the current primal and builds a new one, with zero
partials, if they no longer match.

A rule builds a constant's storage once, so a numeric vector constant grown between
calls gains zero partials when next read, while a structural one is refused.

### Testing

Suppose that we have (somehow) produced a supposed forwards-rule. To check that it is correctly implemented, we must ensure that
1. all primal state after running the rule is approximately the same as all primal state after running the primal, and
2. the inner product between all tangents (both output and input) and a random tangent vector after running the rule is approximately the same as the estimate of the same quantity produced by finite differencing or reverse-mode AD.

We already have the functionality to do this in a very general way (see [`Mooncake.TestUtils.test_rule`](@ref)).

## Hand-Written Rules

Hand-written rules are implemented by writing methods of two functions: `is_primitive` and `frule!!`.

### `is_primitive`

`is_primitive(context, ForwardMode, signature, world)` selects calls that dispatch to
`frule!!`. The context is a type such as `Mooncake.MinimalCtx` or `Mooncake.DefaultCtx`,
shared with reverse mode; the mode argument selects forward rules.
Use [`Mooncake.@is_primitive`](@ref) to declare primitives, as in the examples below.
The declaration must cover only signatures for which a corresponding rule exists.

### `frule!!`

Methods of `frule!!` do the actual differentiation, and must satisfy the [Forwards-Rule Interface](@ref) discussed above.
For a primal result `y`, return a `Lifted` with the representation specified by
`dual_type(Val(N), typeof(y))`. For a zero derivative, `zero_lifted(Val(N), y)`
constructs the complete slot; `zero_dual(Val(N), y)` constructs only its representation.

In what follows, we will refer to `frule!!`s for signatures.
For example, the `frule!!` for signature `Tuple{typeof(sin), Float64}` is the rule which would differentiate calls like `sin(5.0)`.

#### Simple Scalar Function

Recall that for ``y = \sin(x)`` we have that ``\dot{y} = \cos(x) \dot{x}``.
So the `frule!!` for signature `Tuple{typeof(sin), Float64}` is:
```julia
@is_primitive MinimalCtx ForwardMode Tuple{typeof(sin),Float64}
function frule!!(::Lifted{typeof(sin),N}, x::Lifted{Float64,N}) where {N}
    v = sin(tangent(x))
    return Lifted{Float64,N}(v.value, v)
end
```
`sin(tangent(x))` computes both the value and all lane derivatives. Reading
`v.value` avoids evaluating the primal a second time.

#### Pre-allocated Matrix-Matrix Multiply

Recall that for ``Z = X Y`` we have that ``\dot{Z} = X \dot{Y} + \dot{X} Y``.
So the `frule!!` for signature `Tuple{typeof(mul!), Matrix{Float64}, Matrix{Float64}, Matrix{Float64}}` is:
```julia
@is_primitive MinimalCtx ForwardMode Tuple{typeof(mul!),P,P,P} where {P<:Matrix{Float64}}
function frule!!(
    ::Lifted{typeof(mul!),N}, Z::Lifted{P,N}, X::Lifted{P,N}, Y::Lifted{P,N}
) where {P<:Matrix{Float64},N}

    # Primal computation.
    mul!(primal(Z), primal(X), primal(Y))

    for k in 1:N
        dZ, dX, dY = tangent_view(Z, k), tangent_view(X, k), tangent_view(Y, k)

        # Overwrite lane `k` of `Z` to contain propagated tangent.
        mul!(dZ, primal(X), dY)

        # Add the result of `dX * primal(Y)` to `dZ`.
        mul!(dZ, dX, primal(Y), 1.0, 1.0)
    end
    return Z
end
```
(In practice we would probably implement a rule for a lower-level function like `LinearAlgebra.BLAS.gemm!`, rather than `mul!`).


## Derived Rules

This is the "automatic" / "algorithmic" bit of AD!
This is the second way of producing concrete callable objects which satisfy the [Forwards-Rule Interface](@ref) discussed above.
The object which we will ultimately construct is an instance `Mooncake.DerivedFRule`.

#### Worked Example: Julia Function

Before explaining how derived rules are produced algorithmically, we explain by way of example what a derived rule should look like if we work things through by hand.

A derived rule for a function such as
```julia
function f(x)
    y = g(x)
    z = h(x, y)
    return z
end
```
should be something of the form
```julia
function rule_for_f(::Lifted{typeof(f),N}, x::Lifted{<:Any,N}) where {N}
    y = rule_for_g(zero_lifted(Val(N), g), x)
    z = rule_for_h(zero_lifted(Val(N), h), x, y)
    return z
end
```
Observe that the transformation is simply
1. replace all variables with `Lifted` variables,
1. replace all constants (e.g. `g` and `h`) with constant `Lifted`s,
1. replace all calls with calls to rules.

In general, all control flow should be identical between primal and rule.

#### Worked Example: IRCode

The above example is expressed in terms of Julia code, but we will be operating on Julia `Compiler.IRCode`, so it is helpful to consider how the above example translates into this form.
If we call `f` on a `Float64`, and suppose that `g` and `h` both return `Float64`s, the primal `Compiler.IRCode` will look something like the following:
```julia
julia> Base.code_ircode_by_type(Tuple{typeof(f), Float64})
1-element Vector{Any}:
2 1 ─ %1 = invoke Main.g(_2::Float64)::Float64
3 │   %2 = invoke Main.h(_2::Float64, %1::Float64)::Float64
4 └──      return %2
   => Float64
```
Recall that `_2` is the second argument, in this case a `Float64`, and `%1` and `%2` are `SSAValue`s.
The exact printed forward IR depends on Julia and Mooncake versions. Inspect a derived rule
with the [developer tools](developer_tools.md) rather than relying on an old concrete wrapper layout.

The forward transform shifts the primal arguments by one position to make room for
the rule, wraps values in `Lifted` slots, and gives constants zero tangent lanes.
The compiler may inline those constant slots into the calls that use them.

Here, as before, we have not specified exactly what `rule_for_f`, `rule_for_g`, and `rule_for_h` are.
This is intentional -- they are just callables satisfying the [Forwards-Rule Interface](@ref).
In the following we show how to derive `rule_for_f`, and show how `rule_for_g` and `rule_for_h` might be methods of `Mooncake.frule!!`, or themselves derived rules.

#### Rule Derivation Outline

Equipped with some intuition about what a derived rule ought to look like, we examine how we go about producing it algorithmically.

Rule derivation is implemented via the function `Mooncake.build_frule`.
The value-based entry point `build_frule(f, args...; chunk_size=N)` constructs the
interpreter and call signature. The lower-level form accepts a `MooncakeInterpreter`
and a signature, `Base.MethodInstance`, or `MistyClosure`.
Rule derivation proceeds as follows:
1. Look up the optimised `Compiler.IRCode`.
1. Apply a series of standardising transformations to the `IRCode`.
1. Transform each statement according to a set of rules to produce a new `IRCode`.
1. Apply standard Julia optimisations to this new `IRCode`.
1. Put this code inside a `MistyClosure` in order to produce an executable object.
1. Wrap this `MistyClosure` in a `DerivedFRule` to handle various bits of book-keeping around varargs.


In order:

#### Looking up the `Compiler.IRCode`.

This is done using `Mooncake.lookup_ir`.
This function has methods which return the `IRCode` associated to:
1. signatures (e.g. `Tuple{typeof(f), Float64}`)
1. `Base.MethodInstance`s (relevant for `:invoke` expressions -- see [Statement Transformation](@ref) below)
1. `MistyClosures.MistyClosure` objects, which is essential when computing higher order derivatives and Hessians by applying Mooncake.jl to itself.

#### [Standardisation](@id standardisation)

We apply the following transformations to the Julia IR.
They can all be found in `ir_normalisation.jl`:

1. [`Mooncake.foreigncall_to_call`](@ref): convert `Expr(:foreigncall, ...)` expressions into `Expr(:call, Mooncake._foreigncall_, ...)` expressions.
1. [`Mooncake.new_to_call`](@ref): convert `Expr(:new, ...)` expressions to `Expr(:call, Mooncake._new_, ...)` expressions.
1. [`Mooncake.splatnew_to_call`](@ref): convert `Expr(:splatnew, ...)` expressions to `Expr(:call, Mooncake._splat_new_...)` expressions.
1. [`Mooncake.intrinsic_to_function`](@ref): convert `Expr(:call, ::IntrinsicFunction, ...)` to calls to the corresponding function in [Mooncake.IntrinsicsWrappers](@ref).

The purpose of converting `Expr(:foreigncall...)`, `Expr(:new, ...)` and `Expr(:splatnew, ...)` into `Expr(:call, ...)`s is to enable us to differentiate such expressions by adding methods to `frule!!(::Lifted{typeof(Mooncake._foreigncall_)})`, `frule!!(::Lifted{typeof(Mooncake._new_)})`, and `frule!!(::Lifted{typeof(Mooncake._splat_new_)})`, in exactly the same way that we would for any other regular Julia function.

The purpose of translating `Expr(:call, ::IntrinsicFunction, ...)` is to do with type stability -- see the docstring for the [Mooncake.IntrinsicsWrappers](@ref) module for more info.

Native `gc_preserve_begin` / `gc_preserve_end` scopes are retained in forwards-mode AD.
The preserved owners are mapped to `Lifted` values, keeping both primal and tangent storage alive throughout the scope.
The end expression still consumes the native begin token, not a `Lifted`.
Preserving raw pointers alone does not keep their owning Julia objects alive.

#### Statement Transformation

Each statement in the Julia IR is transformed by a method of
`Mooncake.modify_fwd_ad_stmts!`. The transformation iterates over the statements,
modifying the `IRCode` in place.
To understand how to modify `IRCode` and insert new instructions, see [Oxinabox's Gist](https://gist.github.com/oxinabox/cdcffc1392f91a2f6d80b2524726d802).

We provide here a high-level summary of the transformations for the most important Julia IR statements, and refer readers to the methods of `Mooncake.modify_fwd_ad_stmts!` for the definitive explanation of what transformation is applied, and the rationale for applying it.
In particular there are quite a number more statements which can appear in Julia IR than those listed here and, for those we do list here, there are typically a few edge cases left out.

**`Expr(:invoke, method_instance, f, x...)` and `Expr(:call, f, x...)`**

`:call` expressions correspond to _dynamic_ dispatch, while `:invoke` expressions correspond to _static_ dispatch.
That is, if you see an `:invoke` expression, you know for sure that the compiler knows enough information about the types of `f` and `x` to prove exactly which specialisation of which method to call.
This specialisation is `method_instance`.
This typically happens when the compiler is able to prove the types of `f` and `x`.
Conversely, a `:call` expression typically occurs when the compiler has not been able to deduce the exact types of `f` and `x`, and therefore not been able to figure out what to call.
It therefore has to wait until runtime to figure out what to call, resulting in dynamic dispatch.

As we saw earlier, the idea is to translate these kinds of expressions into something vaguely along the lines of
```julia
Expr(:call, rule_for_f, f, x...)
```
There are three cases to consider, in order of preference:

Primitives:

If `is_primitive` returns `true` when applied to the signature constructed from the static types of `f` and `x`, then we simply replace the expression with `Expr(:call, frule!!, f, x...)`, regardless whether we have an `:invoke` or `:call` expression.
(Due to the [Standardisation](@ref standardisation) steps, it regularly happens that we see `:call` expressions in which we actually do know enough type information to do this, e.g. for `Mooncake._new_` `:call` expressions).

Static Dispatch:

In the case of `:invoke` nodes we know for sure at rule compilation time what `rule_for_f` must be.
We derive a rule for the call by passing `method_instance` to `Mooncake.build_frule`.
(In practice, we might do this lazily, but while retaining enough information to maintain type stability. See the `Mooncake.LazyDerivedRule` for how this is handled in reverse-mode).

Dynamic Dispatch:

If we have a `:call` expression and are not able to prove that `is_primitive` will return `true`, we must defer dispatch until runtime.
We do this by replacing the `:call` expression with a call to a `DynamicFRule`, which simply constructs (or retrieves from a cache) the rule at runtime.
Reverse-mode utilises a similar strategy via `Mooncake.DynamicDerivedRule`.



The above was written in terms of `f` and `x`.
In practice, of course, we encounter various kinds of constants (e.g. `Base.sin`), `Argument`s (e.g. `_3`), and `Core.SSAValue`s (e.g. `%5`).
The translation rules for these are:
1. constants become zero-derivative `Lifted` slots via `zero_lifted(Val(N), v)`,
1. `Argument`s are incremented by `1`,
1. `SSAValue`s are left as-is.

**`Core.GotoNode`s**

These remain entirely unchanged.

**`Core.GotoIfNot`**

These require minor modification.
Suppose that a `Core.GotoIfNot` of the form `Core.GotoIfNot(%5, 4)` is encountered in the primal.
The condition must be a primal value. The transform inserts a call to
`Mooncake._primal`, which extracts a slot's primal and leaves a literal unchanged.
For example, `Core.GotoIfNot(%5, 4)` becomes:
```julia
%n = Mooncake._primal(%5)
Core.GotoIfNot(%n, 4)
```

**`Core.PhiNode`**

`Core.PhiNode` looks something like the following in the general case:
```julia
φ (#1 => %3, #2 => _2, #3 => 4, #4 => #undef)
```
They map from a collection of basic block numbers (`#1`, `#2`, etc) to values.
The values can be `Core.Argument`s, `Core.SSAValue`s, constants (literals and `QuoteNode`s), or undefined.

`Core.PhiNode`s in the primal are mapped to `Core.PhiNode`s in the rule.
They contain exactly the same basic block numbers, and apply the following translation rules to the values:
1. `Core.SSAValue`s are unchanged.
1. `Core.Argument`s are incremented by `1` (as always).
1. constants become zero-derivative `Lifted` slots.
1. undefined values remain undefined.

The declared type is also translated with `lifted_type(Val(N), ...)`. The example
becomes, schematically:
```julia
φ (#1 => %3, #2 => _3, #3 => $(zero_lifted(Val(N), 4)), #4 => #undef)
```
`PiNode`, `UpsilonNode`, and `PhiCNode` similarly preserve control flow while
translating their values and type annotations to the forward representation.

#### Optimisation

The IR generated in the previous step will typically be uninferred, and suboptimal in a variety of ways.
We fix this up by running inference and optimisation on the generated `IRCode`.
This is implemented by [`Mooncake.optimise_ir!`](@ref).

#### Put IRCode in MistyClosure

Now that we have an optimised `IRCode` object, we need to turn it into something that can actually be run.
This can, in general, be straightforwardly achieved by putting it inside a `Core.OpaqueClosure`.
This works, but `Core.OpaqueClosure`s have the disadvantage that once you've constructed a `Core.OpaqueClosure` using an `IRCode`, it is not possible to get it back out.
Consequently, we use `MistyClosure`s, in order to keep the `IRCode` readily accessible if we want to access it later.

#### Put the MistyClosure in a DerivedFRule

See the implementation of `DerivedRule` (used in reverse-mode) for more context on this.
_This_ is the "rule" that users get.

## Batch Mode

So far, we have assumed that we would only apply forwards-mode to a single tangent vector at a time.
However, in practice, it is typically best to pass a collection of tangents through at a time.

`build_frule(f, args...; chunk_size=N)` produces a width-`N` rule through the same
transformation: the width is threaded into `zero_lifted` constants and `lifted_type`
annotations. The `NDual` and `NDualArray` representations carry all `N` directions.

## Forwards vs Reverse Implementation

The implementation of forwards-mode AD is quite dramatically simpler than that of reverse-mode AD.
Some notable technical differences include:
1. forwards-mode AD uses `Lifted` slots and the representation specified by `dual_type`, whereas reverse-mode also makes use of the fdata / rdata system.
1. forwards-mode AD comprises only line-by-line transformations of the `IRCode`. In particular, it does not require the insertion of additional basic blocks, nor the modification of the successors / predecessors of any given basic block. Consequently, there is no need to make use of the `CFGBlock` infrastructure built up for reverse-mode AD -- everything can be straightforwardly done at the `Compiler.IRCode` level.

## Comparison with ForwardDiff.jl

With reference to [the limitations of ForwardDiff.jl](https://juliadiff.org/ForwardDiff.jl/stable/user/limitations/#Limitations-of-ForwardDiff), there are a few noteworthy differences between ForwardDiff.jl and this implementation:
1. `:foreigncall`s pose much less of a problem for Mooncake's forward-mode than for ForwardDiff.jl, because we can write a rule for any method of any function. In essence, you can only (reliably) write rules for ForwardDiff.jl via dispatch on `ForwardDiff.Dual`.
1. the target function can be of any arity in Mooncake.jl, but must be unary in ForwardDiff.jl.
1. there are no limitations on the argument type constraints that Mooncake.jl can handle, while ForwardDiff.jl requires that argument type constraints be `<:Real` or arrays of `<:Real`.
1. No special storage types are required with Mooncake.jl, while ForwardDiff.jl requires that any container you write to is able to contain `ForwardDiff.Dual`s.
