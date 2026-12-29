#
# General utilities
#

@unstable function parse_signature_expr(sig::Expr)
    # Different parsing is required for `Tuple{...}` vs `Tuple{...} where ...`.
    if sig.head == :curly
        @assert sig.args[1] == :Tuple
        arg_type_symbols = map(esc, sig.args[2:end])
        where_params = nothing
    elseif sig.head == :where
        @assert sig.args[1].args[1] == :Tuple
        arg_type_symbols = map(esc, sig.args[1].args[2:end])
        where_params = map(esc, sig.args[2:end])
    else
        throw(ArgumentError("Expected either a `Tuple{...}` or `Tuple{...} where {...}"))
    end
    return arg_type_symbols, where_params
end

function construct_rrule_def(arg_names, arg_types, where_params, body)
    return construct_rule_def(:(Mooncake.rrule!!), arg_names, arg_types, where_params, body)
end

function construct_frule_def(arg_names, arg_types, where_params, body)
    return construct_rule_def(:(Mooncake.frule!!), arg_names, arg_types, where_params, body)
end

function construct_rule_def(name, arg_names, arg_types, where_params, body)
    arg_exprs = map((n, t) -> :($n::$t), arg_names, arg_types)
    def = Dict(:head => :function, :name => name, :args => arg_exprs, :body => body)
    where_params !== nothing && setindex!(def, where_params, :whereparams)
    return ExprTools.combinedef(def)
end

#
# Functionality supporting @mooncake_overlay
#

"""
    @mooncake_overlay method_expr

Define a method of a function which only Mooncake can see. This can be used to write
versions of methods which can be successfully differentiated by Mooncake if the original
cannot be.

For example, suppose that you have a function
```jldoctest overlay; setup = :(using Mooncake)
julia> foo(x::Float64) = bar(x)
foo (generic function with 1 method)
```
where Mooncake.jl fails to differentiate `bar` for some reason.
If you have access to another function `baz`, which does the same thing as `bar`, but does
    so in a way which Mooncake.jl can differentiate, you can simply write:
```jldoctest overlay
julia> Mooncake.@mooncake_overlay foo(x::Float64) = baz(x);

```
When looking up the code for `foo(::Float64)`, Mooncake.jl will see this method, rather than
the original, and differentiate it instead.

# A Worked Example

To demonstrate how to use `@mooncake_overlay`s in practice, we here demonstrate how the
answer that Mooncake.jl gives changes if you change the definition of a function using a
`@mooncake_overlay`.
Do not do this in practice -- this is just a simple way to demonostrate how to use overlays!

First, consider a simple example:
```jldoctest overlay-doctest; setup = :(using Mooncake)
julia> scale(x) = 2x
scale (generic function with 1 method)

julia> rule = Mooncake.build_rrule(Tuple{typeof(scale), Float64});

julia> Mooncake.value_and_gradient!!(rule, scale, 5.0)
(10.0, (NoTangent(), 2.0))
```

We can use `@mooncake_overlay` to change the definition which Mooncake.jl sees:
```jldoctest overlay-doctest; setup = :(using Mooncake)
julia> Mooncake.@mooncake_overlay scale(x) = 3x;

julia> rule = Mooncake.build_rrule(Tuple{typeof(scale), Float64});

julia> Mooncake.value_and_gradient!!(rule, scale, 5.0)
(15.0, (NoTangent(), 3.0))
```
As can be seen from the output, the result of differentiating using Mooncake.jl has changed
to reflect the overlay-ed definition of the method.

Additionally, it is possible to use the usual multi-line syntax to declare an overlay:
```jldoctest overlay-doctest; setup = :(using Mooncake)
julia> Mooncake.@mooncake_overlay function scale(x)
           return 4x
       end;

julia> rule = Mooncake.build_rrule(Tuple{typeof(scale), Float64});

julia> Mooncake.value_and_gradient!!(rule, scale, 5.0)
(20.0, (NoTangent(), 4.0))
```

!!! warning "Combining with `@is_primitive`"
    Applying an overlay to a signature that is also marked as a primitive via
    [`@is_primitive`](@ref) is not generally supported: type inference uses the
    original body, so the rule and the inferred `CoDual` type can disagree.
    See [Primitives and Overlays](@ref).
"""
macro mooncake_overlay(method_expr)
    def = splitdef(method_expr)
    __mooncake_method_table = gensym("mooncake_method_table")
    def[:name] = Expr(:overlay, __mooncake_method_table, def[:name])
    return quote
        $(esc(__mooncake_method_table)) = Mooncake.mooncake_method_table
        $(esc(combinedef(def)))
    end
end

#
# Functionality supporting @zero_adjoint
#

"""
    zero_adjoint(f::CoDual, x::Vararg{CoDual, N}) where {N}

Utility functionality for constructing `rrule!!`s for functions whose adjoints always return
zero.

NOTE: you should only make use of this function if you cannot make use of the
[`@zero_adjoint`](@ref) macro.

You make use of this functionality by writing a method of `Mooncake.rrule!!`, and
passing all of its arguments (including the function itself) to this function. For example:
```jldoctest; setup = :(using Mooncake: NoRData)
julia> import Mooncake: zero_adjoint, DefaultCtx, zero_fcodual, rrule!!, is_primitive, CoDual

julia> foo(x::Vararg{Int}) = 5
foo (generic function with 1 method)

julia> world = Base.get_world_counter();

julia> is_primitive(::Type{DefaultCtx}, ::Type{<:Tuple{typeof(foo), Vararg{Int}}}, world) = true;

julia> rrule!!(f::CoDual{typeof(foo)}, x::Vararg{CoDual{Int}}) = zero_adjoint(f, x...);

julia> rrule!!(zero_fcodual(foo), zero_fcodual(3), zero_fcodual(2))[2](NoRData())
(NoRData(), NoRData(), NoRData())
```

WARNING: this is only correct if the output of `primal(f)(map(primal, x)...)` does not alias
anything in `f` or `x`. This is always the case if the result is a bits type, but more care
may be required if it is not.
```
"""
@inline function zero_adjoint(f::CoDual, x::Vararg{CoDual,N}) where {N}
    return zero_fcodual(primal(f)(map(primal, x)...)), NoPullback(f, x...)
end

"""
    zero_derivative(f::Lifted, x::Vararg{Lifted,N}) where {N}

Utility functionality for constructing `frule!!`s for functions whose derivatives always
return zero.

NOTE: you should only make use of this function if you cannot make use of the
[`@zero_derivative`](@ref) macro.

You make use of this functionality by writing a method of `Mooncake.frule!!`, and
passing all of its arguments (including the function itself) to this function. For example:
```jldoctest; setup = :(using Mooncake: NoRData)
julia> import Mooncake: zero_derivative, zero_lifted, frule!!, Lifted

julia> foo(x::Vararg{Int}) = 5
foo (generic function with 1 method)

julia> frule!!(f::Lifted{typeof(foo)}, x::Vararg{Lifted{Int}}) = zero_derivative(f, x...);

julia> frule!!(zero_lifted(Val(1), foo), zero_lifted(Val(1), 3), zero_lifted(Val(1), 2))
Lifted{Int64, 1, Mooncake.NoDual}(5, Mooncake.NoDual())
```
"""
@inline function zero_derivative(f::Lifted{F,W}, x::Vararg{Lifted,N}) where {F,W,N}
    return zero_lifted(Val(W), primal(f)(tuple_map(primal, x)...))
end

"""
    zero_derivative(ctx, sig, [mode=Mode])

Declares that the derivative of the mode for `sig` is always zero, for all arguments. This
also implies that the adjoint of the derivative is always zero for all arguments.

Accordingly, if `mode===Mode` (the default) this macro creates a method of
[`is_primitive`](@ref) which returns `true` for `ctx`, `sig`, and both [`ForwardMode`](@ref)
and [`ReverseMode`](@ref). It additionally creates methods of [`frule!!`](@ref) and
[`rrule!!`](@ref) which always return zero / do not increment tangents and fdata.

Users of ChainRules.jl should be familiar with this functionality -- it is morally the same
as `ChainRulesCore.@non_differentiable`.

For example:
```jldoctest; setup = :(using Mooncake: NoRData)
julia> using Mooncake: @zero_derivative, DefaultCtx, zero_lifted, zero_fcodual,
           frule!!, rrule!!, is_primitive, ForwardMode, ReverseMode

julia> foo(x) = 5
foo (generic function with 1 method)

julia> @zero_derivative DefaultCtx Tuple{typeof(foo), Any}

julia> is_primitive(DefaultCtx, ForwardMode, Tuple{typeof(foo), Any}, Base.get_world_counter())
true

julia> is_primitive(DefaultCtx, ReverseMode, Tuple{typeof(foo), Any}, Base.get_world_counter())
true

julia> frule!!(zero_lifted(Val(1), foo), zero_lifted(Val(1), 3.0))
Mooncake.Lifted{Int64, 1, Mooncake.NoDual}(5, Mooncake.NoDual())

julia> rrule!!(zero_fcodual(foo), zero_fcodual(3.0))[2](NoRData())
(NoRData(), 0.0)
```

`Vararg` signatures are also supported. For example
```jldoctest; setup = :(using Mooncake: NoRData)
julia> using Mooncake: @zero_derivative, DefaultCtx, zero_fcodual, rrule!!, is_primitive, ReverseMode

julia> foo_varargs(x...) = 5
foo_varargs (generic function with 1 method)

julia> @zero_derivative DefaultCtx Tuple{typeof(foo_varargs), Vararg}

julia> is_primitive(DefaultCtx, ReverseMode, Tuple{typeof(foo_varargs), Any, Float64, Int}, Base.get_world_counter())
true

julia> rrule!!(zero_fcodual(foo_varargs), zero_fcodual(3.0), zero_fcodual(5))[2](NoRData())
(NoRData(), 0.0, NoRData())
```
Typed and counted `Vararg`s are also supported. For example,
`Tuple{typeof(foo), Vararg{Float64}}` constrains all vararg slots to `Float64`, and
`Tuple{typeof(foo), Vararg{Float64, N}} where {N}` additionally constrains the count.

WARNING: this is only correct if the output of the function does not alias any fields of the
function, or any of its arguments. For example, applying this macro to the function `x -> x`
will yield incorrect results.

As always, you should use [`TestUtils.test_rule`](@ref) to ensure that you've not
made a mistake.

# Signatures Unsupported By This Macro

If the signature you wish to apply `@zero_derivative` to is not supported, you can still
make use of [`zero_derivative`](@ref).

"""
macro zero_derivative(ctx, sig, mode=Mode)
    mode = mode == :ForwardMode ? ForwardMode : mode
    mode = mode == :ReverseMode ? ReverseMode : mode
    return _zero_derivative_impl(ctx, sig, mode)
end

# Returns true if `ex` (an already-escaped expression from parse_signature_expr) is any
# form of Vararg: bare `Vararg`, `Vararg{T}`, or `Vararg{T,N}`.
function _is_vararg_expr(ex)
    ex == Expr(:escape, :Vararg) && return true
    return ex isa Expr &&
           ex.head == :escape &&
           ex.args[1] isa Expr &&
           ex.args[1].head == :curly &&
           ex.args[1].args[1] == :Vararg
end

# Given an escaped Vararg expression and a wrapper type symbol (e.g. :(Mooncake.CoDual)),
# produce the appropriate Vararg type for the rule signature:
#   Vararg        -> Vararg{wrapper}
#   Vararg{T}     -> Vararg{wrapper{<:T}}
#   Vararg{T,N}   -> Vararg{wrapper{<:T},N}
# The inner components T and N are individually re-escaped so they resolve in the
# caller's scope (parse_signature_expr already escaped the whole arg as one unit).
function _vararg_wrapped_type(vararg_esc_expr, wrapper)
    inner = vararg_esc_expr.args[1]
    # Bare `Vararg` maps to `Vararg{wrapper}` without `<:` — any Lifted/CoDual matches,
    # consistent with `Vararg` meaning `Vararg{Any}`.
    inner == :Vararg && return :(Vararg{$wrapper})
    # inner is Expr(:curly, :Vararg, T) or Expr(:curly, :Vararg, T, N)
    T = Expr(:escape, inner.args[2])
    length(inner.args) == 2 && return :(Vararg{$wrapper{<:$T}})
    N = Expr(:escape, inner.args[3])
    return :(Vararg{$wrapper{<:$T},$N})
end

function _zero_derivative_impl(ctx, sig, mode)

    # Parse the signature, and construct the rule definition. If it is a vararg definition,
    # then the last argument requires special treatment.
    arg_type_symbols, where_params = parse_signature_expr(sig)
    arg_names = map(n -> Symbol("x_$n"), eachindex(arg_type_symbols))

    # Detect Vararg in a non-last position, which is invalid Julia and would silently
    # produce a broken rule. Return a throw expression (rather than throwing here) so that
    # the error is raised at runtime and can be caught by @test_throws in tests.
    for t in arg_type_symbols[1:(end - 1)]
        if _is_vararg_expr(t)
            msg =
                "@zero_derivative: `Vararg` may only appear as the last element of " *
                "the signature tuple, but got: $sig"
            return :(throw(ArgumentError($msg)))
        end
    end

    is_vararg = _is_vararg_expr(arg_type_symbols[end])
    if is_vararg
        arg_types_lifted = vcat(
            map(t -> :(Mooncake.Lifted{<:$t}), arg_type_symbols[1:(end - 1)]),
            _vararg_wrapped_type(arg_type_symbols[end], :(Mooncake.Lifted)),
        )
        arg_types_adjoint = vcat(
            map(t -> :(Mooncake.CoDual{<:$t}), arg_type_symbols[1:(end - 1)]),
            _vararg_wrapped_type(arg_type_symbols[end], :(Mooncake.CoDual)),
        )
        splat_symbol = Expr(Symbol("..."), arg_names[end])
        tmp = arg_names[1:(end - 1)]
        body_deriv = Expr(:call, Mooncake.zero_derivative, tmp..., splat_symbol)
        body_adjoint = Expr(:call, Mooncake.zero_adjoint, tmp..., splat_symbol)
    else
        arg_types_lifted = map(t -> :(Mooncake.Lifted{<:$t}), arg_type_symbols)
        arg_types_adjoint = map(t -> :(Mooncake.CoDual{<:$t}), arg_type_symbols)
        body_deriv = Expr(:call, Mooncake.zero_derivative, arg_names...)
        body_adjoint = Expr(:call, Mooncake.zero_adjoint, arg_names...)
    end

    # Construct is_primitive statement. If no mode is provided, then construct a statement
    # which does not escape the mode argument. This will work even if the names `Mooncake`
    # or `Mooncake.Mode` are not available in the scope which calls this macro.
    is_primitive_ex = quote
        function Mooncake._is_primitive(
            ::Type{$(esc(ctx))}, ::Type{<:$mode}, ::Type{<:$(esc(sig))}
        )
            return true
        end
    end

    # Figuring out which mode argument was actually provided is going to be very hard in
    # general, and rather error prone, because the mode might appear as a `Type`, one of
    # several `Symbol`s, or possibly something else not considered. As a result, we always
    # define both the frule and rrule, and rely on the method of `is_primitive` defined
    # above to determine whether or not they do anything. This might inflate the method
    # table a bit for `frule!!` and `rrule!!` unnecessarily, but it will be robust.
    frule_lifted_ex = construct_frule_def(
        arg_names, arg_types_lifted, where_params, body_deriv
    )
    rrule_ex = construct_rrule_def(arg_names, arg_types_adjoint, where_params, body_adjoint)

    return Expr(:block, is_primitive_ex, frule_lifted_ex, rrule_ex)
end

"""
    @zero_adjoint ctx sig

Equivalent to `@zero_derivative ctx sig ReverseMode`. Consult the docstring for
[`@zero_derivative`](@ref) for more information.
"""
macro zero_adjoint(ctx, sig)
    return _zero_derivative_impl(ctx, sig, ReverseMode)
end

#
# Functionality supporting @from_rrule
#

"""
    to_cr_tangent(t)

Convert a Mooncake tangent into a type that ChainRules.jl `rrule`s expect to see.
"""
to_cr_tangent(t::FloatOrComplex) = t
to_cr_tangent(t::Array{<:FloatOrComplex}) = t
to_cr_tangent(t::Array) = map(to_cr_tangent, t)
@static if VERSION >= v"1.11-rc4"
    # An unassigned element, such as an empty slot of a `Dict`, has a zero tangent.
    to_cr_tangent(t::Memory{<:FloatOrComplex}) = t
    function to_cr_tangent(t::Memory)
        return map(
            n -> isassigned(t, n) ? to_cr_tangent(t[n]) : CRC.ZeroTangent(), eachindex(t)
        )
    end
end
to_cr_tangent(::NoTangent) = CRC.NoTangent()
to_cr_tangent(t::Tangent) = CRC.Tangent{Any}(; map(to_cr_tangent, t.fields)...)
to_cr_tangent(t::MutableTangent) = CRC.Tangent{Any}(; map(to_cr_tangent, t.fields)...)
to_cr_tangent(t::Tuple) = CRC.Tangent{Any}(map(to_cr_tangent, t)...)
to_cr_tangent(nt::NamedTuple) = CRC.Tangent{Any}(; map(to_cr_tangent, nt)...)
function to_cr_tangent(x::PossiblyUninitTangent)
    if is_init(x)
        return to_cr_tangent(x.tangent)
    else
        return CRC.ZeroTangent()
    end
end

function to_cr_tangent(t)
    throw(
        ArgumentError(
            "The type $(typeof(t)) is not supported with @from_chainrules or @from_rrule. " *
            "This is because Mooncake.jl does not currently have a method of " *
            "`to_cr_tangent` to handle this type. " *
            "Consider writing a custom rrule!! for your function instead, " *
            "or implement a method of `to_cr_tangent` for this type.",
        ),
    )
end

"""
    mooncake_tangent(p, cr_tangent)

For primal `p` and a tangent used by ChainRules `cr_tangent`, returns the tangent of type
`tangent_type(typeof(p))`. Useful for converting the result of a `ChainRules.frule` into
something that Mooncake can use.
"""
mooncake_tangent(p, ::CRC.NoTangent) = NoTangent()
# Match the primal's precision so packed lanes do not infer a `Union`.
mooncake_tangent(p::P, t::IEEEFloat) where {P<:IEEEFloat} = convert(P, t)
mooncake_tangent(p, t::IEEEFloat) = t
mooncake_tangent(p::Array, t::Array{<:IEEEFloat}) = t
mooncake_tangent(p::Array, t::Array) = map(mooncake_tangent, p, t)
mooncake_tangent(p, t::CRC.ZeroTangent) = zero_tangent(p)
function mooncake_tangent(p::P, t::T) where {P,T<:Tuple}
    return tangent_type(P) == NoTangent ? NoTangent() : map(mooncake_tangent, p, t)
end
function mooncake_tangent(p::P, t::T) where {P<:Tuple,T<:CRC.Tangent}
    return tangent_type(P) == NoTangent ? NoTangent() : map(mooncake_tangent, p, t.backing)
end

function mooncake_tangent(p::T, cr_tangent::T) where {P<:IEEEFloat,T<:Complex{P}}
    return cr_tangent
end

# Convert `ChainRulesCore.NotImplemented` tangents to Mooncake-style `NaN` tangents.
function mooncake_tangent(
    p::T, cr_tangent::CRC.NotImplemented
) where {P<:IEEEFloat,T<:Complex{P}}
    return mooncake_tangent(p, T(P(NaN), P(NaN)))
end

function mooncake_tangent(p::T, cr_tangent::CRC.NotImplemented) where {T<:IEEEFloat}
    return T(NaN)
end

function mooncake_tangent(p, cr_tangent)
    throw(
        ArgumentError(
            "The primal type $(typeof(p)) with ChainRules tangent type $(typeof(cr_tangent)) " *
            "is not supported with @from_chainrules or @from_rrule. " *
            "This is because Mooncake.jl does not currently have a method of " *
            "`mooncake_tangent` to handle this type combination. " *
            "Consider writing a custom rrule!! for your function instead, " *
            "or implement a method of `mooncake_tangent` for this type combination.",
        ),
    )
end

"""
    increment_and_get_rdata!(fdata, zero_rdata, cr_tangent)

Increment `fdata` by the fdata component of the ChainRules.jl-style tangent, `cr_tangent`,
and return the rdata component of `cr_tangent` by adding it to `zero_rdata`.
"""
function increment_and_get_rdata!(::NoFData, r::T, t::T) where {T<:FloatOrComplex}
    return r + t
end
# Plain arrays only: a view's fdata is the parent's, so views need a hand-written `rrule!!`.
function increment_and_get_rdata!(
    f::Array{P}, ::NoRData, t::Array{P}
) where {P<:FloatOrComplex}
    increment!!(f, t)
    return NoRData()
end
increment_and_get_rdata!(::Any, r, ::CRC.NoTangent) = r
function increment_and_get_rdata!(f, r, t::CRC.Thunk)
    return increment_and_get_rdata!(f, r, CRC.unthunk(t))
end

# Tuple tangents from ChainRulesCore require special handling because tuple elements
# may be a mix of types: some with only rdata (e.g., scalars), some with only fdata
# (e.g., arrays), and some with both. These four dispatches for increment_and_get_rdata!
# handle all the possible cases for when the ChainRulesCore.Tangent has Tuple type data.
function increment_and_get_rdata!(f, r, t::CRC.Tangent{P,<:Tuple}) where {P}
    return increment_and_get_rdata!(f, r, t.backing)
end
function increment_and_get_rdata!(f::NoFData, r::Tuple, t::Tuple)
    return map((ri, ti) -> increment_and_get_rdata!(f, ri, ti), r, t)
end
function increment_and_get_rdata!(f::Tuple, r::NoRData, t::Tuple)
    increment!!(f, t)
    return NoRData()
end
function increment_and_get_rdata!(f::Tuple, r::Tuple, t::Tuple)
    return map((fi, ri, ti) -> increment_and_get_rdata!(fi, ri, ti), f, r, t)
end

# If a ChainRulesCore complex tangent is `NotImplemented`, return a `NaN`-filled Mooncake tangent.
function increment_and_get_rdata!(
    f::NoFData, r::Complex{T}, t::CRC.NotImplemented
) where {T<:IEEEFloat}
    return Complex(T(NaN), T(NaN))
end

function increment_and_get_rdata!(f, r::T, t::CRC.NotImplemented) where {T<:IEEEFloat}
    return T(NaN)
end

function increment_and_get_rdata!(f::NoFData, r::NoRData, t::CRC.NotImplemented)
    return NoTangent()
end

function increment_and_get_rdata!(f, r, t)
    throw(
        ArgumentError(
            "The fdata type $(typeof(f)), rdata type $(typeof(r)), and tangent type $(typeof(t)) " *
            "combination is not supported with @from_chainrules or @from_rrule. " *
            "This is because Mooncake.jl does not currently have a method of " *
            "`increment_and_get_rdata!` to handle this type combination. " *
            "Consider writing a custom rrule!! for your function instead, " *
            "or implement a method of `increment_and_get_rdata!` for this type combination.",
        ),
    )
end

"""
    nan_tangent_guard(dy::L, tangent::T) where {L,T}

Guard against NaN propagation in automatic differentiation.  

When `dy = 0`, the corresponding gradient does not contribute to the total  
gradient, so a zero tangent is returned to prevent NaN poisoning.  

Otherwise, return `tangent`.  

Note that this does not fully eliminate gradient poisoning; it relies on  
zero masking (i.e., a strong zero with `dy = 0`) to reduce NaN propagation.
"""
@inline function nan_tangent_guard(
    dy::L, tangent::T
) where {L<:FloatOrComplex,T<:FloatOrComplex}
    return if iszero(dy)
        T(0)
    else
        tangent
    end
end

@is_primitive MinimalCtx ForwardMode Tuple{
    typeof(nan_tangent_guard),L,T
} where {L<:Union{FloatOrComplex,HalfFloat},T<:Union{FloatOrComplex,HalfFloat}}
function frule!!(
    ::Lifted{typeof(nan_tangent_guard),N}, dy::Lifted{L,N}, t::Lifted{T,N}
) where {N,L<:Union{FloatOrComplex,HalfFloat},T<:Union{FloatOrComplex,HalfFloat}}
    dt = ntuple(Val(N)) do k
        if iszero(primal(dy))
            nan_tangent_guard(tangent(dy, k), tangent(t, k))
        else
            tangent(t, k)
        end
    end
    return _lift_from_lanes(nan_tangent_guard(primal(dy), primal(t)), dt)
end

"""
    nondifferentiable_tangent_guard(dy::L, tangent::T) where {L,T}

Handle functions evaluated at non-differentiable points in their domain. See:
https://juliadiff.org/ChainRulesCore.jl/dev/maths/nondiff_points.html

If `dy == 0`, the gradient contributes nothing to the total gradient
calculation, so a zero tangent is returned.

Otherwise, return the user-provided `tangent` (eg, NaN), which may 
be used to signal the presence of a non-differentiable point.
"""
@inline function nondifferentiable_tangent_guard(
    dy::L, tangent::T
) where {L<:FloatOrComplex,T<:FloatOrComplex}
    return if iszero(dy)
        T(0)
    else
        tangent
    end
end

"""
    notimplemented_tangent_guard(dy::Mooncake.Tangent)

Guards the use of a tangent associated with a `ChainRulesCore.NotImplemented` derivative.

If `dy` is nonzero, return a `NaN`-filled value matching the shape and type of `da`, which signals an unknown derivative.

If `dy` is the zero tangent, return a zero-valued tangent in a form compatible with immediate algebraic composition inside Mooncake rules.

This masking ensures that missing derivatives only affect results when they are mathematically required.

!!! note
    This function is defined only for floating-point and complex tangent spaces.
    It cannot support `Int` tangents, since `NaN` is only defined for
    `AbstractFloat` types.
"""
function notimplemented_tangent_guard(dy::L) where {L<:FloatOrComplex}
    return if _dot(dy, dy) != L(0)
        L(NaN)
    else
        L(0)
    end
end

function notimplemented_tangent_guard(dy)
    throw(
        ArgumentError(
            "Mooncake.jl does not currently have a method of " *
            "`notimplemented_tangent_guard` to handle the tangent type $(typeof(dy)). " *
            "Please consider writing a custom notimplemented_tangent_guard or open an issue.",
        ),
    )
end

"""
    frule_wrapper(f::Lifted, args::Lifted...)

Implements an `frule!!` for `f` applied to `args` by calling `ChainRulesCore.frule`.

`ChainRulesCore.frule` computes one JVP per call, so a chunked slot of width `Nw`
is handled by calling it once per lane: lane `k`'s arg tangents come from
`tangent(arg, k)`, and the `Nw` resulting output tangents are packed back into a
single width-`Nw` output slot. Since each lane recomputes the primal, imported frules
must be deterministic and have no hidden state.
"""
function frule_wrapper(fargs::Vararg{Lifted,Nargs}) where {Nargs}
    return _frule_wrapper(Val(_lifted_width(fargs[1])), fargs)
end

function frule_wrapper(
    fkw::Lifted{typeof(Core.kwcall)}, fargs::Vararg{Lifted,Nargs}
) where {Nargs}
    return _frule_wrapper_kw(Val(_lifted_width(fkw)), fargs)
end

@inline function _frule_wrapper(::Val{1}, fargs)
    tangents = tuple_map(to_cr_tangent ∘ last ∘ unlift, fargs)
    Ω, dΩ = CRC.frule(tangents, tuple_map(primal, fargs)...)
    return lift(Ω, mooncake_tangent(Ω, dΩ))
end

@inline function _frule_wrapper(::Val{Nw}, fargs) where {Nw}
    primals = tuple_map(primal, fargs)
    lanes = ntuple(Val(Nw)) do k
        CRC.frule(tuple_map(s -> to_cr_tangent(tangent(s, k)), fargs), primals...)
    end
    Ω = lanes[1][1]
    return _lift_from_lanes(Ω, ntuple(k -> mooncake_tangent(Ω, lanes[k][2]), Val(Nw)))
end

@inline function _frule_wrapper_kw(::Val{1}, fargs)
    primals = map(primal, fargs)
    tangents = map(to_cr_tangent ∘ last ∘ unlift, fargs[2:end])
    Ω, dΩ = Core.kwcall(primals[1], CRC.frule, tangents, primals[2:end]...)
    return lift(Ω, mooncake_tangent(Ω, dΩ))
end

@inline function _frule_wrapper_kw(::Val{Nw}, fargs) where {Nw}
    primals = map(primal, fargs)
    rest = fargs[2:end]
    lanes = ntuple(Val(Nw)) do k
        tangents = map(s -> to_cr_tangent(tangent(s, k)), rest)
        Core.kwcall(primals[1], CRC.frule, tangents, primals[2:end]...)
    end
    Ω = lanes[1][1]
    return _lift_from_lanes(Ω, ntuple(k -> mooncake_tangent(Ω, lanes[k][2]), Val(Nw)))
end

"""
    _lift_from_lanes(y, dys::NTuple{N})

Return the width-`N` slot of `y` whose lane `k` is `dys[k]`, a reverse-mode tangent of `y`.

So `tangent(slot, k) == dys[k]`; `NoTangent()` in every lane is a zero direction. The slot
aliases `y` and copies the lanes. `y` is a real or complex number, a dense array of them, or
a tuple of these; [`lift`](@ref) accepts more types, at width 1.
"""
@inline function _lift_from_lanes(y::P, dys::NTuple{N,Any}) where {P,N}
    return Lifted{P,N}(y, _dual_from_lanes(dual_type(Val(N), P), y, dys))
end

function _dual_from_lanes(
    ::Type{<:Number}, y::T, dys::NTuple{N,T}
) where {T<:FloatOrComplex,N}
    return _scalar_ndual(y, dys)
end
# As for BFloat16, whose V is the lanes themselves.
function _dual_from_lanes(
    ::Type{NTuple{N,T}}, ::T, dys::NTuple{N,T}
) where {T<:AbstractFloat,N}
    return dys
end
# Check axes first, so that a lane of the wrong shape raises whatever its element type.
function _dual_from_lanes(
    ::Type{V}, y::AbstractArray, dys::NTuple{N,AbstractArray}
) where {V<:NDualArray,N}
    Nfwd._check_seed_axes(y, dys)
    return V(y, dys)
end
function _dual_from_lanes(
    ::Type{<:DenseArray{NTuple{N,T}}}, y::AbstractArray{T}, dys::NTuple{N,AbstractArray{T}}
) where {T,N}
    Nfwd._check_seed_axes(y, dys)
    return map(tuple, dys...)
end
# Bottom storage has no partials to preserve. A `NoTangent` may accompany a differentiable
# result (floor, round, sign), so take the canonical zero V rather than assume `NoDual`.
function _dual_from_lanes(
    ::Type, y::AbstractArray{Union{}}, dys::NTuple{N,AbstractArray{Union{}}}
) where {N}
    return zero_dual(Val(N), y)
end
function _dual_from_lanes(::Type, y, ::Tuple{NoTangent,Vararg{NoTangent,M}}) where {M}
    return tangent(zero_lifted(Val(M + 1), y))
end
_dual_from_lanes(::Type{NoDual}, ::Tuple, ::Tuple{Tuple,Vararg{Tuple}}) = NoDual()
function _dual_from_lanes(::Type, y::P, dys::NTuple{N,Tuple}) where {P<:Tuple,N}
    v = map((yi, lanes...) -> tangent(_lift_from_lanes(yi, lanes)), y, dys...)
    (_max_array_headers(P) < 2 || _separate_storage(y)) && return v
    # Positions over one storage must share partials, as in `zero_lifted` but not `zero_dual`;
    # `lift` refuses lanes that differ there.
    foreach(dy -> lift(y, dy), dys)
    return _copy_lanes!(tangent(zero_lifted(Val(N), y)), v)
end
# Width 1's `lift` accepts more shapes, so say which ones a wider result may have.
@noinline function _dual_from_lanes(::Type, y, ::Tuple)
    msg =
        "`_lift_from_lanes` supports results that are " *
        "real or complex IEEE-float scalars, dense `Array`s of those, tuples of those, " *
        "or fully non-differentiable; got an unsupported result of type $(typeof(y)) " *
        "(`@from_chainrules` rules reach this at chunk width > 1). " *
        "Restrict the rule to those result types."
    return throw(ArgumentError(msg))
end

# The array headers a value of type `T` can reach, capped at 2. Fewer than two cannot share
# storage.
function _max_array_headers(::Type{T}) where {T}
    isbitstype(T) && return 0
    T <: _BuiltinArrays && return isbitstype(eltype(T)) ? 1 : 2
    isconcretetype(T) && isstructtype(T) && !ismutabletype(T) || return 2
    return min(2, sum(i -> _max_array_headers(fieldtype(T, i)), 1:fieldcount(T); init=0))
end
# Whether no two positions of `y` can share storage. A value that might hold an array
# elsewhere, such as a `Ref` or a `CuArray`, gives `false`.
function _separate_storage(y::Tuple)
    all(yi -> isbits(yi) || yi isa Array{<:FloatOrComplex}, y) || return false
    owners = map(yi -> yi isa Array ? _storage_id(yi) : nothing, y)
    return all(eachindex(y)) do i
        owners[i] === nothing || all(j -> owners[i] !== owners[j], 1:(i - 1))
    end
end
# Copy the partials of `v` into the storage of `z`, a zero V of the same value. Only a value
# whose lanes are all `NoTangent` reaches the last method without being isbits.
_copy_lanes!(z::Tuple, v::Tuple) = map(_copy_lanes!, z, v)
function _copy_lanes!(z::NDualArray, v::NDualArray)
    copyto!(getfield(z, :partials_block), getfield(v, :partials_block))
    return z
end
_copy_lanes!(z::DenseArray{<:NTuple}, v::DenseArray{<:NTuple}) = copyto!(z, v)
_copy_lanes!(z, v) = isbits(v) ? v : z

function construct_frule_wrapper_def(arg_names, arg_types, where_params)
    body = Expr(:call, frule_wrapper, arg_names...)
    return construct_frule_def(arg_names, arg_types, where_params, body)
end

"""
    rrule_wrapper(f::CoDual, args::CoDual...)

Used to implement `rrule!!`s via `ChainRulesCore.rrule`.

Given a function `foo`, argument types `arg_types`, and a method of `ChainRulesCore.rrule`
which applies to these, you can make use of this function as follows:
```julia
Mooncake.@is_primitive DefaultCtx Tuple{typeof(foo), arg_types...}
function Mooncake.rrule!!(f::CoDual{typeof(foo)}, args::CoDual...)
    return rrule_wrapper(f, args...)
end
```
Assumes that methods of `to_cr_tangent` and `to_mooncake_tangent` are defined such that you
can convert between the different representations of tangents that Mooncake and
ChainRulesCore expect.

Furthermore, it is _essential_ that
1. `f(args)` does not mutate `f` or `args`, and
2. the result of `f(args)` does not alias any data stored in `f` or `args`.

Subject to some constraints, you can use the [`@from_rrule`](@ref) macro to reduce the
amount of boilerplate code that you are required to write even further.
"""
function rrule_wrapper(fargs::Vararg{CoDual,N}) where {N}

    # Run forwards-pass.
    primals = tuple_map(primal, fargs)
    lazy_rdata = tuple_map(Mooncake.lazy_zero_rdata, primals)
    y_primal, cr_pb = CRC.rrule(primals...)
    y_fdata = fdata(zero_tangent(y_primal))

    function pb!!(y_rdata)

        # Construct tangent w.r.t. output.
        cr_tangent = to_cr_tangent(tangent(y_fdata, y_rdata))

        # Run reverse-pass using ChainRules.
        cr_dfargs = cr_pb(cr_tangent)

        # Increment fdata and get rdata.
        return map(fargs, lazy_rdata, cr_dfargs) do x, l_rdata, cr_dx
            return increment_and_get_rdata!(tangent(x), instantiate(l_rdata), cr_dx)
        end
    end
    return CoDual(y_primal, y_fdata), pb!!
end

function rrule_wrapper(::CoDual{typeof(Core.kwcall)}, fargs::Vararg{CoDual,N}) where {N}

    # Run forwards-pass.
    primals = tuple_map(primal, fargs)
    lazy_rdata = tuple_map(lazy_zero_rdata, primals)
    y_primal, cr_pb = Core.kwcall(primals[1], CRC.rrule, primals[2:end]...)
    y_fdata = fdata(zero_tangent(y_primal))

    function pb!!(y_rdata)

        # Construct tangent w.r.t. output.
        cr_tangent = to_cr_tangent(tangent(y_fdata, y_rdata))

        # Run reverse-pass using ChainRules.
        cr_dfargs = cr_pb(cr_tangent)

        # Increment fdata and compute rdata.
        kwargs_rdata = rdata(zero_tangent(primals[1]))
        args_rdata = map(fargs[2:end], lazy_rdata[2:end], cr_dfargs) do x, l_rdata, cr_dx
            return increment_and_get_rdata!(tangent(x), instantiate(l_rdata), cr_dx)
        end
        return NoRData(), kwargs_rdata, args_rdata...
    end
    return CoDual(y_primal, y_fdata), pb!!
end

function construct_rrule_wrapper_def(arg_names, arg_types, where_params)
    body = Expr(:call, rrule_wrapper, arg_names...)
    return construct_rrule_def(arg_names, arg_types, where_params, body)
end

"""
    @from_chainrules ctx sig [has_kwargs=false mode=nothing]

Convenience functionality to assist in using `ChainRuleCore.frule`s and
`ChainRulesCore.rrule`s to write `frule!!`s and `rrule!!`s.

# Arguments

- `ctx`: A Mooncake context type
- `sig`: the signature which you wish to assert should be a primitive in `Mooncake.jl`, and
    use an existing `ChainRulesCore.rrule` or `ChainRulesCore.frule` to implement this functionality.
- `has_kwargs=true`: a `Bool` stating whether or not the function has keyword arguments.
    This feature has the same limitations as `ChainRulesCore.frule` and
    `ChainRulesCore.rrule` and  -- the derivative w.r.t. all kwargs must be zero.
- `mode=nothing`: the mode to produce rules for. By default, produces rules for both forward
    and reverse mode. If `mode=ForwardMode` only rules for forward mode are produced. If
    `mode=ReverseMode` only rules for reverse mode are produced.

# Example Usage

## A Basic Example

```jldoctest; setup = :(using Random: Xoshiro)
julia> using Mooncake: @from_chainrules, DefaultCtx, frule!!, rrule!!, lift,
           NoTangent, zero_fcodual, TestUtils

julia> import ChainRulesCore

julia> foo(x::Real) = 5x;

julia> ChainRulesCore.frule((df, dx), ::typeof(foo), x::Real) = 5x, 5dx;

julia> function ChainRulesCore.rrule(::typeof(foo), x::Real)
           foo_pb(Ω::Real) = ChainRulesCore.NoTangent(), 5Ω
           return foo(x), foo_pb
       end;

julia> @from_chainrules DefaultCtx Tuple{typeof(foo), Base.IEEEFloat}

julia> y = frule!!(lift(foo, NoTangent()), lift(5.0, 2.0));

julia> Mooncake.primal(y), Mooncake.tangent(y, 1)
(25.0, 10.0)

julia> rrule!!(zero_fcodual(foo), zero_fcodual(5.0))[2](1.0)
(NoRData(), 5.0)

julia> # Check that the rule works as intended. Put this in your test suite.
       TestUtils.test_rule(Xoshiro(123), foo, 5.0; is_primitive=true, print_results=false);
```

## An Example with Keyword Arguments and ReverseMode

```jldoctest; setup = :(using Random: Xoshiro)
julia> using Mooncake: @from_chainrules, DefaultCtx, rrule!!, zero_fcodual, TestUtils, ReverseMode

julia> import ChainRulesCore

julia> foo(x::Real; cond::Bool) = cond ? 5x : 4x;

julia> function ChainRulesCore.rrule(::typeof(foo), x::Real; cond::Bool)
           foo_pb(Ω::Real) = ChainRulesCore.NoTangent(), cond ? 5Ω : 4Ω
           return foo(x; cond), foo_pb
       end;

julia> @from_chainrules DefaultCtx Tuple{typeof(foo), Base.IEEEFloat} true ReverseMode

julia> _, pb = rrule!!(
           zero_fcodual(Core.kwcall),
           zero_fcodual((cond=false, )),
           zero_fcodual(foo),
           zero_fcodual(5.0),
       );

julia> pb(3.0)
(NoRData(), NoRData(), NoRData(), 12.0)

julia> # Check that the rule works as intended. Put this in your test suite.
       TestUtils.test_rule(
           Xoshiro(123), Core.kwcall, (cond=false, ), foo, 5.0;
           is_primitive=true, print_results=false, mode=Mooncake.ReverseMode,
       );
```
Notice that, in order to access the kwarg method we must call the method of `Core.kwcall`,
as Mooncake's `rrule!!` does not itself permit the use of kwargs.

# Limitations

It is your responsibility to ensure that
1. calls with signature `sig` do not mutate their arguments,
2. the output of calls with signature `sig` does not alias any of the inputs.

As with all hand-written rules, you should definitely make use of
[`TestUtils.test_rule`](@ref) to verify correctness on some test cases.

# Argument Type Constraints

Many methods of `ChainRuleCore.rrule` are implemented with very loose type constraints.
For example, it would not be surprising to see a method of rrule with the signature
```julia
Tuple{typeof(rrule), typeof(foo), Real, AbstractVector{<:Real}}
```
There are a variety of reasons for this way of doing things, and whether it is a good idea
to write rules for such generic objects has been debated at length.

Suffice it to say, you should not write rules for Mooncake which are so generically
typed.
Rather, you should create rules for the subset of types for which you believe that the
`ChainRulesCore.rrule` will work correctly, and leave this package to derive rules for the
rest.
For example, it is quite common to be confident that a given rule will work correctly for
any `Base.IEEEFloat` argument, i.e. `Union{Float16, Float32, Float64}`, but it is usually
not possible to know that the rule is correct for all possible subtypes of `Real` that
someone might define.

# Conversions Between Different Tangent Type Systems

Under the hood, this functionality relies on three functions: `Mooncake.mooncake_tangent`,
`Mooncake.to_cr_tangent`, and `Mooncake.increment_and_get_rdata!`. These two functions
handle conversion to / from `Mooncake` tangent types and `ChainRulesCore` tangent types.
This functionality is known to work well for simple types, but has not been tested to a
great extent on complicated composite types. If `@from_chainrules` does not work in your
case because the required method of either of these functions does not exist, please open an
issue.
"""
macro from_chainrules(ctx, sig::Expr, has_kwargs::Bool=false, mode=Mode)
    mode = mode == :ForwardMode ? ForwardMode : mode
    mode = mode == :ReverseMode ? ReverseMode : mode
    mode = mode == :Mode ? Mode : mode
    if !(mode === Mode || mode === ForwardMode || mode === ReverseMode)
        throw(
            ArgumentError(
                "@from_chainrules mode must be Mode, ForwardMode, or ReverseMode " *
                "(use unqualified names); got $(mode)",
            ),
        )
    end
    return _from_chainrules_impl(ctx, sig, has_kwargs, mode)
end

function _from_chainrules_impl(ctx, sig::Expr, has_kwargs::Bool, mode)
    arg_type_syms, where_params = parse_signature_expr(sig)
    arg_names = map(n -> Symbol("x_$n"), eachindex(arg_type_syms))
    lifted_arg_types = map(t -> :(Mooncake.Lifted{<:$t}), arg_type_syms)
    codual_arg_types = map(t -> :(Mooncake.CoDual{<:$t}), arg_type_syms)

    # Determine which rules to generate based on mode
    include_frule = (mode === Mode) || (mode === ForwardMode)
    include_rrule = (mode === Mode) || (mode === ReverseMode)

    frule_lifted_expr = if include_frule
        construct_frule_wrapper_def(arg_names, lifted_arg_types, where_params)
    else
        nothing
    end
    rrule_expr = if include_rrule
        construct_rrule_wrapper_def(arg_names, codual_arg_types, where_params)
    else
        nothing
    end

    if has_kwargs
        kw_sig = Expr(:curly, :Tuple, :(typeof(Core.kwcall)), :NamedTuple, arg_type_syms...)
        kw_sig = where_params === nothing ? kw_sig : Expr(:where, kw_sig, where_params...)
        # Type M will be available later on, and will be the mode type.
        kw_is_primitive = quote
            function Mooncake._is_primitive(
                ::Type{$(esc(ctx))}, ::Type{<:$mode}, ::Type{<:$kw_sig}
            )
                return true
            end
        end
        kwargs_frule_lifted_expr = if include_frule
            construct_frule_wrapper_def(
                vcat(:_kwcall, :kwargs, arg_names),
                vcat(
                    :(Mooncake.Lifted{typeof(Core.kwcall)}),
                    :(Mooncake.Lifted{<:NamedTuple}),
                    lifted_arg_types,
                ),
                where_params,
            )
        else
            nothing
        end
        kwargs_rrule_expr = if include_rrule
            construct_rrule_wrapper_def(
                vcat(:_kwcall, :kwargs, arg_names),
                vcat(
                    :(Mooncake.CoDual{typeof(Core.kwcall)}),
                    :(Mooncake.CoDual{<:NamedTuple}),
                    codual_arg_types,
                ),
                where_params,
            )
        else
            nothing
        end
    else
        kw_is_primitive = nothing
        kwargs_frule_lifted_expr = nothing
        kwargs_rrule_expr = nothing
    end

    is_primitive_expr = quote
        function Mooncake._is_primitive(
            ::Type{$(esc(ctx))}, ::Type{<:$mode}, ::Type{<:($(esc(sig)))}
        )
            return true
        end
    end

    exprs = filter(
        !isnothing,
        [
            is_primitive_expr,
            frule_lifted_expr,
            rrule_expr,
            kw_is_primitive,
            kwargs_frule_lifted_expr,
            kwargs_rrule_expr,
        ],
    )
    return Expr(:block, exprs...)
end

"""
    @from_rrule ctx sig [has_kwargs=false]

Equivalent to `@from_chainrules ctx sig has_kwargs ReverseMode`. See
[`@from_chainrules`](@ref) for more information.
"""
macro from_rrule(ctx, sig::Expr, has_kwargs::Bool=false)
    return _from_chainrules_impl(ctx, sig, has_kwargs, ReverseMode)
end
