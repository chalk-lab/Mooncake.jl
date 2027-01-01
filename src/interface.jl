"""
    __value_and_pullback!!(rule, ȳ, f::CoDual, x::CoDual...; y_cache=nothing)

*Note:* this is not part of the public Mooncake.jl interface, and may change without warning.

In-place version of `value_and_pullback!!` in which the arguments have been wrapped in
`CoDual`s. Note that any mutable data in `f` and `x` will be incremented in-place. As such,
if calling this function multiple times with different values of `x`, should be careful to
ensure that you zero-out the tangent fields of `x` each time.
"""
function __value_and_pullback!!(
    rule::R, ȳ::T, fx::Vararg{CoDual,N}; y_cache=nothing
) where {R,N,T}
    fx_fwds = tuple_map(to_fwds, fx)
    __verify_sig(rule, fx_fwds)
    out, pb!! = __call_rule(rule, fx_fwds)
    if y_cache !== nothing && !_can_copy_to_output(y_cache, primal(out))
        # Restore mutated inputs and pop the rule's stacks; `ȳ` is not validated yet.
        pb!!(zero_rdata(primal(out)))
        throw(
            PreparedCacheError(
                "The output no longer fits the cached storage; prepare a new cache."
            ),
        )
    end
    @assert _typeof(tangent(out)) == fdata_type(T)
    increment!!(tangent(out), fdata(ȳ))
    v = if y_cache === nothing
        _copy_output(primal(out))
    else
        _copy_to_output!!(y_cache, primal(out))
    end
    return v, tuple_map((f, r) -> tangent(fdata(tangent(f)), r), fx, pb!!(rdata(ȳ)))
end

function __verify_sig(rule::DerivedRule{<:Any,sig}, fx::Tfx) where {sig,Tfx}
    Pfx = typeof(__unflatten_codual_varargs(_isva(rule), fx, rule.nargs))
    if sig != Pfx
        msg = "signature of arguments, $Pfx, not equal to signature required by rule, $sig."
        throw(ArgumentError(msg))
    end
end

__verify_sig(rule::DebugRRule, fx) = __verify_sig(rule.rule, fx)

# rrule!! doesn't specify specific argument types which must be used, so there's nothing to
# check here.
__verify_sig(::typeof(rrule!!), fx::Tuple) = nothing

struct ValueAndGradientReturnTypeError <: Exception
    msg::String
end

function throw_val_and_grad_ret_type_error(y)
    throw(
        ValueAndGradientReturnTypeError(
            "When calling __value_and_gradient!!, return value of primal must be a " *
            "subtype of IEEEFloat. Instead, found value of type $(typeof(y)).",
        ),
    )
end

struct ValueAndPullbackReturnTypeError <: Exception
    msg::String
end

function Base.showerror(io::IO, err::ValueAndGradientReturnTypeError)
    _print_boxed_error(io, split("ValueAndGradientReturnTypeError: $(err.msg)", '\n'))
end

function Base.showerror(io::IO, err::ValueAndPullbackReturnTypeError)
    _print_boxed_error(io, split("ValueAndPullbackReturnTypeError: $(err.msg)", '\n'))
end

function throw_forward_ret_type_error(y)
    throw(
        ValueAndPullbackReturnTypeError(
            "Found a value of type $(typeof(y)) in output, but output is not permitted to be or contain a pointer. This is because the amount of memory to which it refers is unknown, therefore Mooncake.jl is unable to allocate appropriate memory for its gradients.",
        ),
    )
end

function throw_circular_reference_or_alias_error(y)
    throw(
        ValueAndPullbackReturnTypeError(
            "Object with address $(objectid(y)) and type $(typeof(y)) appears more than once." *
            " Output cannot contain Circular references or aliases",
        ),
    )
end

"""
    __value_and_gradient!!(rule, f::CoDual, x::CoDual...)

*Note:* this is not part of the public Mooncake.jl interface, and may change without warning.

Equivalent to `__value_and_pullback!!(rule, 1.0, f, x...)` -- assumes `f` returns a `Float64`.

```jldoctest; setup = :(using Mooncake; import Mooncake: build_rrule, zero_tangent)
# Set up the problem.
f(x, y) = sum(x .* y)
x = [2.0, 2.0]
y = [1.0, 1.0]
rule = build_rrule(f, x, y)

# Allocate tangents. These will be written to in-place. You are free to re-use these if you
# compute gradients multiple times.
tf = zero_tangent(f)
tx = zero_tangent(x)
ty = zero_tangent(y)

# Do AD.
Mooncake.__value_and_gradient!!(
    rule, Mooncake.CoDual(f, tf), Mooncake.CoDual(x, tx), Mooncake.CoDual(y, ty)
)
# output

(4.0, (NoTangent(), [1.0, 1.0], [2.0, 2.0]))
```
"""
function __value_and_gradient!!(rule::R, fx::Vararg{CoDual,N}) where {R,N}
    fx_fwds = tuple_map(to_fwds, fx)
    __verify_sig(rule, fx_fwds)
    out, pb!! = __call_rule(rule, fx_fwds)
    y = primal(out)
    y isa IEEEFloat || throw_val_and_grad_ret_type_error(y)
    return y, tuple_map((f, r) -> tangent(fdata(tangent(f)), r), fx, pb!!(one(y)))
end

"""
    value_and_pullback!!(rule, ȳ, f, x...; friendly_tangents=false)

Compute the value and pullback of `f(x...)`. If `friendly_tangents=false`,
`ȳ` must be a valid tangent for the primal return by `f(x...)`.
If `friendly_tangents=true`, `ȳ` must be of the same type as the primal returned by `f(x...)`.
It is matched by storage, not by key or index: see [`Config`](@ref).

`rule` should be constructed using `build_rrule`.

*Note:* There are lots of subtle ways to mis-use `value_and_pullback!!`, so we generally
recommend using `value_and_gradient!!` where possible.

*Note:* If calling `value_and_pullback!!` multiple times for various values of `x`, you
should use the same instance of `rule` each time.

*Note:* Arguments that share storage, such as `X` in `value_and_pullback!!(rule, 1.0, dot,
X, X)`, share one gradient, which each position reports. Exceptions, which get gradients of
their own: a `reshape` of an `Array` on Julia 1.10, arrays that `unsafe_wrap` makes over one
buffer, and `CuArray`s that overlap only in part.

*Note:* This method of `value_and_pullback!!` has to first build zero tangents for all its
arguments. This may cause some additional allocations. If this is a problem in your
use-case, consider pre-allocating the `CoDual`s and calling the other method of this
function. The `CoDual`s should be primal-tangent pairs (as opposed to primal-fdata pairs).
There are lots of ways to get this wrong though, so we generally advise against doing this.
"""
# @inline forces specialisation on Vararg with function-valued arguments, avoiding severe
# perf regressions. See https://github.com/chalk-lab/Mooncake.jl/issues/1020.
@inline function value_and_pullback!!(
    rule::R, ȳ, fx::Vararg{Any,N}; friendly_tangents=false
) where {R,N}
    if friendly_tangents
        ȳ_tangent = primal_to_tangent!!(zero_tangent(ȳ), ȳ)
        value, pb = __value_and_pullback!!(rule, ȳ_tangent, __create_coduals(fx)...)
        return value, tangent_to_friendly!!(fx, pb)
    end
    return __value_and_pullback!!(rule, ȳ, __create_coduals(fx)...)
end

"""
    value_and_gradient!!(rule, f, x...; friendly_tangents=false)

Equivalent to `value_and_pullback!!(rule, 1.0, f, x...)`, and assumes `f` returns a
`Union{Float16,Float32,Float64}`.

*Note:* There are lots of subtle ways to mis-use [`value_and_pullback!!`](@ref), so we generally
recommend using `Mooncake.value_and_gradient!!` (this function) where possible. The
docstring for [`value_and_pullback!!`](@ref) is useful for understanding this function though.

An example:
```jldoctest; setup = :(using Mooncake; import Mooncake: build_rrule)
f(x, y) = sum(x .* y)
x = [2.0, 2.0]
y = [1.0, 1.0]
rule = build_rrule(f, x, y)
value_and_gradient!!(rule, f, x, y)

# output

(4.0, (NoTangent(), [1.0, 1.0], [2.0, 2.0]))
```
"""
@inline function value_and_gradient!!(
    rule::R, fx::Vararg{Any,N}; friendly_tangents=false
) where {R,N}
    if friendly_tangents
        value, gradient = __value_and_gradient!!(rule, __create_coduals(fx)...)
        return value, tangent_to_friendly!!(fx, gradient)
    end
    return __value_and_gradient!!(rule, __create_coduals(fx)...)
end

function __create_coduals(args)
    try
        # The `0.0` keeps the result a tuple when no argument has a derivative.
        return tuple_map(CoDual, args, Base.front(zero_tangent((args..., 0.0))))
    catch e
        if e isa StackOverflowError
            error(
                "Found a StackOverFlow error when trying to wrap inputs. This often " *
                "means that Mooncake.jl has encountered a self-referential type. Mooncake.jl " *
                "is not presently able to handle self-referential types, so if you are " *
                "indeed using a self-referential type somewhere, you will need to " *
                "refactor to avoid it if you wish to use Mooncake.jl.",
            )
        else
            rethrow(e)
        end
    end
end

# Whether arrays in `xs` may share memory: a cheap filter, as the full check allocates.
# `false` is certain, except for `unsafe_wrap` and arrays in values without derivatives.
function _is_possibly_aliased(xs::Tuple)
    leaves = _tuple_leaves(xs)
    flat = map(a -> isbits(a) || a isa _BuiltinArrays && isbitstype(eltype(a)), leaves)
    all(flat) || return true
    # Pointers, all of one type: comparing the arrays pairwise dispatches at run time.
    ids = map(a -> isbits(a) ? C_NULL : pointer_from_objref(_storage_id(a)), leaves)
    for i in eachindex(ids), j in 1:(i - 1)
        ids[i] == ids[j] != C_NULL && return true
    end
    return false
end

# Bound tuples of differentiable leaves to 31 entries to limit inference costs.
# Keep larger aggregates whole and omit values whose tangent type is `NoTangent`.
function _tuple_leaves(y)
    tangent_type(typeof(y)) === NoTangent && return ()
    (isbits(y) || ismutable(y) || nfields(y) > 31) && return (y,)
    # Splitting abstract fields would dispatch at run time.
    Base.isdispatchtuple(Tuple{fieldtypes(typeof(y))...}) || return (y,)
    fields = ntuple(i -> isdefined(y, i) ? getfield(y, i) : nothing, Val(nfields(y)))
    leaves = foldl((a, b) -> (a..., b...), map(_tuple_leaves, fields); init=())
    return length(leaves) > 31 ? (y,) : leaves
end

"""
    value_and_derivative!!(rule, f::Lifted, x::Lifted...)
    value_and_derivative!!(rule, (f, df), (x, dx), ...)

Run a forward rule directly, without first constructing a `ForwardCache`.

The `Lifted` interface returns the rule output directly. The tuple interface returns
`(y, dy)` using the rule's native tangent representation.
"""
@inline function value_and_derivative!!(rule::R) where {R}
    throw(
        ArgumentError(
            "`value_and_derivative!!(rule, ...)` expects at least the function input, " *
            "either as `f::Lifted` or `(f, df)`.",
        ),
    )
end

@inline function value_and_derivative!!(rule::R, fx::Vararg{Lifted,N}) where {R,N}
    return __call_rule(rule, fx)
end

@inline function value_and_derivative!!(rule::R, fx::Vararg{Tuple{Any,Any},N}) where {R,N}
    input_primals = tuple_map(first, fx)
    input_tangents = tuple_map(last, fx)
    # Aliased primals must share one partials buffer, or a mutation through one is missing
    # from the other's derivative.
    c = IdDict{Any,Any}()
    input_lifteds = tuple_map(
        (x, dx) -> _lift_internal(x, dx, c), input_primals, input_tangents
    )
    output = __call_rule(rule, input_lifteds)
    return primal(output), last(unlift(output))
end

# Cache types in this file:
# - `Cache`: reusable reverse-mode cache for repeated `value_and_pullback!!` and
#   `value_and_gradient!!` calls.
# - `ForwardCache`: reusable forward-mode cache for repeated `value_and_derivative!!` and
#   `value_and_gradient!!` calls.
# - `HVPCache`: reusable forward-over-reverse cache for repeated `value_and_hvp!!` calls;
#   Hessian helpers reuse this cache rather than introducing a separate Hessian cache type.
# All eight parameters are load-bearing: they keep the prepared reverse cache concrete
# across the cached rule, reusable primal/tangent buffers, and cached input/output specs.
struct Cache{Trule,Ty_cache,Ttangents<:Tuple,Tdests,Tȳ_cache,TJ,TIS<:Tuple,TOS}
    rule::Trule
    # Cache for function output; **primal** type for y.
    y_cache::Ty_cache
    # Cache for internal gradient representation; **tangent** type for (f, x...)
    tangents::Ttangents
    # Pre-allocated friendly-tangent dest tree for (f, x...), built by
    # map(friendly_tangent_cache, fx).  `nothing` when friendly_tangents=false.
    dests::Tdests
    # Cache to convert from friendly to internal representation of ȳ.
    # Tangent type for y, i.e. this is a **tangent** type for y.
    ȳ_cache::Tȳ_cache
    # `(seed, Jacobian)` that the first `value_and_jacobian!!` call allocates, or `nothing`.
    jacobian::TJ
    # Top-level type/size signature for (f, x...), used to reject cache misuse early.
    input_specs::TIS
    # Top-level type/size signature for y = f(x...).
    output_spec::TOS
end

"""
    __exclude_unsupported_output(y)
    __exclude_func_with_unsupported_output(fx)

Required for the robust design of [`value_and_pullback!!`](@ref), [`prepare_pullback_cache`](@ref).
Ensures that `y` or returned value of `fx::Tuple{Tf, Targs...}` contains no aliasing, circular references, `Ptr`s or non differentiable datatypes. 
In the forward pass f(args...) output can only return a "Tree" like datastructure with leaf nodes as primitive types.  
Refer https://github.com/chalk-lab/Mooncake.jl/issues/517#issuecomment-2715202789 and related issue for details.  
Internally calls [`__exclude_unsupported_output_internal!`](@ref).
The design is modelled after `zero_tangent`.
"""
function __exclude_unsupported_output(y::T) where {T}
    __exclude_unsupported_output_internal!(y, Set{UInt}())
    return nothing
end

function __exclude_func_with_unsupported_output(fx)
    _fx = deepcopy(fx)
    _func, _args = _fx[1], _fx[2:end]
    _y = _func(_args...)
    return __exclude_unsupported_output(_y)
end

"""
    __exclude_unsupported_output_internal(y::T, address_set::Set{UInt}) where {T}

For checking if output`y` is a valid Mutable/immutable composite or a primitive type.
Performs a recursive depth first search over the function output `y` with an `isbitstype()` check base case. The visited memory addresses are stored inside `address_set`.
If the set already contains a newly visited address, it errors out indicating an Alias or Circular reference.
Also errors out if `y` is or contains a Pointer.
It is called internally by [`__exclude_unsupported_output(y)`](@ref).
"""
function __exclude_unsupported_output_internal!(y::T, address_set::Set{UInt}) where {T}
    isbitstype(T) && return nothing
    if objectid(y) in address_set
        throw_circular_reference_or_alias_error(y)
    end

    # immutable types are copied on the stack.
    ismutable(y) && push!(address_set, objectid(y))

    # recurse over a composite type's fields.
    for y_sub in fieldnames(T)
        # isdefined() is valid for Mutable Structs, Structs.
        !isdefined(y, y_sub) && continue
        __exclude_unsupported_output_internal!(getfield(y, y_sub), address_set)
    end

    return nothing
end

"""
    _copy_to_output!!(dst::T, src::T)

Copy the contents of `src` to `dst`, with zero or minimal new memory allocation. The type of `dst` and `src` must be the same.
Required as Base.copy!() does not work for all supported primal types. For example, `Base.copy!` does not work for `Core.svec`.
For types with custom copy semantics, overload this function (see `Core.SimpleVector` for an example).
"""
_copy_to_output!!(dst::Number, src::Number) = src

# Type values (DataType, UnionAll, Union), Core.TypeName, Modules, Tasks and Methods
# cannot be deep-copied; return src as-is.
_copy_to_output!!(::Type, src::Type) = src
_copy_to_output!!(::Core.TypeName, src::Core.TypeName) = src
_copy_to_output!!(::P, src::P) where {P<:Union{Module,Task,Method}} = src

# explicit copy for Core.svec
function _copy_to_output!!(dst::SimpleVector, src::SimpleVector)
    return Core.svec(map(_copy_to_output!!, dst, src)...)
end

# copy for Array, Memory
function _copy_to_output!!(dst::P, src::P) where {P<:_BuiltinArrays}
    @inbounds for i in eachindex(src)
        if isassigned(src, i)
            dst[i] = if isassigned(dst, i)
                _copy_to_output!!(dst[i], src[i])
            else
                _copy_output(src[i])
            end
        elseif isassigned(dst, i)
            Base._unsetindex!(dst, i)
        end
    end
    return dst
end

# Tuple, NamedTuple
function _copy_to_output!!(dst::P, src::P) where {P<:Tuple}
    isbitstype(P) && return src
    return map(_copy_to_output!!, dst, src)
end

function _copy_to_output!!(dst::P, src::P) where {P<:NamedTuple}
    isbitstype(P) && return src
    return P(map(_copy_to_output!!, values(dst), values(src)))
end

# Handling structs
function _copy_to_output!!(dst::P, src::P) where {P}
    isbitstype(P) && return src
    # nfields(src) not nfields(P): the latter counts fields of the
    # DataType object itself.
    nf = nfields(src)

    # No Julia-visible fields (e.g. Symbol, String): nothing to update.
    # Overload _copy_to_output!! to customise.
    nf == 0 && return src

    # A field cannot be read while undefined, nor made undefined once set.
    same = ntuple(i -> isdefined(dst, i) == isdefined(src, i), Val(fieldcount(P)))
    all(same) || return _copy_output(src)

    if ismutable(src)
        for src_sub in 1:nf
            if isdefined(src, src_sub)
                # using ccall as setfield! fails for const fields of a mutable struct.
                ccall(
                    :jl_set_nth_field,
                    Cvoid,
                    (Any, Csize_t, Any),
                    dst,
                    src_sub - 1,
                    _copy_to_output!!(getfield(dst, src_sub), getfield(src, src_sub)),
                )
            end
        end

        return dst
    else
        # this allocation is needed for handling undef fields in immutable structs.
        flds = Vector{Any}(undef, nf)
        for src_sub in 1:nf
            if isdefined(src, src_sub)
                flds[src_sub] = _copy_to_output!!(
                    getfield(dst, src_sub), getfield(src, src_sub)
                )
            else
                nf = src_sub - 1  # Assumes if a undefined field is found, all subsequent fields are undefined.
                break
            end
        end

        # when immutable struct object created by non initializing inner constructor. (Base.deepcopy misses this out)
        !isassigned(flds, 1) && return src
        return ccall(:jl_new_structv, Any, (Any, Ptr{Any}, UInt32), P, flds, nf)::P
    end
end

# fallback for invalid type combinations
function _copy_to_output!!(dst::T, src::P) where {T,P}
    throw(
        ArgumentError(
            "Mooncake.jl does not currently have a method " *
            "`_copy_to_output!!` to handle this type combination: " *
            "dst passed is of type $T, while src is a $P. " *
            "This often happens when differentiating over " *
            "non-differentiable types (e.g. integers or booleans).",
        ),
    )
end

# Leave type compatibility to `_copy_to_output!!`.
_can_copy_to_output(dst, src) = true
_can_copy_to_output(::P, ::P) where {P<:Union{Number,Type,Core.TypeName}} = true
function _can_copy_to_output(dst::P, src::P) where {P<:_BuiltinArrays}
    size(dst) == size(src) || return false
    isbitstype(eltype(P)) && return true
    for i in eachindex(src)
        if isassigned(dst, i) && isassigned(src, i)
            _can_copy_to_output(dst[i], src[i]) || return false
        end
    end
    return true
end
function _can_copy_to_output(dst::SimpleVector, src::SimpleVector)
    length(src) <= length(dst) || return false
    return all(i -> _can_copy_to_output(dst[i], src[i]), eachindex(src))
end
@generated function _can_copy_to_output(dst::P, src::P) where {P}
    isbitstype(P) && return true
    checks = map(1:fieldcount(P)) do i
        quote
            if isdefined(dst, $i)
                if isdefined(src, $i)
                    _can_copy_to_output(getfield(dst, $i), getfield(src, $i)) ||
                        return false
                elseif ismutabletype(P)
                    return false
                end
            end
        end
    end
    return Expr(:block, checks..., true)
end

"""
    _copy_output(x::T)

Returns a copy of `x`, of the same type `T`. Allocates new memory for the copy.
Required as Base.copy() does not work for all supported primal types. For example, `Base.copy` does not work for `Core.svec`.
For types with custom copy semantics, overload this function (see `Core.SimpleVector` for an example).
"""
# Type values (DataType, UnionAll, Union), Core.TypeName, Modules, Tasks and Methods
# cannot be deep-copied; return x as-is.
@unstable _copy_output(x::Type) = x
_copy_output(x::Core.TypeName) = x
_copy_output(x::Union{Module,Task,Method}) = x

# Compiled callables hold reflection objects with cyclic references (Method.specializations
# <-> MethodInstance.def), so field-by-field descent never terminates. They are never
# differentiable, so return them as-is: with friendly tangents, `prepare_derivative_cache`
# copies `f`, which may capture a compiled rule, and would otherwise overflow.
_copy_output(x::Core.OpaqueClosure) = x
_copy_output(x::MistyClosure) = x

_copy_output(x::SimpleVector) = Core.svec([map(_copy_output, x_sub) for x_sub in x]...)

# Array, Memory
function _copy_output(x::P) where {P<:_BuiltinArrays}
    temp = similar(x)
    Tx = eltype(P)
    @inbounds for i in eachindex(temp)
        if isassigned(x, i)
            temp[i] = _copy_output(x[i])::Tx
        end
    end
    return temp::P
end

# Tuple, NamedTuple
_copy_output(x::Tuple) = map(_copy_output, x)::typeof(x)
_copy_output(x::NamedTuple) = typeof(x)(map(_copy_output, values(x)))

# mutable composite types, bitstype
function _copy_output(x::P) where {P}
    isbitstype(P) && return x
    # nfields(x) not nfields(P): the latter counts fields of the
    # DataType object itself.
    nf = nfields(x)

    # No Julia-visible fields (e.g. Symbol, String): nothing to copy.
    # Overload _copy_output to customise.
    nf == 0 && return x

    if ismutable(x)
        _copy_output_mutable_cartesian(x, Val(nf))
    else
        _copy_output_immutable_cartesian(x, Val(nf))
    end
end

@generated function _copy_output_mutable_cartesian(x::P, ::Val{nf}) where {P,nf}
    quote
        temp = ccall(:jl_new_struct_uninit, Any, (Any,), P)::P
        Base.Cartesian.@nexprs(
            $nf,
            i -> if isdefined(x, i)
                ccall(
                    :jl_set_nth_field,
                    Cvoid,
                    (Any, Csize_t, Any),
                    temp,
                    i - 1,
                    _copy_output(getfield(x, i)),
                )
            end
        )
        return temp::P
    end
end

@generated function _copy_output_immutable_cartesian(x::P, ::Val{nf}) where {P,nf}
    quote
        Base.Cartesian.@nif(
            $(nf + 1),
            # Assumes if a undefined field is found, all subsequent fields are undefined.
            i -> !isdefined(x, i),
            i -> _copy_output_immutable_cartesian_upto(x, Val(i - 1)),
        )
    end
end
@generated function _copy_output_immutable_cartesian_upto(x::P, ::Val{idx}) where {P,idx}
    idx == 0 && return :(x)
    return quote
        flds = collect(Any, Base.Cartesian.@ntuple($idx, i -> _copy_output(getfield(x, i))))
        # when immutable struct object created by non initializing inner constructor. (Base.deepcopy misses this out)
        return ccall(:jl_new_structv, Any, (Any, Ptr{Any}, UInt32), P, flds, $idx)::P
    end
end

function __exclude_unsupported_output_internal!(
    y::T, address_set::Set{UInt}
) where {T<:_BuiltinArrays}
    if objectid(y) in address_set
        throw_circular_reference_or_alias_error(y)
    end

    # mutable types are always stored on the heap.
    push!(address_set, objectid(y))

    # recurse over iterable collections.
    for i in eachindex(y)
        # isassigned() is valid for Arrays, Memory.
        !isassigned(y, i) && continue
        __exclude_unsupported_output_internal!(y[i], address_set)
    end

    return nothing
end

function __exclude_unsupported_output_internal!(
    y::Union{Tuple,NamedTuple}, address_set::Set{UInt}
)
    map(Base.Fix2(__exclude_unsupported_output_internal!, address_set), y)
    return nothing
end

# in case f(args...) directly outputs a Ptr{T} or it contains a nested Ptr{T}.
function __exclude_unsupported_output_internal!(y::Ptr, ::Set{UInt})
    return throw_forward_ret_type_error(y)
end

"""
    prepare_pullback_cache(f, x...; config=Mooncake.Config())

Returns a cache used with [`value_and_pullback!!`](@ref). See that function for more info.

The API guarantees that tangents are initialized at zero before the first autodiff pass.

!!! note
    Calls `f(x...)` once during cache preparation.
"""
@unstable function prepare_pullback_cache(fx...; config=Config())

    # Clear global caches if requested.
    config.empty_cache && empty_mooncake_caches!()

    # Check that the output of `fx` is supported.
    __exclude_func_with_unsupported_output(fx)

    # Construct rule and tangents.
    interp = get_interpreter(ReverseMode)
    rule = build_rrule(
        interp, Tuple{map(_typeof, fx)...}; config.debug_mode, config.silence_debug_messages
    )
    # A cache cannot zero or return the placeholder tangent of a pointer.
    i = findfirst(x -> x isa Ptr, fx)
    isnothing(i) || _throw_prepared_cache_error(:pointer, i, nothing, typeof(fx[i]))
    tangents = Base.front(zero_tangent((fx..., 0.0)))
    y, rvs!! = __call_rule(rule, map((x, dx) -> CoDual(x, fdata(dx)), fx, tangents))

    # The reverse pass undoes mutations that built the output.
    y_cache = _copy_output(primal(y))
    y_cache = _copy_to_output!!(y_cache, primal(y))

    # Run reverse-pass in order to reset stacks + state.
    rvs!!(zero_rdata(primal(y)))
    dests = config.friendly_tangents ? map(friendly_tangent_cache, fx) : nothing
    ȳ_cache = config.friendly_tangents ? zero_tangent(y_cache) : nothing
    Ty = eltype(y_cache)
    jacobian = if y_cache isa AbstractVector && Ty <: IEEEFloat
        Ref{Tuple{Vector{Ty},Matrix{Ty}}}()
    else
        nothing
    end
    input_specs = map(ValueSpec, fx)
    output_spec = ValueSpec(y_cache)
    return Cache(
        rule, y_cache, tangents, dests, ȳ_cache, jacobian, input_specs, output_spec
    )
end

"""
    value_and_pullback!!(cache::Cache, ȳ, f, x...; args_to_zero=(true, ...))

!!! info
    If `f(x...)` returns a scalar, you should use [`value_and_gradient!!`](@ref), not this
    function.

Computes a 2-tuple. The first element is `f(x...)`, and the second is a tuple containing the
pullback of `f` applied to `ȳ`. The first element is the component of the pullback
associated to any fields of `f`, the second w.r.t the first element of `x`, etc.
If the cache was prepared with `config.friendly_tangents=true`, the pullback uses the same types as
those of `f` and `x`. Otherwise, it uses the tangent types associated to `f` and `x`.

There are no restrictions on what `y = f(x...)` is permitted to return. However, `ȳ` must be
an acceptable tangent for `y`. If the cache was prepared with `config.friendly_tangents=false`,
this means that, for example, it must be true that `tangent_type(typeof(y)) == typeof(ȳ)`.
If the cache was prepared with `config.friendly_tangents=true`, then `typeof(y) == typeof(ȳ)`.
It is matched by storage, not by key or index: see [`Config`](@ref).

As with all functionality in Mooncake, if `f` modifes itself or `x`, `value_and_gradient!!`
will return both to their original state as part of the process of computing the gradient.

!!! info
    `cache` must be the output of [`prepare_pullback_cache`](@ref), and (fields of) `f` and
    `x` must be of the same size and shape as those used to construct the `cache`. This is
    to ensure that the gradient can be written to the memory allocated when the `cache` was
    built. Storage within and among them must also be shared as it was then.

!!! warning
    `cache` owns any mutable state returned by this function, meaning that mutable
    components of values returned by it will be mutated if you run this function again with
    different arguments. Therefore, if you need to keep the values returned by this function
    around over multiple calls to this function with the same `cache`, you should take a
    copy (using `copy` or `deepcopy`) of them before calling again.

The keyword argument `args_to_zero` is a tuple of boolean values specifying which cotangents should be reset to zero before differentiation.
It contains one boolean for each element of `(f, x...)`.
It is used for performance optimizations if you can guarantee that the initial cotangent allocated in `cache` (created by `zero_tangent`) never needs to be zeroed out again.

!!! danger
    Setting an entry to `false` skips resetting that argument's cotangent, so it keeps stale values
    across calls and can silently corrupt gradients — including those of *other* arguments, since
    reverse-mode rules propagate cotangents between them (the pullback of `A \\ b` derives `A`'s
    from `b`'s). It is guaranteed safe only when the argument holds no differentiable data
    (`tangent_type(typeof(arg)) === NoTangent`); a closure over data or a "constant" array does not
    qualify. See [issue #1238](https://github.com/chalk-lab/Mooncake.jl/issues/1238).

# Example Usage
```jldoctest; setup = :(using Mooncake)
f(x, y) = sum(x .* y)
x = [2.0, 2.0]
y = [1.0, 1.0]
cache = Mooncake.prepare_pullback_cache(f, x, y)
Mooncake.value_and_pullback!!(cache, 1.0, f, x, y)

# output

(4.0, (NoTangent(), [1.0, 1.0], [2.0, 2.0]))
```
"""
@inline function value_and_pullback!!(
    cache::Cache,
    ȳ,
    f::F,
    x::Vararg{Any,N};
    args_to_zero::NTuple=ntuple(Returns(true), Val(N + 1)),
) where {F,N}
    fx = (f, x...)
    _check_fits_cache(cache, fx)
    tangents = zero_tangent!!(fx, getfield(cache, :tangents), args_to_zero)
    coduals = tuple_map(CoDual, fx, tangents)
    if isnothing(cache.dests)
        return __value_and_pullback!!(cache.rule, ȳ, coduals...; y_cache=cache.y_cache)
    end
    ȳ_tangent = primal_to_tangent!!(cache.ȳ_cache, ȳ)
    value, pb = __value_and_pullback!!(
        cache.rule, ȳ_tangent, coduals...; y_cache=cache.y_cache
    )
    return value, tangent_to_friendly!!(cache.dests, fx, pb)
end

"""
    prepare_gradient_cache(f, x...; config=Mooncake.Config())

Returns a cache used with [`value_and_gradient!!`](@ref). See that function for more info.

The API guarantees that tangents are initialized at zero before the first autodiff pass.

!!! note
    Calls `f(x...)` once during cache preparation.
"""
@unstable function prepare_gradient_cache(fx...; config=Config())
    config.empty_cache && empty_mooncake_caches!()
    rule = build_rrule(fx...; config.debug_mode, config.silence_debug_messages)
    # A cache cannot zero or return the placeholder tangent of a pointer.
    i = findfirst(x -> x isa Ptr, fx)
    isnothing(i) || _throw_prepared_cache_error(:pointer, i, nothing, typeof(fx[i]))
    tangents = Base.front(zero_tangent((fx..., 0.0)))
    y, rvs!! = __call_rule(rule, map((x, dx) -> CoDual(x, fdata(dx)), fx, tangents))
    primal(y) isa IEEEFloat || throw_val_and_grad_ret_type_error(primal(y))
    rvs!!(zero_tangent(primal(y))) # run reverse-pass to reset stacks + state
    dests = config.friendly_tangents ? map(friendly_tangent_cache, fx) : nothing
    input_specs = map(ValueSpec, fx)
    output_spec = ValueSpec(primal(y))
    return Cache(rule, nothing, tangents, dests, nothing, nothing, input_specs, output_spec)
end

"""
    value_and_gradient!!(cache::Cache, f, x...; args_to_zero=(true, ...))

Computes a 2-tuple. The first element is `f(x...)`, and the second is a tuple containing the
gradient of `f` w.r.t. each argument. The first element is the gradient w.r.t any
differentiable fields of `f`, the second w.r.t the first element of `x`, etc.
If the cache was prepared with `config.friendly_tangents=true`, the pullback uses the same types as
those of `f` and `x`. Otherwise, it uses the tangent types associated to `f` and `x`.

Assumes that `f` returns a `Union{Float16, Float32, Float64}`.

As with all functionality in Mooncake, if `f` modifes itself or `x`, `value_and_gradient!!`
will return both to their original state as part of the process of computing the gradient.

!!! info
    `cache` must be the output of [`prepare_gradient_cache`](@ref), and (fields of) `f` and
    `x` must be of the same size and shape as those used to construct the `cache`. This is
    to ensure that the gradient can be written to the memory allocated when the `cache` was
    built. Storage within and among them must also be shared as it was then.

!!! warning
    `cache` owns any mutable state returned by this function, meaning that mutable
    components of values returned by it will be mutated if you run this function again with
    different arguments. Therefore, if you need to keep the values returned by this function
    around over multiple calls to this function with the same `cache`, you should take a
    copy (using `copy` or `deepcopy`) of them before calling again.

The keyword argument `args_to_zero` is a tuple of boolean values specifying which cotangents should be reset to zero before differentiation.
It contains one boolean for each element of `(f, x...)`.
It is used for performance optimizations if you can guarantee that the initial cotangent allocated in `cache` (created by `zero_tangent`) never needs to be zeroed out again.

!!! danger
    Setting an entry to `false` skips resetting that argument's cotangent, so it keeps stale values
    across calls and can silently corrupt gradients — including those of *other* arguments, since
    reverse-mode rules propagate cotangents between them (the pullback of `A \\ b` derives `A`'s
    from `b`'s). It is guaranteed safe only when the argument holds no differentiable data
    (`tangent_type(typeof(arg)) === NoTangent`); a closure over data or a "constant" array does not
    qualify. See [issue #1238](https://github.com/chalk-lab/Mooncake.jl/issues/1238).

# Example Usage
```jldoctest; setup = :(using Mooncake)
f(x, y) = sum(x .* y)
x = [2.0, 2.0]
y = [1.0, 1.0]
cache = prepare_gradient_cache(f, x, y)
value_and_gradient!!(cache, f, x, y)

# output

(4.0, (NoTangent(), [1.0, 1.0], [2.0, 2.0]))
```
"""
@inline function value_and_gradient!!(
    cache::Cache,
    f::F,
    x::Vararg{Any,N};
    args_to_zero::NTuple=ntuple(Returns(true), Val(N + 1)),
) where {F,N}
    fx = (f, x...)
    _check_fits_cache(cache, fx)
    tangents = zero_tangent!!(fx, getfield(cache, :tangents), args_to_zero)
    coduals = tuple_map(CoDual, fx, tangents)
    value, gradient = __value_and_gradient!!(cache.rule, coduals...)
    return value, tangent_to_friendly!!(cache.dests, fx, gradient)
end

struct ForwardCache{R,IT<:Union{Nothing,Tuple},FG,S<:Tuple,CR,GS}
    rule::R
    input_tangents::IT
    friendly_gradients::FG
    gradient_chunk_size::Int
    gradient_chunk_size_auto::Bool
    input_specs::S
    # `rule` built at width `gradient_chunk_size`.
    chunk_rule::CR
    # `(Ref to f slot, argument slots, gradient buffers, Ref to Jacobian)` for a sweep over
    # float `Vector`s, else `nothing`. `value_and_jacobian!!` fills both `Ref`s.
    gradient_seed::GS
end

# Type and size of an input or output. `T` is a type parameter, not a `DataType` field, so
# that `_check_fits_cache` can compare it as a compile-time constant.
struct ValueSpec{T,S}
    size::S
end

function ValueSpec(x)
    s = x isa AbstractArray ? size(x) : ()
    return ValueSpec{typeof(x),typeof(s)}(s)
end

function Base.show(io::IO, spec::ValueSpec{T}) where {T}
    size_summary = if T <: IEEEFloat || T <: Complex{<:IEEEFloat}
        "scalar"
    elseif T <: AbstractArray
        "size $(spec.size)"
    elseif T <: NamedTuple
        "named tuple"
    elseif T <: Tuple
        "tuple"
    elseif T <: Function
        "function"
    elseif fieldcount(T) > 0 || Base.ismutabletype(T)
        "struct"
    else
        "value"
    end
    return print(io, "$(T) ($size_summary)")
end

struct PreparedCacheError <: Exception
    msg::String
end

function Base.showerror(io::IO, err::PreparedCacheError)
    _print_boxed_error(io, split("PreparedCacheError:\n$(err.msg)", '\n'))
end

function _throw_prepared_cache_error(kind::Symbol, i=0, expected=nothing, got=nothing)
    label = i == 1 ? "`f`" : "`x$(i - 1)`"
    msg = if kind === :arity
        "Cached autodiff call expected $(expected) total arguments `(f, x...)`, got $(got).\n" *
        "Prepared pullback, gradient, derivative, HVP, and Hessian caches must be reused " *
        "with the same top-level argument structure they were prepared with."
    elseif kind === :type
        "Cached autodiff call has a type mismatch for $label.\n" *
        "Expected top-level type: $expected\n" *
        "Got top-level type: $got\n" *
        "Prepared pullback, gradient, derivative, HVP, and Hessian caches must be reused " *
        "with the same top-level argument types they were prepared with."
    elseif kind === :structure
        "Cached autodiff call has an input at $label that does not fit the prepared " *
        "derivative storage. Nested array sizes, value types in abstractly typed slots, " *
        "defined fields and shared storage must be as at preparation, and the input must " *
        "not be storage the cache owns, such as a returned gradient. Prepare a new cache " *
        "for these inputs, or pass a copy."
    elseif kind === :owned
        "An input is an array that the cache owns, such as a returned gradient, and would " *
        "be overwritten. Pass a copy."
    elseif kind === :pointer
        "$label is a `$got`. Prepared caches do not accept pointer arguments: a pointer " *
        "has no storage for its derivative. Pass the array it points into instead."
    else
        "Cached autodiff call has a size mismatch for $label.\n" *
        "Expected top-level size: $expected\n" *
        "Got top-level size: $got\n" *
        "Prepared pullback, gradient, derivative, HVP, and Hessian caches must be reused " *
        "with the same top-level array sizes they were prepared with."
    end
    throw(PreparedCacheError(msg))
end

# Refuse inputs whose top-level types or sizes differ from those in `specs`.
@generated function _check_fits_cache(specs::Tuple, fx::Tuple)
    n = length(specs.parameters)
    m = length(fx.parameters)
    n == m || return :(_throw_prepared_cache_error(:arity, 0, $n, $m))
    checks = Expr(:block)
    for i in 1:n
        T_i = specs.parameters[i].parameters[1]
        push!(
            checks.args,
            quote
                let x_i = fx[$i]
                    typeof(x_i) == $T_i ||
                        _throw_prepared_cache_error(:type, $i, $T_i, typeof(x_i))
                    if x_i isa AbstractArray
                        size(x_i) == specs[$i].size || _throw_prepared_cache_error(
                            :size, $i, specs[$i].size, size(x_i)
                        )
                    end
                end
            end,
        )
    end
    return quote
        $checks
        return nothing
    end
end

# Also refuse cache buffers; `_is_reusable_tangent` checks the tangents of a `Cache`.
# Inlined because a caller not specialised on `f` would otherwise box the whole cache.
@inline function _check_fits_cache(cache, fx::Tuple)
    # `@noinline` here and below keeps that caller small enough to inline and specialise.
    @noinline _check_fits_cache(getfield(cache, :input_specs), fx)
    if cache isa Cache
        ts = getfield(cache, :tangents)
        dests = something(getfield(cache, :dests), ())
        friendly = map(d -> d isa FriendlyTangentCache ? d.buffer : nothing, dests)
        _is_owned_by(fx, (getfield(cache, :y_cache), ts..., friendly...)) &&
            _throw_prepared_cache_error(:owned)
    else
        # Only friendly directions are written into cached tangents.
        ts = getfield(cache, :input_tangents)
        isnothing(ts) || _is_reusable_tangent(fx, ts, false)
    end
    return nothing
end

"""
    zero_tangent!!(x, t, args_to_zero=map(Returns(true), t))

Return a tangent equal to `zero_tangent(x)`, reusing the storage of `t` if it fits `x`.
`t` is a tangent of an earlier value of the same type and top-level sizes, and may be
overwritten: use only the returned tangent. In contrast, `zero_tangent(x, fdata)` keeps the
values in `fdata`. Reused tangents whose entry in `args_to_zero` is `false` keep theirs.

Throws a `PreparedCacheError` if nested sizes, fields or sharing differ from those of `t`.
"""
@noinline function zero_tangent!!(x::Tuple, t::Tuple, args_to_zero=map(Returns(true), t))
    _is_reusable_tangent(x, t, true) &&
        return tuple_map(set_to_zero_maybe!!, t, args_to_zero)
    return Base.front(zero_tangent((x..., 0.0)))
end

# Whether the cached tangents `ts` can serve `fx`. `false` if only a layout differs, so
# new tangents will do. Throws if nested sizes, fields or sharing differ from preparation.
# With `exact`, inputs that share storage must also share tangents, as reverse mode needs.
@inline function _is_reusable_tangent(fx::Tuple, ts::Tuple, exact::Bool)
    fits(seen) = map((x, t) -> _is_reusable_tangent(seen, x, t, exact), fx, ts)
    # Without aliases, `seen` has nothing to track. Test `fx` alone first: deriving the
    # `tangent_type` of a recursive type's own tangent, in `ts`, overflows the stack.
    if !_is_possibly_aliased(fx) && !_is_possibly_aliased((fx, ts))
        all(fits(nothing)) && return true
        # Top-level sizes are validated already; a call that threw may have resized `ts`.
        all(map(x -> isbits(x) || x isa _BuiltinArrays, fx)) && return false
    end
    seen = IdDict{Any,Any}()
    i = findfirst(!, fits(seen))
    isnothing(i) || _throw_prepared_cache_error(:structure, i)
    return !haskey(seen, :moved)
end

# Whether `t` is laid out in memory like the array `x`, with `W` entries per element.
# Compares length and, on 1.11+, spare capacity at both ends. `true` if `x` is no `Array`.
# Rules index `t` as they index `x`, without bounds checks: a mismatch corrupts memory.
@inline _is_same_layout(x, t, W::Int=1) = true
@inline function _is_same_layout(x::Array, t::DenseArray, W::Int=1)
    store = Nfwd._block_storage(t)
    same = length(store) == W * length(x)
    @static if VERSION >= v"1.11-rc4"
        ref, xref = store.ref, x.ref
        offset, xoffset = Core.memoryrefoffset(ref), Core.memoryrefoffset(xref)
        same &= length(ref.mem) == W * length(xref.mem) && offset - 1 == W * (xoffset - 1)
    else
        # Julia 1.10 cannot resize partials that an earlier call reshaped.
        same &= t isa Array || _structural_key(store) === store
    end
    return same
end

# Whether the cached tangent `t` can serve `p`: same nested sizes, types, defined fields and
# sharing. If `exact`, aliases must share tangents. Notes other layouts in `seen`.
function _is_reusable_tangent(seen, p, t, exact::Bool)::Bool
    t isa tangent_type(typeof(p)) || return false
    (isbits(p) || t isa NoTangent) && return true
    # Without aliases, `seen` is `nothing`, and `false` can also mean another layout.
    _is_same_layout(p, t) || (isnothing(seen) ? (return false) : (seen[:moved] = true))
    if ismutable(p) && !isnothing(seen)
        # Pair storage as `zero_tangent` shares it: on 1.10 a `reshape` has its own tangent.
        pid, tid = @static if VERSION >= v"1.11-rc4"
            (_storage_id(p), _storage_id(t))
        else
            (p, t)
        end
        haskey(seen, tid) && return seen[tid] === pid
        (pid === tid || exact && haskey(seen, pid)) && return false
        get!(seen, pid, tid)
        seen[tid] = pid
    end
    if p isa AbstractArray && t isa AbstractArray
        size(p) == size(t) || return false
        p isa _BuiltinArrays && !isbitstype(eltype(p)) || return true
        return all(eachindex(p)) do i
            !isassigned(p, i) ||
                isassigned(t, i) && _is_reusable_tangent(seen, p[i], t[i], exact)
        end
    elseif @static VERSION >= v"1.11-rc4" ? p isa MemoryRef : false
        return Core.memoryrefoffset(p) == Core.memoryrefoffset(t) &&
               _is_reusable_tangent(seen, p.mem, t.mem, exact)
    elseif p isa IdDict
        return all(
            ((k, v),) -> haskey(t, k) && _is_reusable_tangent(seen, v, t[k], exact), p
        )
    elseif t isa Union{Tangent,MutableTangent,Tuple,NamedTuple}
        fields = t isa Union{Tangent,MutableTangent} ? getfield(t, :fields) : t
        # Collect first: inference loses the field types if the recursive call indexes them.
        pairs = ntuple(Val(nfields(p))) do n
            isdefined(p, n) || return nothing, NoTangent()
            return getfield(p, n), getfield(fields, n)
        end
        fits((pn, tn)) = is_init(tn) && _is_reusable_tangent(seen, pn, val(tn), exact)
        return all(map(fits, pairs))
    end
    # A custom tangent type may have its own method, which takes an `IdDict`.
    return !isnothing(seen)
end

# Whether a differentiable input shares memory with an array that the cache overwrites, so
# would change while `f` reads it. An owned array inside a struct is not found.
@noinline function _is_owned_by(xs::Tuple, buffers::Tuple)
    # `map` first: on Julia 1.10, `any` over a tuple of mixed types dispatches at run time.
    owned(x) =
        tangent_type(typeof(x)) !== NoTangent &&
        any(map(o -> ismutable(x) && x === o || Base.mightalias(x, o), buffers))
    return any(map(owned, xs))
end

"""
    tangent_dim(x)

Number of real degrees of freedom in the tangent of `x`, in the order `basis_lifted!!` seeds
them (complex values count real then imaginary). An object reached twice counts once.

Throws an `ArgumentError` if two distinct arrays in `x` share storage and both carry a
derivative: a `reshape` or `vec`, an `Array` beside its own `Memory`, or a 1.11 `Memory`
slice. Arrays that carry none, such as empty ones or `Any` arrays holding only integers, may
share storage with any other. `CuArray`s that overlap only in part count separately.
"""
function tangent_dim(x)
    _has_aliased_arrays(x) && _throw_aliased_arrays()
    return tangent_dim(zero_tangent(x), IdDict{Any,Any}())
end
# The two-argument methods count a tangent; custom tangent types extend them.
@inline tangent_dim(::NoTangent, ::IdDict{Any,Any}) = 0
@inline tangent_dim(::Ptr, ::IdDict{Any,Any}) = 0
@static if VERSION >= v"1.11-rc4"
    @inline tangent_dim(t::MemoryRef, seen::IdDict{Any,Any}) = tangent_dim(t.mem, seen)
end
@inline tangent_dim(::IEEEFloat, ::IdDict{Any,Any}) = 1
@inline tangent_dim(::Complex{<:IEEEFloat}, ::IdDict{Any,Any}) = 2
# Bottom-element storage can have undefined slots but no differentiable content.
@inline tangent_dim(::AbstractArray{Union{}}, ::IdDict{Any,Any}) = 0
@inline function tangent_dim(t::AbstractArray, seen::IdDict{Any,Any})
    haskey(seen, t) && return 0
    seen[t] = nothing
    if _storage_kind(eltype(t)) isa NumericStorage
        return (eltype(t) <: Complex ? 2 : 1) * length(t)
    end
    total = 0
    if t isa _BuiltinArrays
        for i in eachindex(t)
            isassigned(t, i) || continue
            total += tangent_dim(t[i], seen)
        end
    else
        for ti in t
            total += tangent_dim(ti, seen)
        end
    end
    return total
end
@inline function tangent_dim(t::PossiblyUninitTangent, seen::IdDict{Any,Any})
    return is_init(t) ? tangent_dim(val(t), seen) : 0
end
@inline function tangent_dim(
    t::P, seen::IdDict{Any,Any}
) where {P<:Union{Tangent,MutableTangent,Tuple,NamedTuple}}
    if Base.ismutabletype(P)
        haskey(seen, t) && return 0
        seen[t] = nothing
    end
    total = 0
    for n in 1:fieldcount(P)
        isdefined(t, n) && (total += tangent_dim(getfield(t, n), seen))
    end
    return total
end

function tangent_dim(t, ::IdDict{Any,Any})
    throw(
        ArgumentError(
            "Custom tangent $(typeof(t)) needs its own two-argument tangent_dim method."
        ),
    )
end

"""
    prepare_derivative_cache(fx...; config=Mooncake.Config())

Returns a cache used with [`value_and_derivative!!`](@ref). See that function for more info.

!!! note
    Cache construction stays lazy and does not execute `f(x...)`.
"""
@unstable @inline function prepare_derivative_cache(
    f, x::Vararg{Any,N}; config=Config()
) where {N}
    config.empty_cache && empty_mooncake_caches!()
    fx = (f, x...)
    requested_chunk_size = getfield(config, :chunk_size)
    requested_chunk_size = if isnothing(requested_chunk_size)
        0
    else
        Nfwd._nfwd_check_chunk_size(requested_chunk_size)
    end
    gradient_chunk_size_auto = requested_chunk_size == 0
    rule = build_frule(fx...; config.debug_mode, config.silence_debug_messages)
    input_specs = map(ValueSpec, fx)
    # Count without refusing arrays that share storage; `value_and_derivative!!` takes them.
    gradient_chunk_size = let total_dof = tangent_dim(zero_tangent(fx), IdDict{Any,Any}())
        if gradient_chunk_size_auto
            min(total_dof, 8)
        else
            min(total_dof, requested_chunk_size)
        end
    end
    chunk_rule = if gradient_chunk_size > 1
        build_frule(
            fx...;
            chunk_size=gradient_chunk_size,
            config.debug_mode,
            config.silence_debug_messages,
        )
    else
        rule
    end
    gradient_seed =
        if gradient_chunk_size > 0 &&
            (N == 1 || tangent_type(typeof(f)) === NoTangent) &&
            x isa (Tuple{Vector{T},Vararg{Vector{T}}} where {T<:IEEEFloat}) &&
            isconcretetype(eltype(x[1]))
            W = Val(gradient_chunk_size)
            arg_seeds = map(xi -> zero_lifted(W, similar(xi)), x)
            J = Ref(Matrix{eltype(x[1])}(undef, 0, 0))
            f_seed = Ref{Union{Nothing,lifted_type(W, typeof(f))}}(nothing)
            (f_seed, arg_seeds, map(similar, x), J)
        else
            nothing
        end
    friendly = config.friendly_tangents
    return ForwardCache(
        rule,
        friendly ? tuple_map(zero_tangent, fx) : nothing,
        friendly ? FriendlyTangentCache{AsPrimal}(_copy_output(fx)) : nothing,
        gradient_chunk_size,
        gradient_chunk_size_auto,
        input_specs,
        chunk_rule,
        gradient_seed,
    )
end

# Results a forward cache returns, and the copies its `Vector` sweeps restore `x` from.
function _is_owned_by(xs::Tuple, cache::ForwardCache)
    seed = getfield(cache, :gradient_seed)
    seeded = isnothing(seed) ? () : (seed[3]..., last(seed)[], map(primal, seed[2])...)
    dests = getfield(cache, :friendly_gradients)
    friendly = isnothing(dests) ? () : dests.buffer
    return _is_owned_by(xs, (friendly..., seeded...))
end

"""
    value_and_gradient!!(cache::ForwardCache, f, x...)

Compute the value and gradient of a scalar-returning function by forward mode, one
standard-basis direction per degree of freedom of `(f, x...)`, evaluated in chunks of the
cache's chunk width.

This overload exists so callers can prepare a forward cache once, then use it either for
directional derivatives via [`value_and_derivative!!`](@ref) or full gradients.

!!! warning
    `cache` may own the returned gradients: copy them before calling again to keep them.
"""
function value_and_gradient!!(cache::ForwardCache, f::F, x::Vararg{Any,N}) where {F,N}
    input_primals = (f, x...)
    _check_fits_cache(cache, input_primals)
    _is_owned_by(input_primals, cache) && _throw_prepared_cache_error(:owned)
    # Fresh per call: storage shared as the inputs share it now, sized as they are now.
    native_gradients = Base.front(zero_tangent((input_primals..., 0.0)))
    _has_aliased_arrays(f, x) && _throw_aliased_arrays()
    total_dim = tangent_dim(native_gradients, IdDict{Any,Any}())
    # Never scale a basis tangent by a derivative: `Inf * 0` puts NaN in the other entries.
    derivatives = Vector{Float64}(undef, total_dim)
    saved = deep_copyto!!(IdDict{Any,Any}(), x)
    W = max(getfield(cache, :gradient_chunk_size), 1)
    local y
    for start in 1:W:max(total_dim, 1)
        slots = ntuple(k -> start + k - 1, Val(W))
        # One joint seed lets basis directions reach aliased captures.
        vs = tangent(basis_lifted!!(zero_lifted(Val(W), input_primals), slots))
        lifted = ntuple(Val(N + 1)) do i
            p = input_primals[i]
            Lifted{typeof(p),W}(p, vs isa NoDual ? vs : vs[i])
        end
        output = try
            value_and_derivative!!(cache, lifted...)
        catch
            # Not `finally`: on an error, Julia 1.10 and 1.11 then copy `y`, and can crash if
            # it is still unassigned (julia#66041).
            deep_copyto!!(x, saved)
            rethrow()
        end
        # An in-place `f` must not compound across chunks or leak to the caller.
        deep_copyto!!(x, saved)
        if start == 1
            y = primal(output)
            y isa IEEEFloat || throw_val_and_grad_ret_type_error(y)
        end
        for k in 1:min(W, total_dim - start + 1)
            derivatives[slots[k]] = tangent(output, k)
        end
    end
    if total_dim > 0
        seed = basis_lifted!!(zero_lifted(Val(1), input_primals), (derivatives,))
        # Add, not assign: this throws if `f` shrank an array it captures.
        native_gradients = increment!!(native_gradients, tangent(seed, 1))
    end

    dests = cache.friendly_gradients
    return y, tangent_to_friendly!!(dests, input_primals, native_gradients)
end

"""
    deep_copyto!!(saved::IdDict{Any,Any}, x)
    deep_copyto!!(x::Tuple, saved::IdDict{Any,Any})
    deep_copyto!!(x::Vector{T}, saved::Vector{T}) where {T<:IEEEFloat}

Save the contents of the mutable objects reachable from `x` in `saved`, or write them back.
For a float vector, `saved` is a copy of it.

Like `copyto!`, this copies the second argument into the first, but it follows references as
`deepcopy` does. Unlike `deepcopy`, it makes no second `x`: `saved` maps each object to a
shallow copy of its contents, and restoring refills the same objects. Identities, aliases and
`Dict` order survive, even if a field was replaced or an array resized in between.

Not saved: RNGs, `BigInt`s, `BigFloat`s, types, modules, compiled closures and the elements of a
`Core.SimpleVector`. A field undefined when saved is not cleared again.
"""
function deep_copyto!!(saved::IdDict{Any,Any}, x)
    isbits(x) && return saved
    # Not saved: RNGs must keep advancing, a restored `BigInt` could point at freed memory,
    # and nothing mutates a compiled closure's cyclic reflection objects.
    x isa Union{Type,Module,Core.TypeName,Core.OpaqueClosure,MistyClosure} && return saved
    x isa Union{AbstractRNG,BigInt,BigFloat} && return saved
    haskey(saved, x) && return saved
    if x isa DenseArray && (x isa _BuiltinArrays || isbitstype(eltype(x)))
        saved[x] = copy(x)
        isbitstype(eltype(x)) && return saved
        foreach(i -> isassigned(x, i) && deep_copyto!!(saved, x[i]), eachindex(x))
    else
        fields = Tuple(n => getfield(x, n) for n in 1:nfields(x) if isdefined(x, n))
        ismutable(x) && (saved[x] = fields)
        foreach(p -> deep_copyto!!(saved, last(p)), fields)
    end
    return saved
end

function deep_copyto!!(x::Tuple, saved::IdDict{Any,Any})
    for (obj, old) in saved
        if old isa Tuple
            for (n, v) in old
                getfield(obj, n) === v && continue
                atomic = Base.isfieldatomic(typeof(obj), n)
                setfield!(obj, n, v, atomic ? :sequentially_consistent : :not_atomic)
            end
        else
            length(obj) == length(old) || resize!(obj, length(old))
            copyto!(obj, old)
        end
    end
    return x
end

function deep_copyto!!(x::Vector{T}, saved::Vector{T}) where {T<:IEEEFloat}
    length(x) == length(saved) || resize!(x, length(saved))
    return copyto!(x, saved)
end

# Scalar `value_and_gradient!!` fast path: a single width-1 forward evaluation. A
# differentiable `f` carries degrees of freedom of its own, so it takes the generic path.
@inline function value_and_gradient!!(
    cache::ForwardCache, f::F, x::T
) where {F,T<:IEEEFloat}
    tangent_type(F) === NoTangent || return invoke(
        value_and_gradient!!, Tuple{ForwardCache,Any,Vararg{Any}}, cache, f, x
    )
    _check_fits_cache(cache, (f, x))
    output = __call_rule(cache.rule, (lift(f, NoTangent()), lift(x, one(x))))
    y = primal(output)
    y isa IEEEFloat || throw_val_and_grad_ret_type_error(y)
    native_gradients = (NoTangent(), last(unlift(output)))
    return y, tangent_to_friendly!!(cache.friendly_gradients, (f, x), native_gradients)
end

"""
    zero_lifted!!(::Val{N}, x, s)

Return a slot equal to `zero_lifted(Val(N), x)`, reusing the partials of `s` if they fit.
`s` is `nothing` or a slot whose partials may be overwritten: use only the returned slot.
Partials are reused for a `Vector` of the same layout, and otherwise only for the same `x`.
"""
zero_lifted!!(w::Val, x, ::Nothing) = zero_lifted(w, x)
@inline function zero_lifted!!(w::Val{N}, x::P, s::Lifted{P,N}) where {N,P}
    fits = P <: Vector || primal(s) === x
    v = fits ? _zero_lifted_internal!!(w, x, tangent(s)) : nothing
    return isnothing(v) ? zero_lifted(w, x)::typeof(s) : typeof(s)(x, v)
end

# The forward value `v` with zero partials, or `nothing` if they cannot be reused.
@inline function _zero_lifted_internal!!(w::Val, x, v)
    return isbits(v) ? _zero_dual_internal(w, x, NoCache()) : nothing
end
@inline function _zero_lifted_internal!!(w::Val, x, v::ImmutableDual)
    fields = _zero_lifted_internal!!(w, x, v.fields)
    return isnothing(fields) ? nothing : typeof(v)(fields)
end
@inline function _zero_lifted_internal!!(w::Val, x, v::PossiblyUninitTangent)
    u = _zero_lifted_internal!!(w, x, val(v))
    return isnothing(u) ? nothing : typeof(v)(u)
end
# Unrolled: a tuple of values that may each be `nothing` would allocate.
@generated function _zero_lifted_internal!!(w::Val, x, v::Union{Tuple,NamedTuple})
    vs = [Symbol(:v, i) for i in 1:fieldcount(v)]
    steps = map(eachindex(vs), vs) do i, vi
        quote
            isdefined(x, $i) || return nothing
            $vi = _zero_lifted_internal!!(w, getfield(x, $i), v[$i])
            isnothing($vi) && return nothing
        end
    end
    return Expr(:block, Expr(:meta, :inline), steps..., :(return $v(($(vs...),))))
end
@inline function _zero_lifted_internal!!(
    ::Val, x, v::NDualArray{<:Any,W,<:Any,<:Array}
) where {W}
    block = getfield(v, :partials_block)
    _is_same_layout(x, block, W) || return nothing
    fill!(Nfwd._block_storage(block), zero(eltype(block)))
    return typeof(v)(x, block)
end

# The slots must hold the caller's own vectors, which `f` may also reach as globals. The
# cached slots keep copies to restore them from.
function value_and_gradient!!(
    cache::ForwardCache, f::F, x1::Vector{T}, x_rest::Vararg{Vector{T},M}
) where {F,T<:IEEEFloat,M}
    xs = (x1, x_rest...)
    seed = getfield(cache, :gradient_seed)
    seed isa Tuple && tangent_type(F) === NoTangent || return invoke(
        value_and_gradient!!, Tuple{ForwardCache,Any,Vararg{Any}}, cache, f, xs...
    )
    _, arg_seeds, grad_bufs = seed
    W = _lifted_width(first(arg_seeds))
    ws = map(s -> Val(_lifted_width(s)), arg_seeds)
    f_slot = Lifted{F,W}(f, NoDual())
    _check_fits_cache(cache, (f, xs...))
    _is_owned_by((f, xs...), cache) && _throw_prepared_cache_error(:owned)
    shared = _is_possibly_aliased(xs)
    shared && _has_aliased_arrays(xs) && _throw_aliased_arrays()
    # A repeated argument shares the slot, dimensions and gradient of its first position.
    firsts = map(x -> findfirst(y -> y === x, xs)::Int, xs)
    dims = ntuple(i -> firsts[i] == i ? length(xs[i]) : 0, Val(M + 1))
    saved = map(s -> tangent(s).primal, arg_seeds)
    foreach(copyto!, saved, xs)
    total_dim = sum(dims)
    local y
    try
        for start in 1:W:total_dim
            start > 1 && foreach(deep_copyto!!, xs, saved)
            seeds = arg_seeds = map(zero_lifted!!, ws, xs, arg_seeds)
            offset = 0
            for i in 1:(M + 1)
                basis_lifted!!(seeds[i], ntuple(k -> start + k - 1, Val(W)) .- offset)
                offset += dims[i]
            end
            slots = shared ? map(i -> seeds[i], firsts) : seeds
            output = __call_rule(getfield(cache, :chunk_rule), (f_slot, slots...))
            y = primal(output)
            y isa IEEEFloat || throw_val_and_grad_ret_type_error(y)
            offset = 0
            for i in 1:(M + 1)
                for k in 1:W
                    elem = start + k - 1 - offset
                    1 <= elem <= dims[i] && (grad_bufs[i][elem] = tangent(output, k))
                end
                offset += dims[i]
            end
        end
    finally
        foreach(deep_copyto!!, xs, saved)
    end
    native_gradients = (NoTangent(), map(i -> grad_bufs[i], firsts)...)
    return y, tangent_to_friendly!!(cache.friendly_gradients, (f, xs...), native_gradients)
end

"""
    value_and_derivative!!(cache::ForwardCache, f::Lifted, x::Vararg{Lifted,N})

Returns a `Lifted` containing the result of applying forward-mode AD to compute the
(Fréchet) derivative of `primal(f)` at the primal values in `x` in the direction of the
tangent values in `f` and `x`. The slots must all have chunk width 1 or the cache's chunk
width; for other widths, build a rule with `build_frule(f, x...; chunk_size)` and use the
rule-taking form.
"""
function value_and_derivative!!(
    cache::ForwardCache, f::Lifted, x::Vararg{Lifted,N}
) where {N}
    fx = (f, x...)
    _check_fits_cache(cache.input_specs, map(primal, fx))
    widths = map(_lifted_width, fx)
    all(==(1), widths) && return __call_rule(cache.rule, fx)
    W = getfield(cache, :gradient_chunk_size)
    all(==(W), widths) || throw(
        ArgumentError(
            "`Lifted` inputs have chunk widths $widths, but this cache's rules have chunk " *
            "widths 1 and $W. Use `build_frule(f, x...; chunk_size)` and the " *
            "rule-taking `value_and_derivative!!(rule, f, x...)` for other widths.",
        ),
    )
    return __call_rule(cache.chunk_rule, fx)
end

"""
    value_and_derivative!!(cache::ForwardCache, (f, df), (x, dx), ...)

Returns a tuple `(y, dy)` containing the result of applying forward-mode AD to compute the (Fréchet) derivative of `primal(f)` at the primal values in `x` in the direction of the tangent values contained in `df` and `dx`.

Tuples are used as inputs and outputs instead of `Lifted` slots to accommodate the case where internal Mooncake tangent types do not coincide with tangents provided by the user (in which case we translate between "friendly tangents" and internal tangents using cache storage).

!!! info
    `cache` must be the output of [`prepare_derivative_cache`](@ref), and (fields of) `f` and `x` must be of the same size and shape as those used to construct the `cache`. This is to ensure that the gradient can be written to the memory allocated when the `cache` was built.

!!! warning
    `cache` owns any mutable state returned by this function, meaning that mutable components of values returned by it will be mutated if you run this function again with different arguments. Therefore, if you need to keep the values returned by this function around over multiple calls to this function with the same `cache`, you should take a copy (using `copy` or `deepcopy`) of them before calling again.

Friendly tangents are matched by storage, not by key or index: see [`Config`](@ref).
"""
@inline function value_and_derivative!!(
    cache::ForwardCache, f::Tuple{Any,Any}, x::Vararg{Tuple{Any,Any},M}
) where {M}
    fx = (f, x...)
    primals = tuple_map(first, fx)
    dxs = tuple_map(last, fx)
    _check_fits_cache(cache, primals)
    if isnothing(cache.input_tangents)
        # `lift` reads a `NoTangent` for a differentiable primal as a zero derivative.
        all(tuple_map((p, dp) -> dp isa tangent_type(typeof(p)), primals, dxs)) || throw(
            ArgumentError(
                "Tangent types do not match primal types: got $(typeof(dxs)) for " *
                "primals $(typeof(primals)). Supply internal tangents, e.g. " *
                "`Mooncake.zero_tangent(x)`.",
            ),
        )
        return value_and_derivative!!(cache.rule, fx...)
    end
    # The cached tangents share storage as the primals do, so conflicting directions for one
    # object would overwrite each other there; `lift` refuses them in tangents of their own.
    tangents = if _is_possibly_aliased(primals)
        tuple_map(dx -> primal_to_tangent!!(zero_tangent(dx), dx), dxs)
    else
        tuple_map(primal_to_tangent!!, cache.input_tangents, dxs)
    end
    y, dy = value_and_derivative!!(cache.rule, tuple_map(tuple, primals, tangents)...)
    return y, tangent_to_friendly!!(y, dy)
end

# `fwd_cache` is the derivative cache for `grad_f`. For non-primitive `f`, the compiled
# inner rrule is built once at prep and lives in the `DerivedFoRRule` captured by `grad_f`.
"""
    HVPCache

Cache type used by [`prepare_hvp_cache`](@ref) and [`prepare_hessian_cache`](@ref) for
repeated Hessian-vector product and Hessian evaluations.
"""
struct HVPCache{Tf,Tgrad_cache,Tgrad_f,Tgrad_tangent,Tfwd_cache,TOS,THB}
    f::Tf
    # The reverse cache whose tangents `grad_f` writes; inputs are checked against it.
    grad_cache::Tgrad_cache
    grad_f::Tgrad_f
    # Zero tangent of `grad_f`, reusable while its captures keep their shape. An HVP builds
    # its own if a capture may share storage with an argument, whose direction it takes.
    grad_tangent::Tgrad_tangent
    fwd_cache::Tfwd_cache
    output_spec::TOS
    # Hessian-assembly buffers populated by `prepare_hessian_cache`, `nothing` for caches
    # built via `prepare_hvp_cache`. `value_gradient_and_hessian!!` writes into these.
    # Layout: `(; H_blocks::Tuple, grads::Tuple, vs::Tuple)`.
    hess_buffers::THB
end

function Base.show(io::IO, cache::Union{Cache,ForwardCache,HVPCache})
    mode = if cache isa Cache
        "reverse"
    else
        cache isa ForwardCache ? "forward" : "forward_over_reverse"
    end
    print(io, "Mooncake.", nameof(typeof(cache)), "(mode=:", mode)
    if !(cache isa HVPCache)
        friendly = cache isa Cache ? cache.dests : cache.input_tangents
        print(io, ", friendly_tangents=", !isnothing(friendly))
    end
    if cache isa ForwardCache
        auto = cache.gradient_chunk_size_auto ? " (auto)" : ""
        print(io, ", chunk_size=", cache.gradient_chunk_size, auto)
    end
    specs = cache isa HVPCache ? cache.fwd_cache.input_specs : cache.input_specs
    return print(io, ", inputs=", length(specs) - 1, ")")
end

function Base.show(io::IO, ::MIME"text/plain", cache::Union{Cache,ForwardCache,HVPCache})
    mode = if cache isa Cache
        "reverse"
    else
        cache isa ForwardCache ? "forward" : "forward_over_reverse"
    end
    print(io, "Mooncake.", nameof(typeof(cache)), "\n  mode: ", mode)
    if !(cache isa HVPCache)
        friendly = cache isa Cache ? cache.dests : cache.input_tangents
        print(io, "\n  friendly_tangents: ", !isnothing(friendly))
    end
    if cache isa ForwardCache
        auto = cache.gradient_chunk_size_auto ? " (auto)" : ""
        print(io, "\n  chunk_size: ", cache.gradient_chunk_size, auto)
    end
    specs = cache isa HVPCache ? cache.fwd_cache.input_specs : cache.input_specs
    print(io, "\n  inputs: ", length(specs) - 1)
    for i in 2:length(specs)
        print(io, "\n  input_", i - 1, ": ", specs[i])
    end
    cache isa ForwardCache || print(io, "\n  output: ", cache.output_spec)
    return nothing
end

"""
    prepare_hvp_cache(f, x...; config=Mooncake.Config())

Prepare a cache for computing Hessian-vector products (HVPs) of `f`. Returns an `HVPCache`
for use with [`value_and_hvp!!`](@ref).

`f` must map `x...` to a scalar. Multiple arguments are supported: see
[`value_and_hvp!!`](@ref) for the calling convention.

The cache compiles an outer forward-mode rule over an inner reverse-mode gradient. The
inner rule is compiled only once regardless of how many HVPs are subsequently evaluated.

*Note:* `cache` is tied to the types and shapes of `x...`. Evaluating at a different point
is fine, but changing the shapes requires a new cache.

!!! note
    Calls `f(x...)` during cache preparation (via inner gradient and derivative caches).

```jldoctest; setup = :(using Mooncake)
f(x) = sum(x .* x)
x = [1.0, 2.0]
cache = Mooncake.prepare_hvp_cache(f, x)
f_val, gradient, hvp = Mooncake.value_and_hvp!!(cache, f, [1.0, 0.0], x)
f_val ≈ 5.0 && gradient ≈ [2.0, 4.0] && hvp ≈ [2.0, 0.0]

# output

true
```
"""
@unstable @inline function prepare_hvp_cache(
    f::F, x::Vararg{Any,N}; config=Config()
) where {F,N}
    N == 0 && throw(ArgumentError("prepare_hvp_cache requires at least one x argument"))
    _has_aliased_arrays(f, x) && _throw_aliased_arrays()
    # Built even on the derived path, which bypasses `grad_cache.rule`: it validates that
    # `f` returns an `IEEEFloat` and supplies the tangent buffers and `output_spec` below.
    grad_cache = prepare_gradient_cache(f, x...; config)

    # `DerivedFoRRule` wraps a pre-built `Lifted` rule slot so forward AD reuses
    # the rule's forward-mode-compiled dual callables; letting `zero_tangent` re-derive
    # them leaks reverse-mode primitives (e.g. inlined `IdDict()`) into the forward IR.
    # `DerivedFoRRule{Nothing}` instead means `f` is itself a reverse-mode primitive: no
    # derived rule to carry, so `grad_f` uses `grad_cache.rule` directly.
    for_rule = compile_for_rule(f, x...; debug_mode=config.debug_mode)

    # `grad_f` captures only the rule and these buffers: capturing `grad_cache` would make
    # `zero_tangent(grad_f)` build dual callables over MistyClosure IR it never runs.
    rule = for_rule isa DerivedFoRRule{Nothing} ? grad_cache.rule : for_rule
    tangents = grad_cache.tangents
    grad_f =
        (ys...) -> begin
            inner_rule = rule isa DerivedFoRRule ? get_inner_rrule(rule) : rule
            fx = (f, ys...)
            zeroed = zero_tangent!!(fx, tangents)
            coduals = tuple_map(CoDual, fx, zeroed)
            val, grad = __value_and_gradient!!(inner_rule, coduals...)
            # Drop the gradient w.r.t. f itself (always index 1).
            (val, N == 1 ? grad[2] : Base.tail(grad))
        end
    # Always native: `value_and_hvp!!` converts friendly tangents outside the derivative.
    (; debug_mode, silence_debug_messages, chunk_size) = config
    native = Config(; debug_mode, silence_debug_messages, chunk_size)
    fwd_cache = prepare_derivative_cache(grad_f, x...; config=native)
    return HVPCache(
        f,
        grad_cache,
        grad_f,
        zero_tangent(grad_f),
        fwd_cache,
        getfield(grad_cache, :output_spec),
        nothing,
    )
end

function _make_hessian_buffers(::Type{T}, xs::Tuple) where {T}
    # `similar`/`zero_tangent` rather than `zeros`: GPU inputs need device-resident buffers.
    ns = tuple_map(length, xs)
    nargs = length(xs)
    # H_blocks[k][j] = ∂²f/∂xk∂xj, shape ns[k] × ns[j]; block (k, j) receives columns
    # of the arg-k HVP, so it lives on arg k's device.
    H_blocks = ntuple(
        k -> ntuple(j -> fill!(similar(xs[k], ns[k], ns[j]), zero(T)), nargs), nargs
    )
    grads = zero_tangent(xs)
    vs = zero_tangent(xs)
    return (; H_blocks, grads, vs)
end

"""
    value_and_hvp!!(cache::HVPCache, f, v, x...)

Given a cache prepared by [`prepare_hvp_cache`](@ref), compute the gradient of `f` at
`x...` and the Hessian-vector product `H v`.

**Single argument:** `v` is the tangent direction, passed as `(v,)` if it is itself a tuple;
returns `(f(x), ∇f(x), H(x)v)`. For `f: Rⁿ → R` with `x::Vector{Float64}`, the gradient and
HVP are `Vector{Float64}`.

**Multiple arguments:** `v` must be a tuple of tangent directions (one per argument);
returns `(f(x...), (∇f_x1, ∇f_x2, ...), (h1, h2, ...))` where
`hk = ∑_j (∂²f/∂xk∂xj) v[j]` is the joint Hessian-vector product for argument `xk`.

If the cache was prepared with `config.friendly_tangents=true`, each direction has the type
of its argument, and gradients and HVPs are returned as [`value_and_gradient!!`](@ref) does.
Friendly tangents are matched by storage, not by key or index: see [`Config`](@ref).

!!! warning
    `cache` must be the output of [`prepare_hvp_cache`](@ref), and `f` must be the same
    function object used to construct `cache`. All `x` arguments must have the same sizes
    and element types as used to construct the cache.

!!! warning
    `cache` owns the mutable state in the returned values. Take a copy before calling again
    if you need to retain previous results.

!!! warning
    `HVPCache` is not safe for concurrent reuse across threads. Use a separate cache per
    task/thread if calls may overlap in time.

```jldoctest; setup = :(using Mooncake)
f(x) = sum(x .* x)
x = [1.0, 2.0]
cache = Mooncake.prepare_hvp_cache(f, x)
f_val, gradient, hvp = Mooncake.value_and_hvp!!(cache, f, [1.0, 0.0], x)
f_val ≈ 5.0 && gradient ≈ [2.0, 4.0] && hvp ≈ [2.0, 0.0]

# output

true
```
"""
@inline function value_and_hvp!!(cache::HVPCache, f::F, v, x1::T1) where {F,T1}
    return value_and_hvp!!(cache, f, (v,), x1)
end

@inline function value_and_hvp!!(
    cache::HVPCache, f::F, v::Tuple, x1::T1, xrest::Vararg{Any,N}
) where {F,T1,N}
    all_x = (x1, xrest...)
    cache.f === f || throw(
        ArgumentError("`f` must be the same function object used to construct `cache`")
    )
    _check_fits_cache(cache.fwd_cache.input_specs, (cache.grad_f, all_x...))
    _has_aliased_arrays(f, all_x) && _throw_aliased_arrays()
    _check_fits_cache(cache.grad_cache, (f, all_x...))
    # Refuses a resized capture, which `grad_tangent` would not fit either.
    _is_reusable_tangent((f, all_x...), cache.grad_cache.tangents, true)
    length(v) == length(all_x) ||
        throw(ArgumentError("Expected one tangent direction per primal argument"))
    friendly = !isnothing(cache.grad_cache.dests)
    dxs = friendly ? tuple_map(dx -> primal_to_tangent!!(zero_tangent(dx), dx), v) : v
    df = cache.grad_tangent
    # Captures aliased with an argument receive its direction; other captures stay fixed.
    # `value_and_derivative!!` refuses directions of the wrong type.
    if _is_possibly_aliased((f, all_x...)) && dxs isa tangent_type(typeof(all_x))
        lift(all_x, dxs)  # refuses conflicting directions
        ds = Base.front(zero_tangent((cache.grad_f, all_x..., 0.0)))
        df, dxs = first(ds), increment!!(Base.tail(ds), dxs)
    end
    (f_val, grads), (_, hvps) = value_and_derivative!!(
        cache.fwd_cache, (cache.grad_f, df), map(tuple, all_x, dxs)...
    )
    friendly || return f_val, grads, hvps
    # The HVP is a tangent of the native gradient, so give it the gradient's type first.
    hvps = tangent_to_primal_internal!!(_copy_output(grads), hvps, IdDict{Any,Any}())
    xs = N == 0 ? x1 : all_x  # results for a single argument are not in a tuple
    return f_val, tangent_to_friendly!!(xs, grads), tangent_to_friendly!!(xs, hvps)
end

"""
    prepare_hessian_cache(f, x...; config=Mooncake.Config())

Return a cache for computing `f(x...)`, gradients `∇f`, and the Hessian (or Hessian
blocks) of `f` via [`value_gradient_and_hessian!!`](@ref). Returns an [`HVPCache`](@ref),
which is also accepted by [`value_and_hvp!!`](@ref).

The `x...` inputs must be `AbstractVector`s of a single IEEE-float element type;
validation is eager and raises `ArgumentError` here rather than at evaluation time.
The cache pre-allocates the Hessian, gradient, and basis-direction buffers that
[`value_gradient_and_hessian!!`](@ref) writes into, so subsequent calls do not allocate
fresh outputs. The returned `gradient` and Hessian alias cache storage; copy them if
you need to retain previous results. Buffers are allocated to match the input's array
type: GPU-array inputs (e.g. `CuArray`) produce a device-resident gradient and Hessian
(use `Array(H)` to move the result to the host).

Hessian computation uses forward-over-reverse AD: one forward-mode pass per input
dimension over the reverse-mode gradient function.

```jldoctest; setup = :(using Mooncake)
f(x) = sum(x .^ 2)
x = [1.0, 2.0, 3.0]
cache = Mooncake.prepare_hessian_cache(f, x)
Mooncake.value_gradient_and_hessian!!(cache, f, x)

# output

(14.0, [2.0, 4.0, 6.0], [2.0 0.0 0.0; 0.0 2.0 0.0; 0.0 0.0 2.0])
```
"""
@unstable @inline function prepare_hessian_cache(
    f::F, x::Vararg{Any,N}; config=Config()
) where {F,N}
    N == 0 && throw(ArgumentError("prepare_hessian_cache requires at least one x argument"))
    T = _check_float_vectors("Hessian input", x...)
    base = prepare_hvp_cache(f, x...; config)
    return HVPCache(
        base.f,
        base.grad_cache,
        base.grad_f,
        base.grad_tangent,
        base.fwd_cache,
        base.output_spec,
        _make_hessian_buffers(T, x),
    )
end

function _check_float_vectors(what::String, xs::Vararg{Any,N}) where {N}
    T = eltype(xs[1])
    for i in 1:N
        xs[i] isa AbstractVector && eltype(xs[i]) == T && T <: IEEEFloat && continue
        throw(
            ArgumentError(
                "$what: expected `AbstractVector`s sharing one `IEEEFloat` element type, " *
                "got $(join(map(typeof, xs), ", "))",
            ),
        )
    end
    return T
end

"""
    value_and_jacobian!!(cache::ForwardCache, f, x)
    value_and_jacobian!!(cache::Cache, f, x)

Using a pre-built cache, compute and return `(value, jacobian)` for a vector-valued
function `f` of a single vector input.

The current implementation supports a single dense vector input and an
`AbstractVector` output, both with the same `IEEEFloat` element type. The returned
Jacobian is a dense matrix whose columns correspond to input coordinates.

!!! info
    `cache` must be the output of [`prepare_derivative_cache`](@ref) or
    [`prepare_pullback_cache`](@ref), and `f` and `x` must match the types and shapes used
    to construct the cache.

!!! warning
    `cache` may own the returned value and Jacobian, and overwrite them on the next call:
    copy them to keep them, or to pass them back in `f` or `x`. Use a separate cache per
    task or thread if calls may overlap in time.
"""
@unstable @inline function value_and_jacobian!!(
    cache::ForwardCache, f::F, x::DenseVector{<:IEEEFloat}
) where {F}
    _check_fits_cache(cache.input_specs, (f, x))
    total_dof = length(x)
    total_dof > 0 ||
        throw(ArgumentError("value_and_jacobian!! requires a non-empty input vector"))
    _is_owned_by((f, x), cache) && _throw_prepared_cache_error(:owned)
    # The seed's type carries the width, which keeps the sweep type stable.
    seed = getfield(cache, :gradient_seed)
    x_seed = seed isa Tuple ? only(seed[2]) : nothing
    W = isnothing(x_seed) ? getfield(cache, :gradient_chunk_size) : _lifted_width(x_seed)
    x0 = isnothing(x_seed) ? copy(x) : copyto!(primal(x_seed), x)
    local y, J
    joint = !(seed isa Tuple) || _is_possibly_aliased((f, x))
    # Cache the slot of `f` again only if its arrays and `x` stay disjoint for the sweep:
    # partials that share storage would do so even after the caller separates the arrays.
    f_slot = joint ? nothing : first(seed)[]
    joint || (first(seed)[] = nothing)
    for start_col in 1:W:total_dof
        if !joint
            zeroed = zero_lifted!!(Val(W), f, f_slot)
            zeroed === f_slot || (f_slot = zeroed)  # assigning allocates
            vf, x_seed = tangent(zeroed), zero_lifted!!(Val(W), x, x_seed)
        else
            # One lift over `(f, x)` lets x's directions reach aliased captures in `f`.
            vf, vx = tangent(zero_lifted(Val(W), (f, x)))
            x_seed = Lifted{typeof(x),W}(x, vx)
        end
        cols = ntuple(lane -> start_col + lane - 1, Val(W))
        x_seed = basis_lifted!!(x_seed, cols)
        try
            output = value_and_derivative!!(cache, Lifted{F,W}(f, vf), x_seed)
            if start_col == 1
                y = primal(output)
                Ty = _check_float_vectors("value_and_jacobian!! output", x, y)
                # Restoring `x` must not overwrite a value that shares its storage.
                if seed isa Tuple && y === x && length(y) == total_dof
                    y = copyto!(only(seed[3]), y)
                elseif Base.mightalias(y, x)
                    y = copy(y)
                end
                dims = (length(y), total_dof)
                buffer = seed isa Tuple ? last(seed) : Ref(Matrix{Ty}(undef, dims))
                size(buffer[]) == dims || (buffer[] = Matrix{Ty}(undef, dims))
                J = buffer[]
            end
            _, chunk_dy = arrayify(output)
            for lane in 1:min(W, total_dof - start_col + 1)
                copyto!(J, (cols[lane] - 1) * length(y) + 1, chunk_dy[lane], 1, length(y))
            end
        catch
            # Not `finally`, as in `value_and_gradient!!`.
            copyto!(x, x0)
            rethrow()
        end
        # An in-place `f` must not compound across chunks or leak to the caller.
        copyto!(x, x0)
        joint = joint || _is_possibly_aliased((f, x))
    end
    joint || (first(seed)[] = f_slot)
    return y, J
end

@unstable @inline function value_and_jacobian!!(
    cache::Cache, f::F, x::DenseVector{<:IEEEFloat}
) where {F}
    _check_fits_cache(cache, (f, x))
    tangents = zero_tangent!!((f, x), cache.tangents)
    total_dof = length(x)
    total_dof > 0 ||
        throw(ArgumentError("value_and_jacobian!! requires a non-empty input vector"))
    y_cache = cache.y_cache
    Ty = _check_float_vectors("value_and_jacobian!! output", x, y_cache)
    buffers = cache.jacobian
    if !isassigned(buffers)
        m = length(y_cache)
        buffers[] = (Vector{Ty}(undef, m), Matrix{Ty}(undef, m, total_dof))
    end
    ȳ, J = buffers[]
    _is_owned_by((f, x), (J,)) && _throw_prepared_cache_error(:owned)
    fill!(ȳ, zero(Ty))
    local y
    # An empty output still runs `f` once.
    for row in 1:max(length(ȳ), 1)
        isempty(ȳ) || (ȳ[row] = one(Ty))
        row == 1 || (tangents = tuple_map(set_to_zero!!, tangents))
        # `value_and_pullback!!` would allocate to check the inputs and convert `ȳ`.
        coduals = tuple_map(CoDual, (f, x), tangents)
        y, pb = __value_and_pullback!!(cache.rule, ȳ, coduals...; y_cache)
        isempty(ȳ) && break
        J[row, :] .= pb[2]
        ȳ[row] = zero(Ty)
    end
    return y, J
end

@unstable function value_and_jacobian!!(cache, f::F, x) where {F}
    supported = if cache isa Union{Cache,ForwardCache}
        _check_float_vectors("value_and_jacobian!! input", x)
        "dense vector inputs; got $(typeof(x))"
    else
        "cache types Cache and ForwardCache"
    end
    throw(ArgumentError("value_and_jacobian!! only supports $supported"))
end

"""
    value_gradient_and_hessian!!(cache::HVPCache, f, x...)

Using a pre-built `cache` from [`prepare_hessian_cache`](@ref), compute and return
`(value, gradient, hessian)` of `f`.

**Single argument:** returns `(f(x), ∇f(x), ∇²f(x))` — value, gradient vector, Hessian
matrix.

**Multiple arguments:** returns `(f(x1,...), (∇_x1 f, ∇_x2 f, ...), H_blocks)` where
`H_blocks[k][j]` is the `nk × nj` matrix `∂²f/∂xk∂xj`. The return structure differs
from the single-argument case.

The gradient and Hessian match the input's array type: GPU-array inputs (e.g.
`CuArray`) yield device-resident results (use `Array(H)` to move them to the host).

Uses forward-over-reverse AD: one forward-mode pass per total input dimension.

!!! info
    `cache` must be the output of [`prepare_hessian_cache`](@ref), and `f` must be the
    same function object used to construct `cache`. All `x` arguments must have the
    same sizes and element types as used to construct the cache. The implementation
    supports only `AbstractVector`s of IEEE floats, with all arguments sharing the same
    element type. For non-vector inputs, use [`value_and_hvp!!`](@ref) to obtain
    second-order directional derivatives without forming a full Hessian.

!!! warning
    The returned `gradient` and Hessian alias buffers owned by `cache` and are
    overwritten on the next call with the same cache. Copy them (`copy`/`deepcopy`)
    before mutating or if you need to retain previous results.

!!! warning
    `HVPCache` is not safe for concurrent reuse across threads. Use a separate cache per
    task/thread if calls may overlap in time.

# Example
```jldoctest; setup = :(using Mooncake)
f(x) = (1 - x[1])^2 + 100 * (x[2] - x[1]^2)^2
x = [1.2, 1.2]
cache = Mooncake.prepare_hessian_cache(f, x)
_, _, H = Mooncake.value_gradient_and_hessian!!(cache, f, x)
H

# output

2×2 Matrix{Float64}:
 1250.0  -480.0
 -480.0   200.0
```
"""
@unstable @inline function value_gradient_and_hessian!!(
    cache::HVPCache, f::F, x1::T1, xrest::Vararg{Any,N}
) where {F,T1,N}
    cache.f === f || throw(
        ArgumentError("`f` must be the same function object used to construct `cache`")
    )
    nargs = N + 1
    buf = cache.hess_buffers
    buf === nothing && throw(
        ArgumentError(
            "`cache` was not built with `prepare_hessian_cache`; rebuild via " *
            "`prepare_hessian_cache(f, x...)` to use `value_gradient_and_hessian!!`",
        ),
    )
    cached = length(buf.vs)
    cached == nargs || throw(
        ArgumentError(
            "cache was prepared for $cached argument$(cached == 1 ? "" : "s") but called " *
            "with $nargs; rebuild via `prepare_hessian_cache`",
        ),
    )
    all_xs = (x1, xrest...)
    T = _check_float_vectors("Hessian input", all_xs...)
    ns = tuple_map(length, all_xs)
    H_blocks = buf.H_blocks
    grads = buf.grads
    v = buf.vs
    _is_owned_by((f, all_xs...), (grads..., Iterators.flatten(H_blocks)...)) &&
        _throw_prepared_cache_error(:owned)
    # Buffer sizes are fixed at cache build time; reject mismatched inputs before
    # indexing `v[k]`/`H_blocks`, otherwise the sweep below raises a raw `BoundsError`.
    for k in 1:nargs
        ns[k] == length(v[k]) || throw(
            ArgumentError(
                (N == 0 ? "input vector" : "argument $k") *
                " has length $(ns[k]) but cache was prepared for length " *
                "$(length(v[k])); rebuild via `prepare_hessian_cache`",
            ),
        )
    end
    # Reset each `v[k]` in case a prior call threw between `v[k][i] = one(T)` and
    # `v[k][i] = zero(T)`.
    tuple_map(vk -> fill!(vk, zero(T)), v)
    # Results for a single argument are not in tuples.
    gradient, hessian = N == 0 ? (grads[1], H_blocks[1][1]) : (grads, H_blocks)
    if all(==(0), ns)
        fval, _, _ = value_and_hvp!!(cache, f, v, all_xs...)
        return fval, gradient, hessian
    end
    local value
    first_iter = true
    # `v_i[i] = one(T)` is scalar indexing and errors on CuArray; `copyto!` from this
    # one-element host buffer serves `Vector` and `CuArray` alike.
    e = Vector{T}(undef, 1)
    for argidx in 1:nargs
        v_i = v[argidx]
        for i in 1:ns[argidx]
            e[1] = one(T)
            copyto!(v_i, i, e, 1, 1)
            fval, gs, hs = value_and_hvp!!(cache, f, v, all_xs...)
            gs_alias, hvps = N == 0 ? ((gs,), (hs,)) : (gs, hs)
            if first_iter
                value = fval
                tuple_map((g, a) -> (g .= a), grads, gs_alias)
                first_iter = false
            end
            tuple_map((Hk, hk) -> (@inbounds @views Hk[argidx][:, i] .= hk), H_blocks, hvps)
            e[1] = zero(T)
            copyto!(v_i, i, e, 1, 1)
        end
    end
    return value, gradient, hessian
end
