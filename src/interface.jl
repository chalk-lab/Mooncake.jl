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
X, X)`, share one gradient, which each position reports. On Julia 1.10 a `reshape` of an
argument is the exception: it gets a gradient of its own.

*Note:* This method of `value_and_pullback!!` has to first build zero tangents for all its
arguments. This may cause some additional allocations. If this is a problem in your
use-case, consider pre-allocating the `CoDual`s and calling the other method of this
function. The `CoDual`s should be primal-tangent pairs (as opposed to primal-fdata pairs).
There are lots of ways to get this wrong though, so we generally advise against doing this.
"""
# Returns NoCache when all primals are bits types (no mutable aliasing possible).
# Otherwise returns IdDict to handle aliased mutable buffers across the tuple of tangents.
_friendly_cache(fx::Tuple) = all(isbitstype ∘ typeof, fx) ? NoCache() : IdDict{Any,Any}()

# @inline forces specialisation on Vararg with function-valued arguments, avoiding severe
# perf regressions. See https://github.com/chalk-lab/Mooncake.jl/issues/1020.
@inline function value_and_pullback!!(
    rule::R, ȳ, fx::Vararg{Any,N}; friendly_tangents=false
) where {R,N}
    if friendly_tangents
        ȳ_tangent = primal_to_tangent!!(zero_tangent(ȳ), ȳ)
        value, pb = __value_and_pullback!!(rule, ȳ_tangent, __create_coduals(fx)...)
        dests = map(friendly_tangent_cache, fx)
        c = _friendly_cache(fx)
        friendly_pb = tuple_map(
            (d, p, t) -> tangent_to_friendly!!(d, p, t, c), dests, fx, pb
        )
        return value, friendly_pb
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
        dests = map(friendly_tangent_cache, fx)
        c = _friendly_cache(fx)
        friendly_gradient = tuple_map(
            (d, p, t) -> tangent_to_friendly!!(d, p, t, c), dests, fx, gradient
        )
        return value, friendly_gradient
    end
    return __value_and_gradient!!(rule, __create_coduals(fx)...)
end

function __create_coduals(args)
    try
        return tuple_map(CoDual, args, _zero_tangents(args))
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

# One `zero_tangent` over `(f, x...)`: arguments that share storage share one gradient.
function _zero_tangents(fx::Tuple)
    t = zero_tangent(fx)
    return t isa NoTangent ? map(zero_tangent, fx) : t
end

# A pointer argument gets a placeholder tangent, which a cache cannot zero or return.
function _refuse_pointer_args(fx::Tuple)
    i = findfirst(x -> x isa Ptr, fx)
    isnothing(i) && return nothing
    arg = i == 1 ? "The function" : "Argument `x$(i - 1)`"
    msg =
        "$arg is a `$(typeof(fx[i]))`. Prepared caches do not accept pointer " *
        "arguments: a pointer has no storage for its derivative. Pass the array it " *
        "points into instead."
    throw(ArgumentError(msg))
end

# `false` only for bits values and bits-element arrays over distinct storage.
function _may_share_storage(xs::Tuple)
    all(x -> isbits(x) || x isa _BuiltinArrays && isbitstype(eltype(x)), xs) || return true
    return _repeats(xs...)
end
# Recursion, not a loop: indexing a heterogeneous tuple at a runtime index allocates.
_repeats() = false
function _repeats(a, b::Vararg{Any,N}) where {N}
    return !isbits(a) && any(map(c -> _storage_id(a) === _storage_id(c), b)) ||
           _repeats(b...)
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
# All seven parameters are load-bearing: they keep the prepared reverse cache concrete
# across the cached rule, reusable primal/tangent buffers, and cached input/output specs.
struct Cache{Trule,Ty_cache,Ttangents<:Tuple,Tdests,Tȳ_cache,TIS<:Tuple,TOS}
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

const _BuiltinArrays = @static VERSION >= v"1.11" ? Union{Array,Memory} : Array

"""
    _copy_to_output!!(dst::T, src::T)

Copy the contents of `src` to `dst`, with zero or minimal new memory allocation. The type of `dst` and `src` must be the same.
Required as Base.copy!() does not work for all supported primal types. For example, `Base.copy!` does not work for `Core.svec`.
For types with custom copy semantics, overload this function (see `Core.SimpleVector` for an example).
"""
_copy_to_output!!(dst::Number, src::Number) = src

# Type values (DataType, UnionAll, Union), Core.TypeName, and Modules
# cannot be deep-copied; return src as-is.
_copy_to_output!!(::Type, src::Type) = src
_copy_to_output!!(::Core.TypeName, src::Core.TypeName) = src
_copy_to_output!!(::Module, src::Module) = src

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
# Type values (DataType, UnionAll, Union), Core.TypeName, and Modules
# cannot be deep-copied; return x as-is.
@unstable _copy_output(x::Type) = x
_copy_output(x::Core.TypeName) = x
_copy_output(x::Module) = x

# Compiled callables hold reflection objects with cyclic references (Method.specializations
# <-> MethodInstance.def), so field-by-field descent never terminates. They are never
# differentiable, so return them as-is: `prepare_hvp_cache` copies gradient closures that
# capture a compiled rule, and would otherwise overflow.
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
    _refuse_pointer_args(fx)
    tangents = _zero_tangents(fx)
    y, rvs!! = __call_rule(rule, map((x, dx) -> CoDual(x, fdata(dx)), fx, tangents))

    # The reverse pass undoes mutations that built the output.
    y_cache = _copy_output(primal(y))
    y_cache = _copy_to_output!!(y_cache, primal(y))

    # Run reverse-pass in order to reset stacks + state.
    rvs!!(zero_rdata(primal(y)))
    input_specs = map(ValueSpec, fx)
    output_spec = ValueSpec(y_cache)
    if config.friendly_tangents
        dests = map(friendly_tangent_cache, fx)
        return Cache(
            rule, y_cache, tangents, dests, zero_tangent(y_cache), input_specs, output_spec
        )
    else
        return Cache(rule, y_cache, tangents, nothing, nothing, input_specs, output_spec)
    end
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
    built.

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
    tangents = tuple_map(set_to_zero_maybe!!, getfield(cache, :tangents), args_to_zero)
    coduals = tuple_map(CoDual, fx, tangents)
    if isnothing(cache.dests)
        return __value_and_pullback!!(cache.rule, ȳ, coduals...; y_cache=cache.y_cache)
    end
    ȳ_tangent = primal_to_tangent!!(cache.ȳ_cache, ȳ)
    value, pb = __value_and_pullback!!(
        cache.rule, ȳ_tangent, coduals...; y_cache=cache.y_cache
    )
    c = _friendly_cache(fx)
    friendly_pb = tuple_map(
        (d, p, t) -> tangent_to_friendly!!(d, p, t, c), getfield(cache, :dests), fx, pb
    )
    return value, friendly_pb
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
    _refuse_pointer_args(fx)
    tangents = _zero_tangents(fx)
    y, rvs!! = __call_rule(rule, map((x, dx) -> CoDual(x, fdata(dx)), fx, tangents))
    primal(y) isa IEEEFloat || throw_val_and_grad_ret_type_error(primal(y))
    rvs!!(zero_tangent(primal(y))) # run reverse-pass to reset stacks + state
    input_specs = map(ValueSpec, fx)
    output_spec = ValueSpec(primal(y))
    if config.friendly_tangents
        dests = tuple(map(friendly_tangent_cache, fx)...)
        return Cache(rule, nothing, tangents, dests, nothing, input_specs, output_spec)
    else
        return Cache(rule, nothing, tangents, nothing, nothing, input_specs, output_spec)
    end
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
    built.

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
    tangents = tuple_map(set_to_zero_maybe!!, getfield(cache, :tangents), args_to_zero)
    coduals = tuple_map(CoDual, fx, tangents)
    if isnothing(cache.dests)
        return __value_and_gradient!!(cache.rule, coduals...)
    end
    value, gradient = __value_and_gradient!!(cache.rule, coduals...)
    c = _friendly_cache(fx)
    friendly_gradient = tuple_map(
        (d, p, t) -> tangent_to_friendly!!(d, p, t, c),
        getfield(cache, :dests),
        fx,
        gradient,
    )
    return value, friendly_gradient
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
    # `(f slot, argument slots, gradient buffers)` for a sweep over float `Vector`s, else
    # `nothing`.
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

function _throw_prepared_cache_error(kind::Symbol, i::Int, expected, got)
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
        "Cached autodiff call has an input at $label that the prepared derivative " *
        "storage does not fit: it reaches $got.\n" *
        "Prepared pullback, gradient, derivative, HVP, and Hessian caches must be reused " *
        "with inputs of the same nested array sizes, value types in abstractly typed " *
        "slots, and defined fields as at preparation."
    elseif kind === :sharing
        "Cached autodiff call has an input at $label that shares storage differently " *
        "from the inputs the cache was prepared with, or that is storage the cache owns, " *
        "such as a returned gradient. Prepare a new cache for these inputs, or pass a copy."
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

# Also refuse inputs the prepared tangents cannot serve, before zeroing them or running `f`.
# Inlined because a caller not specialised on `f` would otherwise box the whole cache.
@inline function _check_fits_cache(cache, fx::Tuple)
    _check_fits_cache(cache.input_specs, fx)
    if cache isa Cache
        ts, exact = getfield(cache, :tangents), true
        dests = something(getfield(cache, :dests), ())
        friendly = map(d -> d isa FriendlyTangentCache ? d.buffer : nothing, dests)
        _check_not_owned(fx, (getfield(cache, :y_cache), ts..., friendly...))
    else
        # Only friendly directions are written into cached tangents.
        ts, exact = getfield(cache, :input_tangents), false
        isnothing(ts) && return nothing
    end
    # Top-level sizes are validated above, so distinct flat leaves fit.
    _may_share_storage((fx..., ts...)) || return nothing
    seen = IdDict{Any,Any}()
    for i in eachindex(fx)
        why = _misfit!(seen, fx[i], ts[i], exact)
        isnothing(why) && continue
        _throw_prepared_cache_error(why === false ? :sharing : :structure, i, nothing, why)
    end
    return nothing
end

# Why `p` does not fit its cached tangent `t`: a description, `false` if storage is shared
# differently or is the cache's, or `nothing`. If `exact`, aliases must share tangents.
function _misfit!(seen::IdDict{Any,Any}, p, t, exact::Bool)
    t isa tangent_type(typeof(p)) ||
        return "a $(typeof(p)) whose prepared tangent is a $(typeof(t))"
    (isbits(p) || t isa NoTangent) && return nothing
    if ismutable(p)
        # Pair storage as `zero_tangent` shares it: on 1.10 a `reshape` has its own tangent.
        pid, tid = @static if VERSION >= v"1.11-rc4"
            (_storage_id(p), _storage_id(t))
        else
            (p, t)
        end
        haskey(seen, tid) && return seen[tid] === pid ? nothing : false
        pid === tid && return false
        if haskey(seen, pid)
            exact && return false
        else
            seen[pid] = tid
        end
        seen[tid] = pid
    end
    if p isa AbstractArray && t isa AbstractArray
        size(p) == size(t) ||
            return "a $(typeof(p)) of size $(size(p)), prepared with size $(size(t))"
        p isa _BuiltinArrays && !isbitstype(eltype(p)) || return nothing
        for i in eachindex(p)
            isassigned(p, i) || continue
            isassigned(t, i) || return "a $(typeof(p)) with an element $i that was " *
                   "undefined when the cache was prepared"
            why = _misfit!(seen, p[i], t[i], exact)
            isnothing(why) || return why
        end
    elseif @static VERSION >= v"1.11-rc4" ? p isa MemoryRef : false
        offset, prepared = Core.memoryrefoffset(p), Core.memoryrefoffset(t)
        offset == prepared ||
            return "a $(typeof(p)) at offset $offset, prepared at offset $prepared"
        return _misfit!(seen, p.mem, t.mem, exact)
    elseif p isa IdDict
        for (k, v) in p
            haskey(t, k) || return "an $(typeof(p)) with a key $k it lacked when the " *
                   "cache was prepared"
            why = _misfit!(seen, v, t[k], exact)
            isnothing(why) || return why
        end
    elseif t isa Union{Tangent,MutableTangent,Tuple,NamedTuple}
        fields = t isa Union{Tangent,MutableTangent} ? getfield(t, :fields) : t
        for n in 1:nfields(p)
            isdefined(p, n) || continue
            tn = getfield(fields, n)
            if tn isa PossiblyUninitTangent
                is_init(tn) ||
                    return "a $(typeof(p)) whose field $(fieldname(typeof(p), n)) " *
                           "was undefined when the cache was prepared"
                tn = val(tn)
            end
            why = _misfit!(seen, getfield(p, n), tn, exact)
            isnothing(why) || return why
        end
    end
    return nothing
end

# A cache buffer passed back as an argument would be overwritten while `f` reads it. Only
# top-level arguments are checked: a nested friendly buffer passed back is overwritten.
function _check_not_owned(fx::Tuple, owned::Tuple)
    i = findfirst(
        map(x -> any(o -> ismutable(x) && x === o || Base.mightalias(x, o), owned), fx)
    )
    isnothing(i) || _throw_prepared_cache_error(:sharing, i, nothing, nothing)
    return nothing
end

"""
    tangent_dim(x)

Number of real degrees of freedom in the tangent of `x`, in the order `basis_lifted!!` seeds
them (complex values count real then imaginary). An object reached twice counts once.

Throws an `ArgumentError` if `x` reaches one storage through two headers that both carry a
derivative: a `reshape` or `vec`, an `Array` beside its own `Memory`, or a 1.11 `Memory`
slice. Headers that carry none, such as empty arrays or `Any` arrays holding only integers,
may share storage with each other and with a header that does. `CuArray`s that overlap only
in part count separately.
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
    # Count without refusing shared headers, which `value_and_derivative!!` accepts.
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
            tangent_type(typeof(f)) === NoTangent &&
            x isa (Tuple{Vector{T},Vararg{Vector{T}}} where {T<:IEEEFloat}) &&
            isconcretetype(eltype(x[1]))
            W = Val(gradient_chunk_size)
            (zero_lifted(W, f), map(xi -> zero_lifted(W, similar(xi)), x), map(similar, x))
        else
            nothing
        end
    if config.friendly_tangents
        return ForwardCache(
            rule,
            tuple_map(zero_tangent, fx),
            _copy_output(fx),
            gradient_chunk_size,
            gradient_chunk_size_auto,
            input_specs,
            chunk_rule,
            gradient_seed,
        )
    end
    return ForwardCache(
        rule,
        nothing,
        nothing,
        gradient_chunk_size,
        gradient_chunk_size_auto,
        input_specs,
        chunk_rule,
        gradient_seed,
    )
end

# Gradients a forward cache returns, and the copies its `Vector` sweep restores `x` from.
function _check_not_owned(fx::Tuple, cache::ForwardCache)
    seed = getfield(cache, :gradient_seed)
    seeded = isnothing(seed) ? () : (last(seed)..., map(s -> tangent(s).primal, seed[2])...)
    friendly = something(getfield(cache, :friendly_gradients), ())
    return _check_not_owned(fx, (friendly..., seeded...))
end

"""
    value_and_gradient!!(cache::ForwardCache, f, x...)

Compute the value and gradient of a scalar-returning function by forward mode, one
standard-basis direction per degree of freedom of `(f, x...)`, evaluated in chunks of the
cache's chunk width.

This overload exists so callers can prepare a forward cache once, then use it either for
directional derivatives via [`value_and_derivative!!`](@ref) or full gradients.
"""
function value_and_gradient!!(cache::ForwardCache, f::F, x::Vararg{Any,N}) where {F,N}
    input_primals = (f, x...)
    _check_fits_cache(cache, input_primals)
    _check_not_owned(input_primals, cache)
    # Fresh per call: storage shared as the inputs share it now, sized as they are now.
    native_gradients = _zero_tangents(input_primals)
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
        # Julia 1.10 crashes on `output = try` if the rule always throws, e.g. a missing one.
        local output
        try
            output = value_and_derivative!!(cache, lifted...)
        finally
            # An in-place `f` must not compound across chunks or leak to the caller.
            deep_copyto!!(x, saved)
        end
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

    if isnothing(cache.input_tangents)
        return y, native_gradients
    end
    friendly_gradients = _copy_to_output!!(cache.friendly_gradients, input_primals)
    return y,
    tangent_to_primal_internal!!(
        friendly_gradients,
        native_gradients,
        isbitstype(typeof(friendly_gradients)) ? NoCache() : IdDict{Any,Any}(),
    )
end

"""
    deep_copyto!!(saved::IdDict{Any,Any}, x)
    deep_copyto!!(x::Tuple, saved::IdDict{Any,Any})

Save the contents of the mutable objects reachable from `x` in `saved`, or write them back.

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
    if isnothing(cache.input_tangents)
        return y, native_gradients
    end
    friendly_gradients = _copy_to_output!!(cache.friendly_gradients, (f, x))
    return y,
    tangent_to_primal_internal!!(
        friendly_gradients,
        native_gradients,
        isbitstype(typeof(friendly_gradients)) ? NoCache() : IdDict{Any,Any}(),
    )
end

# Same-type float `Vector`s with a non-differentiable `f` sweep cache-owned partials without
# allocating. `f` must see the caller's arrays, maybe as globals; the seeds keep backups.
function value_and_gradient!!(
    cache::ForwardCache, f::F, x1::Vector{T}, x_rest::Vararg{Vector{T},M}
) where {F,T<:IEEEFloat,M}
    xs = (x1, x_rest...)
    seed = getfield(cache, :gradient_seed)
    seed isa Tuple || return invoke(
        value_and_gradient!!, Tuple{ForwardCache,Any,Vararg{Any}}, cache, f, xs...
    )
    f_seed, arg_seeds, grad_bufs = seed
    f_slot = typeof(f_seed)(f, tangent(f_seed))
    # Per-position seeds would give a repeated argument one direction per position.
    _may_share_storage(xs) && return _generic_gradient(cache, f_slot, arg_seeds, f, xs)
    _check_fits_cache(cache, (f, xs...))
    _check_not_owned((f, xs...), cache)
    W = _lifted_width(f_seed)
    fits = _seeds_fit(arg_seeds, xs, W)
    fits || return _generic_gradient(cache, f_slot, arg_seeds, f, xs)
    saved = map(s -> tangent(s).primal, arg_seeds)
    foreach(copyto!, saved, xs)
    slots = map(arg_seeds, xs) do s, x
        return typeof(s)(x, typeof(tangent(s))(x, getfield(tangent(s), :partials_block)))
    end
    total_dim = sum(length, xs)
    local y
    try
        for start in 1:W:total_dim
            if start > 1
                foreach(_restore_vector!, xs, saved)
                fits = _seeds_fit(arg_seeds, xs, W)
                fits || break
            end
            offset = 0
            for i in 1:(M + 1)
                nda = tangent(slots[i])
                block = Nfwd._block_storage(getfield(nda, :partials_block))
                fill!(block, zero(T))
                for k in 1:W
                    elem = start + k - 1 - offset
                    1 <= elem <= length(xs[i]) &&
                        (block[Nfwd._lane_index(nda, elem, k)] = one(T))
                end
                offset += length(xs[i])
            end
            output = __call_rule(getfield(cache, :chunk_rule), (f_slot, slots...))
            y = primal(output)
            y isa IEEEFloat || throw_val_and_grad_ret_type_error(y)
            offset = 0
            for i in 1:(M + 1)
                # `f` may have resized `xs[i]`; `saved[i]` keeps the length.
                n = length(saved[i])
                for k in 1:W
                    elem = start + k - 1 - offset
                    1 <= elem <= n && (grad_bufs[i][elem] = tangent(output, k))
                end
                offset += n
            end
        end
    finally
        foreach(_restore_vector!, xs, saved)
    end
    fits || return _generic_gradient(cache, f_slot, arg_seeds, f, xs)
    native_gradients = (NoTangent(), grad_bufs...)
    if isnothing(cache.input_tangents)
        return y, native_gradients
    end
    friendly_gradients = _copy_to_output!!(cache.friendly_gradients, (f, xs...))
    return y,
    tangent_to_primal_internal!!(friendly_gradients, native_gradients, IdDict{Any,Any}())
end

# The generic method cannot infer `y`; the chunk rule's output type keeps it unboxed.
function _generic_gradient(cache, f_slot, arg_seeds, f, xs)
    rule_type = Tuple{typeof(f_slot),map(typeof, arg_seeds)...}
    Y = _lifted_primal_type(
        Core.Compiler.return_type(getfield(cache, :chunk_rule), rule_type)
    )
    y, g = invoke(
        value_and_gradient!!, Tuple{ForwardCache,Any,Vararg{Any}}, cache, f, xs...
    )
    return y::Y, g
end

# A rule that resized an argument left its partials block out of step with it.
function _seeds_fit(seeds::Tuple, xs::Tuple, W::Int)
    return all(
        map(
            (s, x) -> length(getfield(tangent(s), :partials_block)) == W * length(x),
            seeds,
            xs,
        ),
    )
end

function _restore_vector!(x::Vector, x0::Vector)
    length(x) == length(x0) || resize!(x, length(x0))
    return copyto!(x, x0)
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
    _check_fits_cache(cache, tuple_map(first, fx))
    return _value_and_derivative!!((_, dxs) -> dxs, cache, fx...)
end

@inline function _value_and_derivative!!(
    adjust::L, cache::ForwardCache{<:Any,<:Tuple}, fx::Vararg{Tuple{Any,Any},M}
) where {L,M}
    input_primals = tuple_map(first, fx)
    dxs = tuple_map(last, fx)
    # The cached tangents share storage as the primals do, so conflicting directions for one
    # object would overwrite each other there; `lift` refuses them in tangents of their own.
    input_tangents = if _may_share_storage(input_primals)
        tuple_map(dx -> primal_to_tangent!!(zero_tangent(dx), dx), dxs)
    else
        tuple_map(primal_to_tangent!!, cache.input_tangents, dxs)
    end
    output_primal, output_tangent = value_and_derivative!!(
        cache.rule,
        tuple_map(tuple, input_primals, adjust(input_primals, input_tangents))...,
    )
    output_friendly_tangent = tangent_to_friendly!!(
        friendly_tangent_cache(output_primal),
        output_primal,
        output_tangent,
        _friendly_cache((output_primal,)),
    )
    return output_primal, output_friendly_tangent
end

@inline function _value_and_derivative!!(
    adjust::L, cache::ForwardCache{<:Any,Nothing}, fx::Vararg{Tuple{Any,Any},M}
) where {L,M}
    input_primals = tuple_map(first, fx)
    input_tangents = tuple_map(last, fx)
    # `lift` reads a `NoTangent` for a differentiable primal as a zero derivative.
    all(
        tuple_map((x, dx) -> dx isa tangent_type(typeof(x)), input_primals, input_tangents)
    ) || throw(
        ArgumentError(
            "Tangent types do not match primal types: got $(typeof(input_tangents)) for " *
            "primals $(typeof(input_primals)). Supply internal tangents, e.g. " *
            "`Mooncake.zero_tangent(x)`.",
        ),
    )
    return value_and_derivative!!(
        cache.rule,
        tuple_map(tuple, input_primals, adjust(input_primals, input_tangents))...,
    )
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
    # Pre-computed zero tangent for grad_f; the function is never perturbed, only x is.
    # Safe to reuse because grad_f's closure environment is shape-stable for the lifetime
    # of the cache: grad_cache mutates stored values between calls but does not change the
    # closure/capture structure that zero_tangent depends on.
    grad_tangent::Tgrad_tangent
    fwd_cache::Tfwd_cache
    output_spec::TOS
    # Hessian-assembly buffers populated by `prepare_hessian_cache`, `nothing` for caches
    # built via `prepare_hvp_cache`. `value_gradient_and_hessian!!` writes into these.
    # Single-arg layout: `(; H::Matrix, grad::Vector, v::Vector)`.
    # Multi-arg layout:  `(; H_blocks::Tuple, grads::Tuple, vs::Tuple)`.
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
    # derived rule to carry, so those branches below use `grad_cache.rule` directly.
    for_rule = compile_for_rule(f, x...; debug_mode=config.debug_mode)

    # The derived branches capture only these buffers: capturing `grad_cache` would make
    # `zero_tangent(grad_f)` build dual callables over MistyClosure IR it never runs.
    tangents = grad_cache.tangents
    grad_f = if N == 1
        if for_rule isa DerivedFoRRule{Nothing}
            y -> begin
                val_and_grad = value_and_gradient!!(grad_cache, f, y)
                (val_and_grad[1], val_and_grad[2][2])
            end
        else
            y -> begin
                inner_rule = get_inner_rrule(for_rule)
                t_f, t_y = tangents
                t_f = set_to_zero!!(t_f)
                t_y = set_to_zero!!(t_y)
                val, grad = __value_and_gradient!!(
                    inner_rule, CoDual(f, t_f), CoDual(y, t_y)
                )
                (val, grad[2])
            end
        end
    else
        if for_rule isa DerivedFoRRule{Nothing}
            (ys...) -> begin
                val_and_grad = value_and_gradient!!(grad_cache, f, ys...)
                # Drop the gradient w.r.t. f itself (always index 1).
                (val_and_grad[1], Base.tail(val_and_grad[2]))
            end
        else
            (ys...) -> begin
                inner_rule = get_inner_rrule(for_rule)
                zeroed = tuple_map(set_to_zero!!, tangents)
                coduals = tuple_map(CoDual, (f, ys...), zeroed)
                val, grad = __value_and_gradient!!(inner_rule, coduals...)
                # Drop the gradient w.r.t. f itself (always index 1).
                (val, Base.tail(grad))
            end
        end
    end
    fwd_cache = prepare_derivative_cache(grad_f, x...; config)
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
    if length(xs) == 1
        x = xs[1]
        n = length(x)
        H = fill!(similar(x, n, n), zero(T))
        return (; H, grad=zero_tangent(x), v=zero_tangent(x))
    end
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

@inline function _hessian_buffers(cache::HVPCache, nargs::Int)
    buf = cache.hess_buffers
    buf === nothing && throw(
        ArgumentError(
            "`cache` was not built with `prepare_hessian_cache`; rebuild via `prepare_hessian_cache(f, x...)` to use `value_gradient_and_hessian!!`",
        ),
    )
    cached = haskey(buf, :vs) ? length(buf.vs) : 1
    cached == nargs || throw(
        ArgumentError(
            "cache was prepared for $cached argument$(cached == 1 ? "" : "s") but called with $nargs; rebuild via `prepare_hessian_cache`",
        ),
    )
    return buf
end

"""
    value_and_hvp!!(cache::HVPCache, f, v, x...)

Given a cache prepared by [`prepare_hvp_cache`](@ref), compute the gradient of `f` at
`x...` and the Hessian-vector product `H v`.

**Single argument:** `v` is the tangent direction; returns `(f(x), ∇f(x), H(x)v)`. For
`f: Rⁿ → R` with `x::Vector{Float64}`, the gradient and HVP are `Vector{Float64}`.

**Multiple arguments:** `v` must be a tuple of tangent directions (one per argument);
returns `(f(x...), (∇f_x1, ∇f_x2, ...), (h1, h2, ...))` where
`hk = ∑_j (∂²f/∂xk∂xj) v[j]` is the joint Hessian-vector product for argument `xk`.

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
    cache.f === f || throw(
        ArgumentError("`f` must be the same function object used to construct `cache`")
    )
    _check_fits_cache(cache.fwd_cache.input_specs, (cache.grad_f, x1))
    _has_aliased_arrays(f, (x1,)) && _throw_aliased_arrays()
    _check_fits_cache(cache.grad_cache, (f, x1))
    (f_val, grad), (_, hvp) = _value_and_derivative!!(
        _may_share_storage((f, x1)) ? _hvp_tangents : (_, dxs) -> dxs,
        cache.fwd_cache,
        (cache.grad_f, cache.grad_tangent),
        (x1, v),
    )
    return f_val, grad, hvp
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
    length(v) == length(all_x) ||
        throw(ArgumentError("Expected one tangent direction per primal argument"))
    (f_val, grads), (_, hvps) = _value_and_derivative!!(
        _may_share_storage((f, all_x...)) ? _hvp_tangents : (_, dxs) -> dxs,
        cache.fwd_cache,
        (cache.grad_f, cache.grad_tangent),
        map(tuple, all_x, v)...,
    )
    return f_val, grads, hvps
end

# Captures aliased with an argument receive its direction; other captures stay fixed.
function _hvp_tangents(primals::Tuple, tangents::Tuple)
    lift(Base.tail(primals), Base.tail(tangents))  # refuses conflicting directions
    ds = _zero_tangents(primals)
    return (first(ds), increment!!(Base.tail(ds), Base.tail(tangents))...)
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
"""
@unstable @inline function value_and_jacobian!!(
    cache::ForwardCache, f::F, x::DenseVector{<:IEEEFloat}
) where {F}
    _check_fits_cache(cache.input_specs, (f, x))
    total_dof = length(x)
    total_dof > 0 ||
        throw(ArgumentError("value_and_jacobian!! requires a non-empty input vector"))
    x0 = copy(x)
    # The seed's type carries the width, which keeps the sweep type stable.
    seed = getfield(cache, :gradient_seed)
    W = seed isa Tuple ? _lifted_width(first(seed)) : getfield(cache, :gradient_chunk_size)
    local y, J
    for start_col in 1:W:total_dof
        # One lift over `(f, x)` lets x's basis directions reach aliased captures in `f`.
        vf, vx = tangent(zero_lifted(Val(W), (f, x)))
        cols = ntuple(lane -> start_col + lane - 1, Val(W))
        x_seed = basis_lifted!!(Lifted{typeof(x),W}(x, vx), cols)
        try
            output = value_and_derivative!!(cache, Lifted{F,W}(f, vf), x_seed)
            if start_col == 1
                y = primal(output)
                Ty = _check_float_vectors("value_and_jacobian!! output", x, y)
                # Restoring `x` must not overwrite a value that shares its storage.
                Base.mightalias(y, x) && (y = copy(y))
                J = zeros(Ty, length(y), total_dof)
            end
            _, chunk_dy = arrayify(output)
            for lane in 1:min(W, total_dof - start_col + 1)
                copyto!(J, (cols[lane] - 1) * length(y) + 1, chunk_dy[lane], 1, length(y))
            end
        finally
            # An in-place `f` must not compound across chunks or leak to the caller.
            copyto!(x, x0)
        end
    end
    return y, J
end

@unstable @inline function value_and_jacobian!!(
    cache::Cache, f::F, x::DenseVector{<:IEEEFloat}
) where {F}
    _check_fits_cache(cache, (f, x))
    total_dof = length(x)
    total_dof > 0 ||
        throw(ArgumentError("value_and_jacobian!! requires a non-empty input vector"))
    y_cache = cache.y_cache
    Ty = _check_float_vectors("value_and_jacobian!! output", x, y_cache)
    ȳ = zeros(Ty, length(y_cache))
    J = zeros(Ty, length(ȳ), total_dof)
    if isempty(ȳ)
        y, _ = value_and_pullback!!(cache, ȳ, f, x)
        return y, J
    end

    ȳ[1] = one(Ty)
    y, pb = value_and_pullback!!(cache, ȳ, f, x)
    @inbounds J[1, :] .= pb[2]
    ȳ[1] = zero(Ty)

    @inbounds for row in 2:length(ȳ)
        ȳ[row] = one(Ty)
        _, pb = value_and_pullback!!(cache, ȳ, f, x)
        J[row, :] .= pb[2]
        ȳ[row] = zero(Ty)
    end

    return y, J
end

@unstable function value_and_jacobian!!(cache::Union{Cache,ForwardCache}, f::F, x) where {F}
    _check_float_vectors("value_and_jacobian!! input", x)
    throw(
        ArgumentError(
            "value_and_jacobian!! only supports dense vector inputs; got $(typeof(x))"
        ),
    )
end

@unstable function value_and_jacobian!!(cache, f::F, x) where {F}
    throw(
        ArgumentError(
            "value_and_jacobian!! only supports cache types Cache and ForwardCache"
        ),
    )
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
    cache::HVPCache, f::F, x1::T1
) where {F,T1}
    cache.f === f || throw(
        ArgumentError("`f` must be the same function object used to construct `cache`")
    )
    buf = _hessian_buffers(cache, 1)
    T = _check_float_vectors("Hessian input", x1)
    H = buf.H
    g = buf.grad
    v = buf.v
    n = length(x1)
    _check_not_owned((f, x1), (g, H))
    # Buffer sizes are fixed at cache build time; reject mismatched inputs before
    # indexing `v`/`H`, otherwise the sweep below raises a raw `BoundsError`.
    n == length(v) || throw(
        ArgumentError(
            "input vector has length $n but cache was prepared for length $(length(v)); rebuild via `prepare_hessian_cache`",
        ),
    )
    # Reset `v` in case a prior call threw between `v[i] = one(T)` and `v[i] = zero(T)`.
    fill!(v, zero(T))
    if n == 0
        fval, _, _ = value_and_hvp!!(cache, f, v, x1)
        return fval, g, H
    end
    local value
    # `v[i] = one(T)` is scalar indexing and errors on CuArray; `copyto!` from this
    # one-element host buffer serves `Vector` and `CuArray` alike.
    e = Vector{T}(undef, 1)
    for i in 1:n
        e[1] = one(T)
        copyto!(v, i, e, 1, 1)
        fval, grad_alias, hvp = value_and_hvp!!(cache, f, v, x1)
        if i == 1
            value = fval
            g .= grad_alias
        end
        @inbounds @views H[:, i] .= hvp
        e[1] = zero(T)
        copyto!(v, i, e, 1, 1)
    end
    return value, g, H
end

@unstable @inline function value_gradient_and_hessian!!(
    cache::HVPCache, f::F, x1::T1, xrest::Vararg{Any,N}
) where {F,T1,N}
    cache.f === f || throw(
        ArgumentError("`f` must be the same function object used to construct `cache`")
    )
    nargs = N + 1
    buf = _hessian_buffers(cache, nargs)
    all_xs = (x1, xrest...)
    T = _check_float_vectors("Hessian input", all_xs...)
    ns = tuple_map(length, all_xs)
    H_blocks = buf.H_blocks
    grads = buf.grads
    v = buf.vs
    _check_not_owned((f, all_xs...), (grads..., Iterators.flatten(H_blocks)...))
    # Buffer sizes are fixed at cache build time; reject mismatched inputs before
    # indexing `v[k]`/`H_blocks`, otherwise the sweep below raises a raw `BoundsError`.
    for k in 1:nargs
        ns[k] == length(v[k]) || throw(
            ArgumentError(
                "argument $k has length $(ns[k]) but cache was prepared for length $(length(v[k])); rebuild via `prepare_hessian_cache`",
            ),
        )
    end
    # Reset each `v[k]` in case a prior call threw between `v[k][i] = one(T)` and
    # `v[k][i] = zero(T)`.
    tuple_map(vk -> fill!(vk, zero(T)), v)
    if all(==(0), ns)
        fval, _, _ = value_and_hvp!!(cache, f, v, all_xs...)
        return fval, grads, H_blocks
    end
    local value
    first_iter = true
    # One-hot writes via a reused host buffer + `copyto!` (see single-arg method above).
    e = Vector{T}(undef, 1)
    for argidx in 1:nargs
        v_i = v[argidx]
        for i in 1:ns[argidx]
            e[1] = one(T)
            copyto!(v_i, i, e, 1, 1)
            fval, gs_alias, hvps = value_and_hvp!!(cache, f, v, all_xs...)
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
    return value, grads, H_blocks
end
