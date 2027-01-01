
#
# Core.Builtin -- these are "primitive" functions which must have rrules because no IR
# is available.
#
# There is a finite number of these functions.
# Any built-ins which don't have rules defined are left as comments with their names
# in this block of code
# As of version 1.9.2 of Julia, there are exactly 139 examples of `Core.Builtin`s.
#

@is_primitive MinimalCtx Tuple{Core.Builtin,Vararg}

struct MissingRuleForBuiltinException <: Exception
    msg::String
end

function rrule!!(f::CoDual{<:Core.Builtin}, args...)
    T_args = map(typeof ∘ primal, args)
    throw(
        MissingRuleForBuiltinException(
            "All built-in functions are primitives by default, as they do not have any Julia " *
            "code to recurse into. This means that they must all have methods of `rrule!!` " *
            "written for them by hand. " *
            "The built-in $(primal(f)) has been called with arguments with types $T_args, " *
            "but there is no specialised method of `rrule!!` for this built-in and these " *
            "types. In order to fix this problem, you will either need to modify your code " *
            "to avoid hitting this built-in function, or implement a method of `rrule!!` " *
            "which is specialised to this case. " *
            "Either way, please consider commenting on " *
            "https://github.com/chalk-lab/Mooncake.jl/issues/208/ so that the issue can be " *
            "fixed more widely.\n" *
            "For reproducibility, note that the full signature is:\n" *
            "$(typeof((f, args...)))",
        ),
    )
end

function Base.showerror(io::IO, err::MissingRuleForBuiltinException)
    return _print_boxed_error(io, split(err.msg, '\n'))
end

"""
    _build_tangent_ptr(dp::Ptr, ::Type{P}, ::Type{T}, ::Val{objref}=Val(false))
    _build_tangent_ptr(dp::Ptr, x::DenseArray{P}, dx::DenseArray{T})

Return the tangent pointer that accompanies a primal pointer, or a null pointer where the
tangent memory does not mirror the primal memory.

`dp` is the address in tangent memory at the primal pointer's offset, and `T` the tangent
type of the elements it points to; `P` is the primal type the pointer reads. `x` and `dx`
are a primal array and its tangent. With `Val(true)`, compare the object bodies rather
than their storage as array elements or fields.

Pointer rules repeat each primal access through `dp`. Where the layouts differ, `dp`
points at unrelated bytes or at no storage, so the access gives wrong gradients or a
segfault. Null marks these cases while Base can still take and offset the pointer, e.g. to
check aliasing.

`T` mirrors `P` when their values occupy the same bytes, field by field: `Float64` mirrors
`Float64`, but `NoTangent` does not mirror `Int`, and a bits-union member without a
tangent, such as `Missing`, breaks it.

- Layout: `dp` if `T` mirrors `P`, else null of the same type.
- Storage: the layout check on `P` and `T`, as a `Ptr{NoTangent}`; null for zero-size
  tangent elements, which have no storage (in a `MemoryRef`, `dp` is then an offset, not
  an address).

# Examples

With `dp` a non-null `Ptr{Float64}`:

```julia
_build_tangent_ptr(dp, Float64, Float64)                   # dp
_build_tangent_ptr(dp, Tuple{Int,Float64}, Tuple{NoTangent,Float64})  # null: 16 vs 8 bytes
_build_tangent_ptr(dp, Union{Missing,Float64}, Union{NoTangent,Float64})  # null
_build_tangent_ptr(dp, [1.0], [0.0])                       # dp, as a Ptr{NoTangent}
_build_tangent_ptr(dp, ["a"], [NoTangent()])               # null
```
"""
@generated function _build_tangent_ptr(
    dp::Ptr, ::Type{P}, ::Type{T}, (::Val{objref})=Val(false)
) where {P,T,objref}
    containers = @static if VERSION >= v"1.11.0-rc4"
        Union{Array,Core.GenericMemory,Core.GenericMemoryRef}
    else
        Array
    end
    function mirrors(P, T, object=false)
        P === T && return true
        if T <: PossiblyUninitTangent
            return Base.allocatedinline(T) && mirrors(P, fieldtype(T, :tangent), object)
        end
        if (object || Base.allocatedinline(P)) && P <: containers
            return T <: containers &&
                   Base.typename(P) === Base.typename(T) &&
                   ndims(P) == ndims(T) &&
                   mirrors(eltype(P), eltype(T))
        end
        if object
            fieldcount(P) == 0 && return false
            sizeof(P) == sizeof(T) || return false
        else
            inline = Base.allocatedinline(P)
            inline == Base.allocatedinline(T) || return false
            inline || return true  # both stored as references
            Base.aligned_sizeof(P) == Base.aligned_sizeof(T) || return false
            Base.aligned_sizeof(P) == 0 && return true  # e.g. `Nothing` and `NoTangent`
        end
        P <: Ptr && T <: Ptr && return true
        if Base.isbitsunion(P)
            # A member without a tangent, e.g. the `Int` in `Union{Int,Float64}` or `missing`,
            # leaves the tangent bytes of the value it replaces behind.
            Ws = Base.uniontypes(T)
            NoTangent in Ws && return false
            Ps = Base.uniontypes(P)
            return all(Q -> any(W -> mirrors(Q, W), Ws), Ps) &&
                   all(W -> any(Q -> mirrors(Q, W), Ps), Ws)
        end
        (P isa DataType && T isa DataType) || return false
        if T <: Union{Tangent,MutableTangent}
            T = fieldtype(T, :fields)
            Base.allocatedinline(T) || return false
        end
        n = fieldcount(P)
        (n > 0 && n == fieldcount(T)) || return false
        for i in 1:n
            fieldoffset(P, i) == fieldoffset(T, i) || return false
            mirrors(fieldtype(P, i), fieldtype(T, i)) || return false
        end
        return true
    end
    return mirrors(P, T, objref) ? :(dp) : :(typeof(dp)(C_NULL))
end

# MemoryRef fields with zero-sized elements contain an offset rather than an address.
function _build_tangent_ptr(dp::Ptr, x::DenseArray{P}, dx::DenseArray{T}) where {P,T}
    Base.elsize(dx) == 0 && return Ptr{NoTangent}(C_NULL)
    return _build_tangent_ptr(bitcast(Ptr{NoTangent}, dp), P, T)
end

@doc """
    _check_tangent_ptr(dp::Ptr{T}, n::Integer)
    _check_tangent_ptr(dp::Ptr{T})

Return `true` if a load, store or copy may go through tangent pointer `dp`, `false` if it
can safely be skipped.

`T` is the tangent type of the elements `dp` points to: `Float64` for a `Float64` array,
`NoTangent` for the tangent memory of a `Vector{Int}`, and itself a `Ptr` when the
elements are pointers, as in `Ptr{Ptr{Float64}}`. `n` is the number of elements the access
moves; without it, one.

A non-null `dp` returns `true`. A null `dp` means no tangent storage lies behind the
primal pointer (see [`_build_tangent_ptr`](@ref)), so skipping the access is safe only if
it moves no derivative, which `T` and `n` decide: `T == NoTangent`, `n <= 0`, or a single
pointer value (`T <: Ptr`, no `n`), since a pointer's own tangent may be null. These
return `false`; anything else throws an `ArgumentError` rather than drop a derivative.

# Examples

```julia
_check_tangent_ptr(Ptr{NoTangent}(C_NULL), 3)     # false: skip
_check_tangent_ptr(Ptr{Ptr{Float64}}(C_NULL))     # false: skip
_check_tangent_ptr(Ptr{Float64}(C_NULL))          # throws
_check_tangent_ptr(dp) && unsafe_store!(dp, dv)   # guarded store
```
""" _check_tangent_ptr
function _check_tangent_ptr(dp::Ptr{T}, n::Integer) where {T}
    dp != C_NULL && return true
    (T == NoTangent || n <= 0) && return false
    throw(
        ArgumentError(
            "Mooncake cannot differentiate pointer operations without matching tangent storage, " *
            "e.g. a `Ptr{Float64}` into a `Vector{UInt8}` or a `Vector{Tuple{Int,Float64}}`, " *
            "or casting a pointer into differentiable memory to `Ptr{Int}`.",
        ),
    )
end

# A pointer value may carry a null tangent; counted accesses still require storage.
function _check_tangent_ptr(dp::Ptr{T}) where {T}
    return T <: Ptr ? dp != C_NULL : _check_tangent_ptr(dp, 1)
end

_null_tangent(::Ptr{T}) where {T} = T == NoTangent ? NoTangent() : T(C_NULL)

# Whether `T` (its pointee, if a `Ptr`) has a tangent other than `NoTangent`. `Vector{Int}`
# has one, without partials; `Ptr{Cvoid}` counts, as it may address a differentiable object.
@inline _has_tangent(::Type{T}) where {T} = tangent_type(T) !== NoTangent
@inline _has_tangent(::Type{Ptr{T}}) where {T} = T === Nothing || _has_tangent(T)

"""
    module IntrinsicsWrappers

The purpose of this `module` is to associate to each function in `Core.Intrinsics` a regular
Julia function.

To understand the rationale for this observe that, unlike regular Julia functions, each
`Core.IntrinsicFunction` in `Core.Intrinsics` does _not_ have its own type. Rather, they
are instances of `Core.IntrinsicFunction`. To see this, observe that
```jldoctest
julia> typeof(Core.Intrinsics.add_float)
Core.IntrinsicFunction

julia> typeof(Core.Intrinsics.sub_float)
Core.IntrinsicFunction
```

While we could simply write a rule for `Core.IntrinsicFunction`, this would (naively) lead
to a large list of conditionals of the form
```julia
if f === Core.Intrinsics.add_float
    # return add_float and its pullback
elseif f === Core.Intrinsics.sub_float
    # return add_float and its pullback
elseif
    ...
end
```
which has the potential to cause quite substantial type instabilities.
(This might not be true anymore -- see extended help for more context).

Instead, we map each `Core.IntrinsicFunction` to one of the regular Julia functions in
`Mooncake.IntrinsicsWrappers`, to which we can dispatch in the usual way.

# Extended Help

It is possible that owing to improvements in constant propagation in the Julia compiler in
version 1.10, we actually _could_ get away with just writing a single method of `rrule!!` to
handle all intrinsics, so this dispatch-based mechanism might be unnecessary. Someone should
investigate this. Discussed at https://github.com/chalk-lab/Mooncake.jl/issues/387 .
"""
module IntrinsicsWrappers

using Base: IEEEFloat
using Core: Intrinsics
using Mooncake
import ..Mooncake:
    rrule!!,
    _build_tangent_ptr,
    _check_tangent_ptr,
    _null_tangent,
    _has_tangent,
    frule!!,
    CoDual,
    Lifted,
    NDual,
    NoDual,
    PointerDual,
    _pointer_source,
    primal,
    tangent,
    zero_tangent,
    NoPullback,
    tangent_type,
    increment!!,
    @is_primitive,
    MinimalCtx,
    _is_primitive,
    NoFData,
    zero_rdata,
    NoRData,
    tuple_map,
    fdata,
    NoRData,
    rdata,
    increment_rdata!!,
    zero_fcodual,
    zero_dual,
    NoTangent,
    Mode,
    extract,
    nan_tangent_guard,
    NDualArray,
    PartialsBlock,
    FloatOrComplex
using ..Mooncake.Nfwd: _scalar_ndual

@inline _null_lifted(::Val{N}, y) where {N} = Lifted{typeof(y),N}(y, NoDual())

struct MissingIntrinsicWrapperException <: Exception
    msg::String
end

function translate(f)
    msg =
        "Unable to translate the intrinsic $f into a regular Julia function. " *
        "Please see github.com/chalk-lab/Mooncake.jl/issues/208 for more discussion."
    throw(MissingIntrinsicWrapperException(msg))
end

# Note: performance is not considered _at_ _all_ in this implementation.
function rrule!!(f::CoDual{<:Core.IntrinsicFunction}, args...)
    return rrule!!(CoDual(translate(Val(primal(f))), tangent(f)), args...)
end

macro intrinsic(name)
    # Only Julia 1.11 folds these, dereferencing a constant pointer at compile time;
    # drop the barrier with 1.11 support.
    wrapper = if name in (:atomic_pointerref, :atomic_pointerset)
        :($name(p, x...) = Intrinsics.$name(Base.compilerbarrier(:const, p), x...))
    else
        :($name(x...) = Intrinsics.$name(x...))
    end
    expr = quote
        $wrapper
        function _is_primitive(
            ::Type{MinimalCtx}, ::Type{<:Mode}, ::Type{<:Tuple{typeof($name),Vararg}}
        )
            return true
        end
        translate(::Val{Intrinsics.$name}) = $name
    end
    return esc(expr)
end

macro inactive_intrinsic(name)
    expr = quote
        $name(x...) = Intrinsics.$name(x...)
        function _is_primitive(
            ::Type{MinimalCtx}, ::Type{<:Mode}, ::Type{<:Tuple{typeof($name),Vararg}}
        )
            return true
        end
        translate(::Val{Intrinsics.$name}) = $name
        function rrule!!(f::CoDual{typeof($name)}, args::Vararg{Any,N}) where {N}
            return Mooncake.zero_adjoint(f, args...)
        end
        function frule!!(f::Lifted{typeof($name)}, args::Vararg{Lifted,N}) where {N}
            return Mooncake.zero_derivative(f, args...)
        end
    end
    return esc(expr)
end

@intrinsic abs_float
function frule!!(
    ::Lifted{typeof(abs_float),Nw}, x::Lifted{T,Nw,NDual{T,Nw}}
) where {Nw,T<:IEEEFloat}
    return Lifted{T,Nw}(abs_float(primal(x)), sign(primal(x)) * tangent(x))
end
function rrule!!(::CoDual{typeof(abs_float)}, x)
    abs_float_pullback!!(dy) = NoRData(), sign(primal(x)) * dy
    y = abs_float(primal(x))
    return CoDual(y, NoFData()), abs_float_pullback!!
end

@intrinsic add_float
function frule!!(
    ::Lifted{typeof(add_float),Nw}, a::Lifted{T,Nw,NDual{T,Nw}}, b::Lifted{T,Nw,NDual{T,Nw}}
) where {Nw,T<:IEEEFloat}
    return Lifted{T,Nw}(add_float(primal(a), primal(b)), tangent(a) + tangent(b))
end
function rrule!!(::CoDual{typeof(add_float)}, a, b)
    add_float_pb!!(c̄) = NoRData(), c̄, c̄
    c = add_float(primal(a), primal(b))
    return CoDual(c, NoFData()), add_float_pb!!
end

@intrinsic add_float_fast
function frule!!(
    ::Lifted{typeof(add_float_fast),Nw},
    a::Lifted{T,Nw,NDual{T,Nw}},
    b::Lifted{T,Nw,NDual{T,Nw}},
) where {Nw,T<:IEEEFloat}
    c = add_float_fast(primal(a), primal(b))
    dc = tangent(a) + tangent(b)
    return Lifted{T,Nw}(c, dc)
end
function rrule!!(::CoDual{typeof(add_float_fast)}, a, b)
    add_float_fast_pb!!(c̄) = NoRData(), c̄, c̄
    c = add_float_fast(primal(a), primal(b))
    return CoDual(c, NoFData()), add_float_fast_pb!!
end

@inactive_intrinsic add_int

@intrinsic add_ptr
function rrule!!(::CoDual{typeof(add_ptr)}, a, b)
    throw(error("add_ptr intrinsic hit. This should never happen. Please open an issue"))
end

@inactive_intrinsic and_int
@inactive_intrinsic ashr_int

# unsafe_wrap() gives an array view for the memory pointed by p.
# Tangent propagation happens through memory aliasing rather than explicit
# computation in the pullback. Downstream rules write directly into 
# the tangent memory pointed to by tangent_arr.
@is_primitive MinimalCtx Tuple{typeof(unsafe_wrap),<:Type{<:Array},Ptr,Any}
function frule!!(
    ::Lifted{typeof(unsafe_wrap),Nw},
    ::Lifted{<:Type{<:Array},Nw},
    p::Lifted{Ptr{T},Nw,PointerDual{Nw}},
    dims::Lifted,
) where {Nw,T<:FloatOrComplex}
    _dims = primal(dims)
    primal_arr = unsafe_wrap(Array, primal(p), _dims)
    if isempty(primal_arr)
        return Lifted{typeof(primal_arr),Nw}(primal_arr, zero_dual(Val(Nw), primal_arr))
    end
    lanes = _lane_ptrs(T, primal(p), tangent(p), prod(_dims))
    Nw == 1 || _throw_unsupported_ptr(tangent(p), T)
    A = typeof(primal_arr)
    bd = (Nw, size(primal_arr)...)
    block = PartialsBlock(unsafe_wrap(Array, lanes[1], prod(bd)), bd)
    return Lifted{A,Nw}(primal_arr, NDualArray{T,Nw,ndims(A),A}(primal_arr, block))
end
# Pointer elements wrap their `PointerDual` records; any other differentiable pointee lies
# outside the block layout, so its array would have no partials.
function frule!!(
    ::Lifted{typeof(unsafe_wrap),Nw},
    ::Lifted{<:Type{<:Array},Nw},
    p::Lifted{Ptr{T},Nw},
    dims::Lifted,
) where {Nw,T}
    arr = unsafe_wrap(Array, primal(p), primal(dims))
    isempty(arr) && return Lifted{typeof(arr),Nw}(arr, zero_dual(Val(Nw), arr))
    v = tangent(p)
    if T <: Ptr && v.source === _pointer_source(PointerDual{Nw})
        meta = _lane_ptrs(PointerDual{Nw}, primal(p), v, length(arr))[1]
        return Lifted{typeof(arr),Nw}(arr, unsafe_wrap(Array, meta, primal(dims)))
    end
    _check_inactive_ptr(v, T; write=true)
    return Lifted{typeof(arr),Nw}(arr, zero_dual(Val(Nw), arr))
end

function rrule!!(
    ::CoDual{typeof(unsafe_wrap)},
    ::CoDual{<:Type{<:Array}},
    p::CoDual{<:Ptr{T}},
    dims::CoDual,
) where {T}
    _check_tangent_ptr(tangent(p), prod(primal(dims)))
    primal_arr = unsafe_wrap(Array, primal(p), primal(dims))
    tangent_arr = unsafe_wrap(Array, tangent(p), primal(dims))
    function unsafe_wrap_pullback!!(::NoRData)
        return NoRData(), NoRData(), NoRData(), NoRData()
    end

    return CoDual(primal_arr, tangent_arr), unsafe_wrap_pullback!!
end

# atomic_fence
# atomic_pointermodify
# atomic_pointerreplace

# Atomic analogue of `pointerref`/`pointerset` below; keep the pullbacks in sync.
@intrinsic atomic_pointerref
function rrule!!(::CoDual{typeof(atomic_pointerref)}, x, order)
    _x = primal(x)
    _order = primal(order)
    dx = tangent(x)
    # Tangent bookkeeping uses :monotonic: a load-only primal ordering (e.g. :acquire) would
    # throw ConcurrencyViolationError if reused for the pullback's store.
    a = atomic_pointerref(_x, _order)
    da = _check_tangent_ptr(dx) ? atomic_pointerref(dx, :monotonic) : _null_tangent(dx)
    a = CoDual(a, fdata(da))
    if Mooncake.rdata_type(tangent_type(Mooncake._typeof(primal(a)))) == NoRData
        return a, NoPullback((NoRData(), NoRData(), NoRData()))
    else
        function atomic_pointerref_pullback!!(da)
            atomic_pointerset(
                dx, increment_rdata!!(atomic_pointerref(dx, :monotonic), da), :monotonic
            )
            return NoRData(), NoRData(), NoRData()
        end
        return a, atomic_pointerref_pullback!!
    end
end

@intrinsic atomic_pointerset
@inline function rrule!!(
    ::CoDual{typeof(atomic_pointerset)}, p::CoDual{<:Ptr}, x::CoDual, order
)
    _p = primal(p)
    _order = primal(order)
    # Bookkeeping loads/stores use :monotonic: a store-only primal ordering (e.g. :release)
    # would throw ConcurrencyViolationError if reused for these save/restore loads.
    old_value = atomic_pointerref(_p, :monotonic)
    dp = tangent(p)
    old_tangent =
        _check_tangent_ptr(dp) ? atomic_pointerref(dp, :monotonic) : _null_tangent(dp)
    function atomic_pointerset_pullback!!(::NoRData)
        # The entry check threw for a null `dp` needing storage, so nullness suffices here.
        dx_r = dp != C_NULL ? atomic_pointerref(dp, :monotonic) : old_tangent
        atomic_pointerset(_p, old_value, :monotonic)
        dp != C_NULL && atomic_pointerset(dp, old_tangent, :monotonic)
        return NoRData(), NoRData(), rdata(dx_r), NoRData()
    end

    atomic_pointerset(_p, primal(x), _order)
    # zero_tangent(primal(x), tangent(x)) is used to correctly handle
    # Ptr types, whose tangent is purely fdata (a Ptr) with NoRData.
    dp != C_NULL && atomic_pointerset(dp, zero_tangent(primal(x), tangent(x)), :monotonic)
    return p, atomic_pointerset_pullback!!
end

# atomic_pointerswap

@intrinsic bitcast
function frule!!(::Lifted{typeof(bitcast),Nw}, ::Lifted{Type{T},Nw}, x::Lifted) where {Nw,T}
    if !(T <: Ptr) && tangent_type(T) !== NoTangent
        msg =
            "It is not permissible to bitcast to a differentiable type during AD, as " *
            "this risks dropping tangents, and therefore risks silently giving the wrong " *
            "answer. If this call to bitcast appears as part of the implementation of a " *
            "differentiable function, you should write a rule for this function, or modify " *
            "its implementation to avoid the bitcast."
        throw(ArgumentError(msg))
    end
    return _null_lifted(Val(Nw), bitcast(T, primal(x)))
end
@inline function frule!!(
    ::Lifted{typeof(bitcast),Nw}, ::Lifted{Type{T},Nw}, x::Lifted{Ptr{S},Nw,PointerDual{Nw}}
) where {Nw,T<:Ptr,S}
    v = tangent(x)
    B = eltype(T)
    TB = tangent_type(B)
    # A lane erased to `Ptr{Cvoid}` takes the element type it is narrowed to.
    if v.source === _pointer_source(Nothing) && isbitstype(TB) && TB === tangent_type(TB)
        v = PointerDual{Nw}(v.lanes, TB)
    end
    return Lifted{T,Nw}(bitcast(T, primal(x)), v)
end
function rrule!!(f::CoDual{typeof(bitcast)}, t::CoDual{Type{T}}, x) where {T}
    if !(T <: Ptr) && tangent_type(T) !== NoTangent
        msg =
            "It is not permissible to bitcast to a differentiable type during AD, as " *
            "this risks dropping tangents, and therefore risks silently giving the wrong " *
            "answer. If this call to bitcast appears as part of the implementation of a " *
            "differentiable function, you should write a rule for this function, or modify " *
            "its implementation to avoid the bitcast."
        throw(ArgumentError(msg))
    end
    _x = primal(x)
    v = bitcast(T, _x)
    if T <: Ptr && _x isa Ptr
        P, dx = eltype(T), tangent(x)
        if dx != C_NULL && Base.aligned_sizeof(eltype(dx)) > 0
            _check_tangent_ptr(_build_tangent_ptr(dx, P, tangent_type(P)), 1)
        end
        dv = bitcast(Ptr{tangent_type(P)}, dx)
    elseif T <: Ptr && _x isa Union{Int,UInt}
        int2ptr_err_msg =
            "It is not permissible to bitcast from an Int/UInt type to a Ptr type during AD, as " *
            "this risks giving the wrong answer, or causing Julia to segfault. " *
            "If this call to bitcast appears as part of the implementation of a " *
            "differentiable function, you should write a rule for this function, or modify " *
            "its implementation to avoid the bitcast."
        throw(ArgumentError(int2ptr_err_msg))
    else
        dv = NoFData()
    end
    return CoDual(v, dv), NoPullback(f, t, x)
end

@inactive_intrinsic bswap_int
@inactive_intrinsic ceil_llvm

"""
    __cglobal(::Val{s}, x::Vararg{Any, N}) where {s, N}

Replacement for `Core.Intrinsics.cglobal`. `cglobal` is different from the other intrinsics
in that the name `cglobal` is reserved by the language (try creating a variable called
`cglobal` -- Julia will not let you). Additionally, it requires that its first argument,
the specification of the name of the C cglobal variable that this intrinsic returns a
pointer to, is known statically. In this regard it is like foreigncalls.

As a consequence, it requires special handling. The name is converted into a `Val` so that
it is available statically, and the function into which `cglobal` calls are converted is
named `Mooncake.IntrinsicsWrappers.__cglobal`, rather than
`Mooncake.IntrinsicsWrappers.cglobal`.

If you examine the code associated with `Mooncake.intrinsic_to_function`, you will see that
special handling of `cglobal` is used.
"""
__cglobal(::Val{s}, x::Vararg{Any,N}) where {s,N} = cglobal(s, x...)

translate(::Val{Intrinsics.cglobal}) = __cglobal
function Mooncake._is_primitive(
    ::Type{MinimalCtx}, ::Type{<:Mode}, ::Type{<:Tuple{typeof(__cglobal),Vararg}}
)
    return true
end
function frule!!(::Lifted{typeof(__cglobal),Nw}, args::Vararg{Lifted,M}) where {Nw,M}
    return _null_lifted(Val(Nw), __cglobal(tuple_map(primal, args)...))
end
function rrule!!(f::CoDual{typeof(__cglobal)}, args...)
    return Mooncake.uninit_fcodual(__cglobal(map(primal, args)...)), NoPullback(f, args...)
end

@inactive_intrinsic checked_sadd_int
@inactive_intrinsic checked_sdiv_int
@inactive_intrinsic checked_smul_int
@inactive_intrinsic checked_srem_int
@inactive_intrinsic checked_ssub_int
@inactive_intrinsic checked_uadd_int
@inactive_intrinsic checked_udiv_int
@inactive_intrinsic checked_umul_int
@inactive_intrinsic checked_urem_int
@inactive_intrinsic checked_usub_int

@intrinsic copysign_float
function frule!!(
    ::Lifted{typeof(copysign_float),Nw},
    x::Lifted{T,Nw,NDual{T,Nw}},
    y::Lifted{T,Nw,NDual{T,Nw}},
) where {Nw,T<:IEEEFloat}
    z = copysign_float(primal(x), primal(y))
    s = flipsign(sign(primal(x)), primal(y))
    return Lifted{T,Nw}(z, NDual{T,Nw}(z, s .* tangent(x).partials))
end
function rrule!!(::CoDual{typeof(copysign_float)}, x, y)
    _x = primal(x)
    _y = primal(y)
    copysign_float_pullback!!(dz) = NoRData(), dz * flipsign(sign(_x), _y), zero_rdata(_y)
    z = copysign_float(_x, _y)
    return CoDual(z, NoFData()), copysign_float_pullback!!
end

@inactive_intrinsic ctlz_int
@inactive_intrinsic ctpop_int
@inactive_intrinsic cttz_int

@intrinsic div_float
function frule!!(
    ::Lifted{typeof(div_float),Nw}, a::Lifted{T,Nw,NDual{T,Nw}}, b::Lifted{T,Nw,NDual{T,Nw}}
) where {Nw,T<:IEEEFloat}
    c = div_float(primal(a), primal(b))
    da = tangent(a).partials
    db = tangent(b).partials
    # Strict sequential divisions avoid an out-of-range `b^2`.
    dc = map(
        (da, db) -> div_float(da, primal(b)) - (primal(a) * db / primal(b)) / primal(b),
        da,
        db,
    )
    return Lifted{T,Nw}(c, NDual{T,Nw}(c, dc))
end
function rrule!!(::CoDual{typeof(div_float)}, a, b)
    _a = primal(a)
    _b = primal(b)
    _y = div_float(_a, _b)
    div_float_pullback!!(dy) = NoRData(), div_float(dy, _b), (-dy * _a / _b) / _b
    return CoDual(_y, NoFData()), div_float_pullback!!
end

@intrinsic div_float_fast
function frule!!(
    ::Lifted{typeof(div_float_fast),Nw},
    a::Lifted{T,Nw,NDual{T,Nw}},
    b::Lifted{T,Nw,NDual{T,Nw}},
) where {Nw,T<:IEEEFloat}
    c = div_float_fast(primal(a), primal(b))
    da = tangent(a).partials
    db = tangent(b).partials
    dc = map(
        (da, db) -> div_float(da, primal(b)) - (primal(a) * db / primal(b)) / primal(b),
        da,
        db,
    )
    return Lifted{T,Nw}(c, NDual{T,Nw}(c, dc))
end
function rrule!!(::CoDual{typeof(div_float_fast)}, a, b)
    _a = primal(a)
    _b = primal(b)
    _y = div_float_fast(_a, _b)
    function div_float_pullback!!(dy)
        return NoRData(), div_float_fast(dy, _b), (-dy * _a / _b) / _b
    end
    return CoDual(_y, NoFData()), div_float_pullback!!
end

@inactive_intrinsic eq_float
@inactive_intrinsic eq_float_fast
@inactive_intrinsic eq_int
@inactive_intrinsic flipsign_int
@inactive_intrinsic floor_llvm

@intrinsic fma_float
function frule!!(
    ::Lifted{typeof(fma_float),Nw},
    x::Lifted{T,Nw,NDual{T,Nw}},
    y::Lifted{T,Nw,NDual{T,Nw}},
    z::Lifted{T,Nw,NDual{T,Nw}},
) where {Nw,T<:IEEEFloat}
    dy = fma(tangent(x), tangent(y), tangent(z))
    return Lifted{T,Nw}(dy.value, dy)
end
function rrule!!(::CoDual{typeof(fma_float)}, x, y, z)
    _x = primal(x)
    _y = primal(y)
    fma_float_pullback!!(da) = NoRData(), da * _y, da * _x, da
    return CoDual(fma_float(_x, _y, primal(z)), NoFData()), fma_float_pullback!!
end

@intrinsic fpext
function frule!!(
    ::Lifted{typeof(fpext),Nw}, ::Lifted{Type{Pext},Nw}, x::Lifted{P,Nw,NDual{P,Nw}}
) where {Nw,Pext<:IEEEFloat,P<:IEEEFloat}
    return Lifted{Pext,Nw}(fpext(Pext, primal(x)), NDual{Pext,Nw}(tangent(x)))
end
function rrule!!(
    ::CoDual{typeof(fpext)}, ::CoDual{Type{Pext}}, x::CoDual{P}
) where {Pext<:IEEEFloat,P<:IEEEFloat}
    fpext_adjoint!!(dy::Pext) = NoRData(), NoRData(), fptrunc(P, dy)
    return zero_fcodual(fpext(Pext, primal(x))), fpext_adjoint!!
end

@inactive_intrinsic fpiseq
@inactive_intrinsic fptosi
@inactive_intrinsic fptoui

@intrinsic fptrunc
function frule!!(
    ::Lifted{typeof(fptrunc),Nw}, ::Lifted{Type{Ptrunc},Nw}, x::Lifted{P,Nw,NDual{P,Nw}}
) where {Nw,Ptrunc<:IEEEFloat,P<:IEEEFloat}
    return Lifted{Ptrunc,Nw}(fptrunc(Ptrunc, primal(x)), NDual{Ptrunc,Nw}(tangent(x)))
end
function rrule!!(
    ::CoDual{typeof(fptrunc)}, ::CoDual{Type{Ptrunc}}, x::CoDual{P}
) where {Ptrunc<:IEEEFloat,P<:IEEEFloat}
    fptrunc_adjoint!!(dy::Ptrunc) = NoRData(), NoRData(), convert(P, dy)
    return zero_fcodual(fptrunc(Ptrunc, primal(x))), fptrunc_adjoint!!
end

@inactive_intrinsic have_fma
@inactive_intrinsic le_float
@inactive_intrinsic le_float_fast

# llvmcall -- interesting and not implementable at the minute

@inactive_intrinsic lshr_int
@inactive_intrinsic lt_float
@inactive_intrinsic lt_float_fast

@static if VERSION >= v"1.12.0-rc2"
    @intrinsic max_float
    function frule!!(
        ::Lifted{typeof(max_float),Nw},
        a::Lifted{T,Nw,NDual{T,Nw}},
        b::Lifted{T,Nw,NDual{T,Nw}},
    ) where {Nw,T<:IEEEFloat}
        p = max_float(primal(a), primal(b))
        # `NDual` `max` selects as the primal does; `>` is wrong for NaN and signed zeros.
        t = max(tangent(a), tangent(b))
        return Lifted{T,Nw}(p, NDual{T,Nw}(p, t.partials))
    end
    function rrule!!(
        ::CoDual{typeof(max_float)}, a::CoDual{P}, b::CoDual{P}
    ) where {P<:Base.IEEEFloat}
        _a = primal(a)
        _b = primal(b)
        tmp = _a > _b
        x = max_float(_a, _b)
        function max_float_adjoint(dx)
            da = ifelse(tmp, dx, zero(P))
            db = ifelse(tmp, zero(P), dx)
            return NoRData(), da, db
        end
        return zero_fcodual(x), max_float_adjoint
    end

    @intrinsic max_float_fast
    function frule!!(
        ::Lifted{typeof(max_float_fast),Nw},
        a::Lifted{T,Nw,NDual{T,Nw}},
        b::Lifted{T,Nw,NDual{T,Nw}},
    ) where {Nw,T<:IEEEFloat}
        p = max_float_fast(primal(a), primal(b))
        t = ifelse(primal(a) > primal(b), tangent(a), tangent(b))
        return Lifted{T,Nw}(p, NDual{T,Nw}(p, t.partials))
    end
    function rrule!!(
        ::CoDual{typeof(max_float_fast)}, a::CoDual{P}, b::CoDual{P}
    ) where {P<:Base.IEEEFloat}
        _a = primal(a)
        _b = primal(b)
        tmp = _a > _b
        x = max_float_fast(_a, _b)
        function max_float_fast_adjoint(dx)
            da = ifelse(tmp, dx, zero(P))
            db = ifelse(tmp, zero(P), dx)
            return NoRData(), da, db
        end
        return zero_fcodual(x), max_float_fast_adjoint
    end

    @intrinsic min_float
    function frule!!(
        ::Lifted{typeof(min_float),Nw},
        a::Lifted{T,Nw,NDual{T,Nw}},
        b::Lifted{T,Nw,NDual{T,Nw}},
    ) where {Nw,T<:IEEEFloat}
        p = min_float(primal(a), primal(b))
        t = min(tangent(a), tangent(b))
        return Lifted{T,Nw}(p, NDual{T,Nw}(p, t.partials))
    end
    function rrule!!(
        ::CoDual{typeof(min_float)}, a::CoDual{P}, b::CoDual{P}
    ) where {P<:Base.IEEEFloat}
        _a = primal(a)
        _b = primal(b)
        tmp = _a < _b
        x = min_float(_a, _b)
        function min_float_adjoint(dx)
            da = ifelse(tmp, dx, zero(P))
            db = ifelse(tmp, zero(P), dx)
            return NoRData(), da, db
        end
        return zero_fcodual(x), min_float_adjoint
    end

    @intrinsic min_float_fast
    function frule!!(
        ::Lifted{typeof(min_float_fast),Nw},
        a::Lifted{T,Nw,NDual{T,Nw}},
        b::Lifted{T,Nw,NDual{T,Nw}},
    ) where {Nw,T<:IEEEFloat}
        p = min_float_fast(primal(a), primal(b))
        t = ifelse(primal(a) < primal(b), tangent(a), tangent(b))
        return Lifted{T,Nw}(p, NDual{T,Nw}(p, t.partials))
    end
    function rrule!!(
        ::CoDual{typeof(min_float_fast)}, a::CoDual{P}, b::CoDual{P}
    ) where {P<:Base.IEEEFloat}
        _a = primal(a)
        _b = primal(b)
        tmp = _a < _b
        x = min_float_fast(_a, _b)
        function min_float_fast_adjoint(dx)
            da = ifelse(tmp, dx, zero(P))
            db = ifelse(tmp, zero(P), dx)
            return NoRData(), da, db
        end
        return zero_fcodual(x), min_float_fast_adjoint
    end
end

@intrinsic mul_float
function frule!!(
    ::Lifted{typeof(mul_float),Nw}, a::Lifted{T,Nw,NDual{T,Nw}}, b::Lifted{T,Nw,NDual{T,Nw}}
) where {Nw,T<:IEEEFloat}
    p = mul_float(primal(a), primal(b))
    dp = tangent(a) * tangent(b)
    return Lifted{T,Nw}(p, dp)
end
function rrule!!(::CoDual{typeof(mul_float)}, a, b)
    _a = primal(a)
    _b = primal(b)
    mul_float_pb!!(dc) = NoRData(), dc * _b, _a * dc
    return CoDual(mul_float(_a, _b), NoFData()), mul_float_pb!!
end

@intrinsic mul_float_fast
function frule!!(
    ::Lifted{typeof(mul_float_fast),Nw},
    a::Lifted{T,Nw,NDual{T,Nw}},
    b::Lifted{T,Nw,NDual{T,Nw}},
) where {Nw,T<:IEEEFloat}
    c = mul_float_fast(primal(a), primal(b))
    dc = tangent(a) * tangent(b)
    return Lifted{T,Nw}(c, dc)
end
function rrule!!(::CoDual{typeof(mul_float_fast)}, a, b)
    _a = primal(a)
    _b = primal(b)
    mul_float_fast_pb!!(dc) = NoRData(), dc * _b, _a * dc
    return CoDual(mul_float_fast(_a, _b), NoFData()), mul_float_fast_pb!!
end

@inactive_intrinsic mul_int

@intrinsic muladd_float
function frule!!(
    ::Lifted{typeof(muladd_float),Nw},
    x::Lifted{T,Nw,NDual{T,Nw}},
    y::Lifted{T,Nw,NDual{T,Nw}},
    z::Lifted{T,Nw,NDual{T,Nw}},
) where {Nw,T<:IEEEFloat}
    dy = muladd(tangent(x), tangent(y), tangent(z))
    return Lifted{T,Nw}(dy.value, dy)
end
function rrule!!(::CoDual{typeof(muladd_float)}, x, y, z)
    _x = primal(x)
    _y = primal(y)
    _z = primal(z)
    muladd_float_pullback!!(da) = NoRData(), da * _y, da * _x, da
    return CoDual(muladd_float(_x, _y, _z), NoFData()), muladd_float_pullback!!
end

@inactive_intrinsic ne_float
@inactive_intrinsic ne_float_fast
@inactive_intrinsic ne_int

@intrinsic neg_float
function frule!!(
    ::Lifted{typeof(neg_float),Nw}, x::Lifted{T,Nw,NDual{T,Nw}}
) where {Nw,T<:IEEEFloat}
    return Lifted{T,Nw}(neg_float(primal(x)), -tangent(x))
end
function rrule!!(::CoDual{typeof(neg_float)}, x)
    _x = primal(x)
    neg_float_pullback!!(dy) = NoRData(), -dy
    return CoDual(neg_float(_x), NoFData()), neg_float_pullback!!
end

@intrinsic neg_float_fast
function frule!!(
    ::Lifted{typeof(neg_float_fast),Nw}, x::Lifted{T,Nw,NDual{T,Nw}}
) where {Nw,T<:IEEEFloat}
    return Lifted{T,Nw}(neg_float_fast(primal(x)), -tangent(x))
end
function rrule!!(::CoDual{typeof(neg_float_fast)}, x)
    _x = primal(x)
    neg_float_fast_pullback!!(dy) = NoRData(), -dy
    return CoDual(neg_float_fast(_x), NoFData()), neg_float_fast_pullback!!
end

@inactive_intrinsic neg_int
@inactive_intrinsic not_int
@inactive_intrinsic or_int

@intrinsic pointerref
function rrule!!(::CoDual{typeof(pointerref)}, x, y, z)
    _x = primal(x)
    _y = primal(y)
    _z = primal(z)
    dx = tangent(x)
    a = pointerref(_x, _y, _z)
    da = _check_tangent_ptr(dx) ? pointerref(dx, _y, _z) : _null_tangent(dx)
    a = CoDual(a, fdata(da))
    if Mooncake.rdata_type(tangent_type(Mooncake._typeof(primal(a)))) == NoRData
        return a, NoPullback((NoRData(), NoRData(), NoRData(), NoRData()))
    else
        function pointerref_pullback!!(da)
            pointerset(dx, increment_rdata!!(pointerref(dx, _y, _z), da), _y, _z)
            return NoRData(), NoRData(), NoRData(), NoRData()
        end
        return a, pointerref_pullback!!
    end
end

@intrinsic pointerset
@inline function rrule!!(::CoDual{typeof(pointerset)}, p, x, idx, z)
    _p = primal(p)
    _idx = primal(idx)
    _z = primal(z)
    old_value = pointerref(_p, _idx, _z)
    dp = tangent(p)
    old_tangent = _check_tangent_ptr(dp) ? pointerref(dp, _idx, _z) : _null_tangent(dp)
    function pointerset_pullback!!(::NoRData)
        # The entry check threw for a null `dp` needing storage, so nullness suffices here.
        dx_r = dp != C_NULL ? pointerref(dp, _idx, _z) : old_tangent
        pointerset(_p, old_value, _idx, _z)
        dp != C_NULL && pointerset(dp, old_tangent, _idx, _z)
        return NoRData(), NoRData(), rdata(dx_r), NoRData(), NoRData()
    end

    pointerset(_p, primal(x), _idx, _z)
    # zero_tangent(primal(x), tangent(x)) is used to correctly handle
    # Ptr types, whose tangent is purely fdata (a Ptr) with NoRData.
    dp != C_NULL && pointerset(dp, zero_tangent(primal(x), tangent(x)), _idx, _z)
    return p, pointerset_pullback!!
end

for (load, store) in ((:pointerref, :pointerset), (:atomic_pointerref, :atomic_pointerset))
    @eval begin
        function frule!!(
            ::Lifted{typeof($load),Nw},
            x::Lifted{Ptr{T},Nw,PointerDual{Nw}},
            args::Vararg{Lifted,K},
        ) where {Nw,T<:FloatOrComplex,K}
            lanes = _lane_ptrs(T, primal(x), tangent(x))
            a = $load(primal(x), map(primal, args)...)
            parts = map(dp -> $load(dp, map(primal, args)...), lanes)
            return Lifted{T,Nw}(a, _scalar_ndual(a, parts))
        end
        function frule!!(
            ::Lifted{typeof($load),Nw}, x::Lifted{Ptr{T},Nw}, args::Vararg{Lifted,K}
        ) where {Nw,T,K}
            _check_inactive_ptr(tangent(x), T)
            return _null_lifted(Val(Nw), $load(primal(x), map(primal, args)...))
        end
        function frule!!(
            ::Lifted{typeof($store),Nw},
            p::Lifted{Ptr{T},Nw,PointerDual{Nw}},
            x::Lifted,
            args::Vararg{Lifted,K},
        ) where {Nw,T,K}
            v = tangent(p)
            _args = map(primal, args)
            if T <: Ptr && v.source === _pointer_source(PointerDual{Nw})
                # Pointer elements keep one shared `PointerDual` record per element.
                meta = _lane_ptrs(PointerDual{Nw}, primal(p), v)[1]
                $store(primal(p), primal(x), _args...)
                pointerset(meta, tangent(x), $(store === :pointerset ? :(_args[1]) : 1), 1)
            elseif isconcretetype(T) && _has_tangent(T) && v.source === _pointer_source(T)
                lanes = _lane_ptrs(T, primal(p), v)
                $store(primal(p), primal(x), _args...)
                for lane in 1:Nw
                    $store(lanes[lane], tangent(x, lane), _args...)
                end
            else
                _check_inactive_ptr(v, T; write=true)
                $store(primal(p), primal(x), _args...)
            end
            return p
        end
    end
end

# A pointer access is active and uses its lanes (`_lane_ptrs`), or inactive and touches the
# primal alone (`_check_inactive_ptr`). Both refuse through `_throw_unsupported_ptr`.

# One typed pointer per lane. Throws unless the lanes address partials laid out as `E`: null
# lanes have none, and the `uninit_*` placeholder lane aliases the primal.
@inline function _lane_ptrs(::Type{E}, p::Ptr, v::PointerDual{N}, n=1) where {E,N}
    v.source === _pointer_source(E) || _throw_unsupported_ptr(v, E)
    lanes = map(l -> bitcast(Ptr{E}, l), v.lanes)
    n > 0 &&
        !(isbitstype(E) && sizeof(E) == 0) &&
        any(l -> l == C_NULL || UInt(l) == UInt(p), lanes) &&
        _throw_unsupported_ptr(v, E)
    return lanes
end
# Throws if `T` has a tangent, unless it is a pointer in storage without partials, or if a
# write could leave partials behind the pointer stale.
@inline function _check_inactive_ptr(v::PointerDual, ::Type{T}; write=false) where {T}
    inactive =
        !_has_tangent(T) || (
            T <: Ptr &&
            all(l -> l == C_NULL, v.lanes) &&
            v.source in (_pointer_source(NoDual), _pointer_source(NoTangent))
        )
    inactive && (!write || v.source === _pointer_source(NoTangent)) ||
        _throw_unsupported_ptr(v, T, false)
    return nothing
end
@noinline function _throw_unsupported_ptr(
    v::PointerDual{N}, ::Type{T}, active=true
) where {N,T}
    # A pointer to boxed values never addresses partials of one element type.
    matches = isconcretetype(T) && v.source === _pointer_source(T)
    reason = if !_has_tangent(T)
        "writing through a pointer of unknown provenance, or re-typed from differentiable " *
        "storage, could leave partials stale."
    elseif matches && active && N > 1
        "raw pointers into differentiated storage are unsupported at chunk width $N. Use " *
        "`Config(chunk_size=1)`."
    elseif v.source === _pointer_source(NoDual) ||
        (matches && (active || C_NULL in v.lanes))
        "the pointer has no partials storage behind it, such as a bare `Ptr` argument or " *
        "re-typed raw bytes."
    elseif matches
        "elements of this type cannot be loaded or wrapped through a pointer. Use reverse mode."
    else
        "the pointer does not address partials of its element type: it was re-typed, or its " *
        "values and partials are interleaved (a struct, tuple or object). Use reverse mode."
    end
    throw(ArgumentError("Forward-mode AD does not support this pointer access: " * reason))
end

@inactive_intrinsic rint_llvm
@inactive_intrinsic sdiv_int
@inactive_intrinsic sext_int
@inactive_intrinsic shl_int
@inactive_intrinsic sitofp
@inactive_intrinsic sle_int
@inactive_intrinsic slt_int

@intrinsic sqrt_llvm
function frule!!(
    ::Lifted{typeof(sqrt_llvm),Nw}, x::Lifted{T,Nw,NDual{T,Nw}}
) where {Nw,T<:IEEEFloat}
    _x, dx = extract(x)
    y = sqrt_llvm(_x)
    dy = NDual{T,Nw}(y, Mooncake.Nfwd._pt_guarded_scale(dx.partials, inv(2 * y)))
    return Lifted{T,Nw}(y, dy)
end
function rrule!!(::CoDual{typeof(sqrt_llvm)}, x::CoDual{P}) where {P}
    _y = sqrt_llvm(primal(x))
    function llvm_sqrt_pullback!!(dy)
        dx = nan_tangent_guard(dy, dy / (2 * _y))
        return NoRData(), dx
    end
    return CoDual(_y, NoFData()), llvm_sqrt_pullback!!
end

@intrinsic sqrt_llvm_fast
function frule!!(
    ::Lifted{typeof(sqrt_llvm_fast),Nw}, x::Lifted{T,Nw,NDual{T,Nw}}
) where {Nw,T<:IEEEFloat}
    _x, dx = extract(x)
    y = sqrt_llvm_fast(_x)
    dy = NDual{T,Nw}(y, Mooncake.Nfwd._pt_guarded_scale(dx.partials, inv(2 * y)))
    return Lifted{T,Nw}(y, dy)
end
function rrule!!(::CoDual{typeof(sqrt_llvm_fast)}, x::CoDual{P}) where {P}
    _y = sqrt_llvm_fast(primal(x))
    function llvm_sqrt_fast_pullback!!(dy)
        dx = nan_tangent_guard(dy, dy / (2 * _y))
        return NoRData(), dx
    end
    return CoDual(_y, NoFData()), llvm_sqrt_fast_pullback!!
end

@inactive_intrinsic srem_int

@intrinsic sub_float
function frule!!(
    ::Lifted{typeof(sub_float),Nw}, a::Lifted{T,Nw,NDual{T,Nw}}, b::Lifted{T,Nw,NDual{T,Nw}}
) where {Nw,T<:IEEEFloat}
    c = sub_float(primal(a), primal(b))
    dc = tangent(a) - tangent(b)
    return Lifted{T,Nw}(c, dc)
end
function rrule!!(::CoDual{typeof(sub_float)}, a, b)
    _a = primal(a)
    _b = primal(b)
    sub_float_pullback!!(dc) = NoRData(), dc, -dc
    return CoDual(sub_float(_a, _b), NoFData()), sub_float_pullback!!
end

@intrinsic sub_float_fast
function frule!!(
    ::Lifted{typeof(sub_float_fast),Nw},
    a::Lifted{T,Nw,NDual{T,Nw}},
    b::Lifted{T,Nw,NDual{T,Nw}},
) where {Nw,T<:IEEEFloat}
    c = sub_float_fast(primal(a), primal(b))
    dc = tangent(a) - tangent(b)
    return Lifted{T,Nw}(c, dc)
end
function rrule!!(::CoDual{typeof(sub_float_fast)}, a, b)
    _a = primal(a)
    _b = primal(b)
    sub_float_fast_pullback!!(dc) = NoRData(), dc, -dc
    return CoDual(sub_float_fast(_a, _b), NoFData()), sub_float_fast_pullback!!
end

@inactive_intrinsic sub_int

@intrinsic sub_ptr
function rrule!!(::CoDual{typeof(sub_ptr)}, a, b)
    throw(error("sub_ptr intrinsic hit. This should never happen. Please open an issue"))
end

@inactive_intrinsic trunc_int
@inactive_intrinsic trunc_llvm
@inactive_intrinsic udiv_int
@inactive_intrinsic uitofp
@inactive_intrinsic ule_int
@inactive_intrinsic ult_int
@inactive_intrinsic urem_int
@inactive_intrinsic xor_int
@inactive_intrinsic zext_int

# This intrinsic was removed in 1.11 as part of the Array implementation refactor.
@static if VERSION < v"1.11.0-rc4"
    @inactive_intrinsic arraylen
end

end # IntrinsicsWrappers

@zero_derivative MinimalCtx Tuple{typeof(<:),Any,Any}
@zero_derivative MinimalCtx Tuple{typeof(===),Any,Any}

# Core._abstracttype

#
# Core._apply_iterate
#
# We don't differentiate `Core._apply_iterate`. Instead, we differentiate
# _apply_iterate_equivalent instead, having replaced all calls to _apply_iterate with it as
# a pre-processing step.

# A function with the same semantics as `Core._apply_iterate`, but which is differentiable.
function _apply_iterate_equivalent(itr, f::F, args::Vararg{Any,N}) where {F,N}
    # Must not convert arguments, as `vcat` promotion does (`Float64` beside `ComplexF64`,
    # `Irrational`s to `Float64`): mixed element types are collected into `Any[]`.
    vs = map(collect, args)
    T = all(v -> eltype(v) === eltype(first(vs)), vs) ? eltype(first(vs)) : Any
    vec_args = N == 1 ? only(vs) : foldl(append!, vs; init=T[])
    tuple_args = __vec_to_tuple(vec_args)
    return tuple_splat(f, tuple_args)
end

# A primitive used to avoid exposing `_apply_iterate_equivalent` to `Core._apply_iterate`.
__vec_to_tuple(v::Vector) = Tuple(v)

@is_primitive MinimalCtx Tuple{typeof(__vec_to_tuple),Vector}
@inline function frule!!(
    ::Lifted{typeof(__vec_to_tuple),Nw}, v::Lifted{<:Vector,Nw,<:AbstractVector}
) where {Nw}
    x = __vec_to_tuple(primal(v))
    if dual_type(Val(Nw), typeof(x)) === NoDual
        return zero_lifted(Val(Nw), x)
    else
        return Lifted{typeof(x),Nw}(x, Tuple(tangent(v)))
    end
end

function rrule!!(::CoDual{typeof(__vec_to_tuple)}, v::CoDual{<:Vector})
    dv = tangent(v)
    y = CoDual(Tuple(primal(v)), fdata(Tuple(dv)))
    function vec_to_tuple_pb!!(dy::Union{Tuple,NoRData})
        if dy isa Tuple
            for n in eachindex(dy)
                dv[n] = increment_rdata!!(dv[n], dy[n])
            end
        end
        return NoRData(), NoRData()
    end
    return y, vec_to_tuple_pb!!
end

# Core._apply_pure
# Core._call_in_world
# Core._call_in_world_total
# Core._call_latest

# Doesn't do anything differentiable.
@zero_adjoint MinimalCtx Tuple{typeof(Core._compute_sparams),Vararg}

# Core._equiv_typedef
# Core._expr
# Core._primitivetype
# Core._setsuper!
# Core._structtype

@foldable @inline dual_type(::Val{N}, ::Type{Core.SimpleVector}) where {N} = Vector{Any}
function frule!!(
    ::Lifted{typeof(Core._svec_ref),Nw}, v::Lifted{Core.SimpleVector}, _ind::Lifted{Int}
) where {Nw}
    ind = primal(_ind)
    pv = Core._svec_ref(primal(v), ind)
    return Lifted{typeof(pv),Nw}(pv, tangent(v)[ind])
end
function rrule!!(
    f::CoDual{typeof(Core._svec_ref)}, _v::CoDual{Core.SimpleVector}, _ind::CoDual{Int}
)
    ind = primal(_ind)
    v, dv = extract(_v)
    pv = Core._svec_ref(v, ind)
    tv = getindex(dv, ind)
    return _svec_ref_rrule(f, _v, _ind, pv, tv)
end

# Function barrier to limit runtime dispatch
function _svec_ref_rrule(f, _v, _ind, pv, tv)
    ind = primal(_ind)
    a = CoDual(pv, fdata(tv))
    if rdata_type(tangent_type(_typeof(pv))) == NoRData
        return a, NoPullback(f, _v, _ind)
    else
        function _svec_ref_pullback!!(da)
            dv = tangent(_v)
            setindex!(dv, increment_rdata!!(getindex(dv, ind), da), ind)
            return NoRData(), NoRData(), NoRData()
        end
        return a, _svec_ref_pullback!!
    end
end

function frule!!(f::Lifted{typeof(svec),Nw}, args::Vararg{Any,N}) where {Nw,N}
    primal_output = svec(map(primal, args)...)
    # Tangent type for `SimpleVector` is `Vector{Any}`
    dual_output = collect(Any, map(tangent, args))
    return Lifted{Core.SimpleVector,Nw}(primal_output, dual_output)
end

for f in (:_zero_dual_internal, :_uninit_dual_internal)
    @eval function $f(::Val{N}, v::Core.SimpleVector, c::MaybeCache) where {N}
        return Any[$f(Val(N), v[i], c) for i in 1:length(v)]
    end
end
function _randn_dual_internal(
    ::Val{N}, rng::AbstractRNG, v::Core.SimpleVector, c::MaybeCache
) where {N}
    return Any[_randn_dual_internal(Val(N), rng, v[i], c) for i in 1:length(v)]
end
# The generic fieldcount-0 fallback would return `NTuple{N,Vector{Any}}`.
for f in (:zero_dual, :uninit_dual)
    @eval function $f(::Val{N}, v::Core.SimpleVector) where {N}
        return Any[$f(Val(N), v[i]) for i in 1:length(v)]
    end
end
function randn_dual(::Val{N}, rng::AbstractRNG, v::Core.SimpleVector) where {N}
    return Any[randn_dual(Val(N), rng, v[i]) for i in 1:length(v)]
end
function _lift_internal(v::Core.SimpleVector, ẋ::Vector{Any}, c::IdDict)
    _check_seed_size(v, ẋ)
    return Lifted{Core.SimpleVector,1}(
        v, Any[tangent(_lift_internal(v[i], ẋ[i], c)) for i in 1:length(v)]
    )
end
function _tangent_internal(
    x::Lifted{Core.SimpleVector,N,Vector{Any}}, lane::Integer, cache::IdDict
) where {N}
    p = primal(x)
    v = tangent(x)
    return Any[
        _tangent_internal(Lifted{typeof(p[i]),N}(p[i], v[i]), lane, cache) for
        i in 1:length(p)
    ]
end

function rrule!!(f::CoDual{typeof(svec)}, args::Vararg{Any,N}) where {N}
    primal_output = svec(map(primal, args)...)
    # Tangent type for `SimpleVector` is `Vector{Any}`
    tangent_output = collect(
        Any,
        map(args) do x
            return tangent(x.dx, zero_rdata(x.x))
        end,
    )
    function svec_pullback!!(::NoRData)
        return NoRData(), map(rdata, tangent_output)...
    end
    return CoDual(primal_output, tangent_output), svec_pullback!!
end

@static if VERSION > v"1.12-"
    function frule!!(f::Lifted{typeof(Core._svec_len)}, v::Lifted)
        return Mooncake.zero_derivative(f, v)
    end
    function rrule!!(f::CoDual{typeof(Core._svec_len)}, v)
        return zero_fcodual(Core._svec_len(primal(v))), NoPullback(f, v)
    end
end

# Core._typebody!
function frule!!(::Lifted{typeof(Core._typevar),Nw}, args...) where {Nw}
    y = Core._typevar(map(primal, args)...)
    return Lifted{typeof(y),Nw}(y, NoDual())
end
function rrule!!(f::CoDual{typeof(Core._typevar)}, args...)
    return zero_fcodual(Core._typevar(map(primal, args)...)), NoPullback(f, args...)
end

function frule!!(::Lifted{typeof(Core.apply_type),Nw}, args...) where {Nw}
    y = Core.apply_type(map(primal, args)...)
    # A free `TypeVar` makes `y` new on each call, so `Lifted{P,N}(y, v)` would recompile.
    # Other types need it (~1 us at run time): without `Type{y}`, `y(undef, 2)` throws.
    Base.has_free_typevars(y) && return Lifted{typeof(y),Nw,NoDual}(y, NoDual())
    return Lifted{typeof(y),Nw}(y, NoDual())
end
function rrule!!(f::CoDual{typeof(Core.apply_type)}, args...)
    T = Core.apply_type(tuple_map(primal, args)...)
    return CoDual{_typeof(T),NoFData}(T, NoFData()), NoPullback(f, args...)
end

function frule!!(
    ::Lifted{typeof(compilerbarrier),Nw}, setting::Lifted{Symbol,Nw}, v::Lifted{P,Nw}
) where {Nw,P}
    s = primal(setting)
    return Lifted{P,Nw}(compilerbarrier(s, primal(v)), compilerbarrier(s, tangent(v)))
end
function rrule!!(::CoDual{typeof(compilerbarrier)}, setting::CoDual{Symbol}, val::CoDual)
    compilerbarrier_pb(dout) = NoRData(), NoRData(), dout
    return compilerbarrier(setting.x, val), compilerbarrier_pb
end

# Core.donotdelete
# Core.finalizer
# Core.get_binding_type

@inline function frule!!(
    ::Lifted{typeof(Core.ifelse),Nw}, cond::Lifted{Bool,Nw}, a::Lifted, b::Lifted
) where {Nw}
    return primal(cond) ? a : b
end
function rrule!!(f::CoDual{typeof(Core.ifelse)}, cond, a::A, b::B) where {A,B}
    _cond = primal(cond)
    p_a = primal(a)
    p_b = primal(b)
    pb!! =
        if rdata_type(tangent_type(A)) == NoRData && rdata_type(tangent_type(B)) == NoRData
            NoPullback(f, cond, a, b)
        else
            lazy_da = lazy_zero_rdata(p_a)
            lazy_db = lazy_zero_rdata(p_b)
            function ifelse_pullback!!(dc)
                da = ifelse(_cond, dc, instantiate(lazy_da))
                db = ifelse(_cond, instantiate(lazy_db), dc)
                return NoRData(), NoRData(), da, db
            end
        end

    # It's a good idea to split up applying ifelse to the primal and tangent. This is
    # because if you push a `CoDual` through ifelse, it _forces_ the construction of the
    # CoDual. Conversely, if you pass through the primal and tangents separately, the
    # compiler will often be able to avoid constructing the CoDual at all by inlining lots
    # of stuff away.
    return CoDual(ifelse(_cond, p_a, p_b), ifelse(_cond, tangent(a), tangent(b))), pb!!
end

@zero_derivative MinimalCtx Tuple{typeof(Core.sizeof),Any}

# Core.svec

@zero_derivative MinimalCtx Tuple{typeof(applicable),Vararg}
@zero_derivative MinimalCtx Tuple{typeof(fieldtype),Vararg}

const StandardFDataType = Union{Tuple,NamedTuple,FData,MutableTangent,NoFData}

for bounds in ((), (:inbounds,))
    bounds_args = [:($b::Lifted) for b in bounds]
    bounds_vals = [:(primal($b)) for b in bounds]
    @eval begin
        function frule!!(
            ::Lifted{typeof(getfield),Nw}, x::Lifted, name::Lifted, $(bounds_args...)
        ) where {Nw}
            # Not via `lgetfield`: `Val(_name)` of a runtime name dispatches dynamically.
            _name = primal(name)
            y = getfield(primal(x), _name, $(bounds_vals...))
            # A NoDual parent can have a differentiable field (a SimpleVector, say).
            # Its zero partials are minted per read, so a write through the field is lost.
            tangent(x) isa NoDual && return zero_lifted(Val(Nw), y)
            _check_field_storage(primal(x), tangent(x))
            V_i = _get_lifted_field(tangent(x), _name)
            return _read_lifted(Val(Nw), y, V_i)
        end
        # NDualRef keeps its partials apart, so rebuild the scalar V as lgetfield does.
        function frule!!(
            ::Lifted{typeof(getfield),Nw},
            x::Lifted{<:Base.RefValue{P},Nw,<:NDualRef},
            name::Lifted,
            $(bounds_args...),
        ) where {Nw,P<:FloatOrComplex}
            v = getfield(primal(x), primal(name), $(bounds_vals...))
            return Lifted{P,Nw}(v, _scalar_ndual(v, tangent(x).partials[]))
        end
    end
end
function rrule!!(
    f::CoDual{typeof(getfield)}, x::CoDual{P,<:StandardFDataType}, name::CoDual
) where {P}
    if tangent_type(P) == NoTangent
        y = uninit_fcodual(getfield(primal(x), primal(name)))
        return y, NoPullback(f, x, name)
    elseif !ismutabletype(P)
        # Immutable structs can update the selected field directly without going through lgetfield.
        dx_r = lazy_zero_rdata(primal(x))
        _name = primal(name)
        function immutable_lgetfield_pb!!(dy)
            return NoRData(), increment_field!!(instantiate(dx_r), dy, _name), NoRData()
        end
        yp = getfield(primal(x), _name)
        y = CoDual(yp, _get_fdata_field(primal(x), tangent(x), _name))
        return y, immutable_lgetfield_pb!!
    else
        return rrule!!(uninit_fcodual(lgetfield), x, uninit_fcodual(Val(primal(name))))
    end
end

function rrule!!(
    f::CoDual{typeof(getfield)}, x::CoDual{P,F}, name::CoDual, order::CoDual
) where {P,F<:StandardFDataType}
    if tangent_type(P) == NoTangent
        y = uninit_fcodual(getfield(primal(x), primal(name)))
        return y, NoPullback(f, x, name, order)
    elseif !ismutabletype(P)
        # The ordered immutable case can use the same direct field update path.
        dx_r = lazy_zero_rdata(primal(x))
        _name = primal(name)
        function immutable_lgetfield_pb!!(dy)
            tmp = increment_field!!(instantiate(dx_r), dy, _name)
            return NoRData(), tmp, NoRData(), NoRData()
        end
        yp = getfield(primal(x), _name, primal(order))
        y = CoDual(yp, _get_fdata_field(primal(x), tangent(x), _name))
        return y, immutable_lgetfield_pb!!
    else
        literal_name = uninit_fcodual(Val(primal(name)))
        literal_order = uninit_fcodual(Val(primal(order)))
        return rrule!!(uninit_fcodual(lgetfield), x, literal_name, literal_order)
    end
end

# TODO: remove once no remaining callers depend on the older homogeneous-immutable
# getfield fast-path selection.
@generated is_homogeneous_and_immutable(::P) where {P<:Tuple} = allequal(fieldtypes(P))

@inline is_homogeneous_and_immutable(p::NamedTuple) = is_homogeneous_and_immutable(Tuple(p))
is_homogeneous_and_immutable(::Any) = false

# # Highly specialised rrule to handle tuples of DataTypes.
# function rrule!!(::CoDual{typeof(getfield)}, value::CoDual{P}, name::CoDual) where {P<:NTuple{<:Any, DataType}}
#     pb!! = NoPullback((NoRData(), NoRData(), NoRData(), NoRData()))
#     y = CoDual{DataType, NoFData}(getfield(primal(value), primal(name)), NoFData())
#     return y, pb!!
# end
# function rrule!!(::CoDual{typeof(getfield)}, value::CoDual{P}, name::CoDual, order::CoDual) where {P<:NTuple{<:Any, DataType}}
#     pb!! = NoPullback((NoRData(), NoRData(), NoRData(), NoRData()))
#     y = CoDual{DataType, NoFData}(getfield(primal(value), primal(name), primal(order)), NoFData())
#     return y, pb!!
# end

@zero_derivative MinimalCtx Tuple{typeof(getglobal),Any,Any}

# invoke

@zero_derivative MinimalCtx Tuple{typeof(isa),Any,Any}
@zero_derivative MinimalCtx Tuple{typeof(isdefined),Vararg}

# modifyfield!

@zero_derivative MinimalCtx Tuple{typeof(nfields),Any}

# replacefield!

function frule!!(
    ::Lifted{typeof(setfield!),Nw}, value::Lifted, name::Lifted, x::Lifted
) where {Nw}
    literal_name = zero_lifted(Val(Nw), Val(primal(name)))
    return frule!!(zero_lifted(Val(Nw), lsetfield!), value, literal_name, x)
end
function rrule!!(::CoDual{typeof(setfield!)}, value::CoDual, name::CoDual, x::CoDual)
    literal_name = uninit_fcodual(Val(primal(name)))
    return rrule!!(uninit_fcodual(lsetfield!), value, literal_name, x)
end

# swapfield!

frule!!(::Lifted{typeof(throw)}, args::Lifted...) = throw(map(primal, args)...)
function rrule!!(::CoDual{typeof(throw)}, args::CoDual...)
    throw(map(primal, args)...), _ -> (NoRData(), map(_ -> NoRData(), args)...)
end

# Only defined in v1.12+
@static if isdefined(Core, :throw_methoderror)
    frule!!(::Lifted{typeof(Core.throw_methoderror)}, args::Lifted...) = Core.throw_methoderror(
        map(primal, args)...
    )
    function rrule!!(::CoDual{typeof(Core.throw_methoderror)}, args::CoDual...)
        return (
            Core.throw_methoderror(map(primal, args)...),
            _ -> (NoRData(), map(_ -> NoRData(), args)...),
        )
    end
end

function frule!!(::Lifted{typeof(Core.throw_inexacterror)}, args::Lifted...)
    Core.throw_inexacterror(map(primal, args)...)
end
function rrule!!(::CoDual{typeof(Core.throw_inexacterror)}, args::CoDual...)
    return (
        Core.throw_inexacterror(map(primal, args)...),
        _ -> (NoRData(), map(_ -> NoRData(), args)...),
    )
end

struct TuplePullback{N} end

@inline (::TuplePullback{N})(dy::Tuple) where {N} = NoRData(), dy...

@inline function (::TuplePullback{N})(::NoRData) where {N}
    return NoRData(), ntuple(_ -> NoRData(), N)...
end

function frule!!(f::Lifted{typeof(tuple),Nw}, args::Vararg{Any,N}) where {Nw,N}
    primal_output = tuple(map(primal, args)...)
    if dual_type(Val(Nw), _typeof(primal_output)) === NoDual
        return zero_lifted(Val(Nw), primal_output)
    else
        # Not `_typeof`: it sharpens `DataType` elements to `Type{X}`, which the value is not.
        return Lifted{typeof(primal_output),Nw}(primal_output, map(tangent, args))
    end
end

function rrule!!(f::CoDual{typeof(tuple)}, args::Vararg{Any,N}) where {N}
    primal_output = tuple(map(primal, args)...)
    if tangent_type(_typeof(primal_output)) == NoTangent
        return zero_fcodual(primal_output), NoPullback(f, args...)
    else
        if fdata_type(tangent_type(_typeof(primal_output))) == NoFData
            return zero_fcodual(primal_output), TuplePullback{N}()
        else
            return CoDual(primal_output, tuple(map(tangent, args)...)), TuplePullback{N}()
        end
    end
end

function frule!!(
    ::Lifted{typeof(typeassert),Nw}, x::Lifted{P,Nw}, type::Lifted
) where {Nw,P}
    return Lifted{P,Nw}(typeassert(primal(x), primal(type)), tangent(x))
end
function rrule!!(::CoDual{typeof(typeassert)}, x::CoDual, type::CoDual)
    typeassert_pullback(dy) = NoRData(), dy, NoRData()
    return CoDual(typeassert(primal(x), primal(type)), tangent(x)), typeassert_pullback
end

@zero_derivative MinimalCtx Tuple{typeof(typeof),Any}

function __pointers_to_pointers()
    # Pointer to pointer.
    c_1 = [5.0]
    c_2 = [3.0, 4.0]
    c = [pointer(c_1), pointer(c_2)]

    c_new_val = [6.0, 5.0, 4.0]
    cs = (c_1, c_2, c, c_new_val)

    # Tangents of pointers to pointers.
    dc_1 = copy(c_1)
    dc_2 = copy(c_2)
    dc = [pointer(dc_1), pointer(dc_2)]
    dc_new_val = randn(3)
    dcs = (dc_1, dc_2, dc, dc_new_val)
    return cs, dcs
end

function hand_written_rule_test_cases(rng_ctor, ::Val{:builtins})
    _x = Ref(5.0) # data used in tests which aren't protected by GC.
    _dx = Ref(4.0)
    _a = Vector{Vector{Float64}}(undef, 3)
    _a[1] = [5.4, 4.23, -0.1, 2.1]

    x = randn(5)
    p = pointer(x)
    dx = randn(5)
    dp = pointer(dx)

    y = [1, 2, 3]
    q = pointer(y)
    dy = zero_tangent(y)
    dq = pointer(dy)

    cs, dcs = __pointers_to_pointers()
    (c_1, c_2, c, c_new_val) = cs
    (dc_1, dc_2, dc, dc_new_val) = dcs

    # Slightly wider range for builtins whose performance is known not to be great.
    _range = (lb=1e-3, ub=200.0)
    memory = Any[_x, _dx, _a, x, p, dx, dp, y, q, dy, dq, cs..., dcs...]

    test_cases = Any[

        # Core.Intrinsics:
        (false, :stability, nothing, IntrinsicsWrappers.abs_float, 5.0),
        (false, :stability, nothing, IntrinsicsWrappers.abs_float, 5.0f0),
        (false, :stability, nothing, IntrinsicsWrappers.add_float, 4.0, 5.0),
        (false, :stability, nothing, IntrinsicsWrappers.add_float, 4.0f0, 5.0f0),
        (false, :stability, nothing, IntrinsicsWrappers.add_float_fast, 4.0, 5.0),
        (false, :stability, nothing, IntrinsicsWrappers.add_float_fast, 4.0f0, 5.0f0),
        (false, :stability, nothing, IntrinsicsWrappers.add_int, 1, 2),
        (false, :stability, nothing, IntrinsicsWrappers.and_int, 2, 3),
        (
            false,
            :stability,
            nothing,
            IntrinsicsWrappers.ashr_int,
            123456,
            0x0000000000000020,
        ),
        # atomic_fence -- NEEDS IMPLEMENTING AND TESTING
        # atomic_pointermodify -- NEEDS IMPLEMENTING AND TESTING
        # atomic_pointerreplace -- NEEDS IMPLEMENTING AND TESTING
        (
            true,
            :stability,
            (skip_chunked=true,),
            IntrinsicsWrappers.atomic_pointerref,
            CoDual(p, dp),
            :monotonic,
        ),
        (
            true,
            :stability,
            # Reverse-only: raw atomic pointer-element loads lack coherent forward storage.
            (mode=ReverseMode,),
            IntrinsicsWrappers.atomic_pointerref,
            CoDual(pointer(c), pointer(dc)),
            :monotonic,
        ),
        (
            true,
            :stability,
            (skip_chunked=true,),
            IntrinsicsWrappers.atomic_pointerref,
            CoDual(q, dq),
            :monotonic,
        ),
        # Load-only ordering: the pullback's tangent store must not reuse it.
        (
            true,
            :stability,
            (skip_chunked=true,),
            IntrinsicsWrappers.atomic_pointerref,
            CoDual(p, dp),
            :acquire,
        ),
        (
            true,
            :stability,
            (skip_chunked=true,),
            IntrinsicsWrappers.atomic_pointerset,
            CoDual(p, dp),
            1.0,
            :monotonic,
        ),
        # Store-only ordering: the rule's save/restore loads must not reuse it.
        (
            true,
            :stability,
            (skip_chunked=true,),
            IntrinsicsWrappers.atomic_pointerset,
            CoDual(p, dp),
            1.0,
            :release,
        ),
        (
            true,
            :stability,
            (skip_chunked=true,),
            IntrinsicsWrappers.atomic_pointerset,
            CoDual(pointer(c), pointer(dc)),
            CoDual(pointer(c_new_val), pointer(dc_new_val)),
            :monotonic,
        ),
        # atomic_pointerswap -- NEEDS IMPLEMENTING AND TESTING
        (false, :stability, nothing, IntrinsicsWrappers.bitcast, Int64, 5.0),
        (false, :stability, nothing, IntrinsicsWrappers.bswap_int, 5),
        (false, :stability, nothing, IntrinsicsWrappers.ceil_llvm, 4.1),
        (
            true,
            :stability,
            nothing,
            IntrinsicsWrappers.__cglobal,
            Val{:jl_uv_stdout}(),
            Ptr{Cvoid},
        ),
        (false, :stability, nothing, IntrinsicsWrappers.checked_sadd_int, 5, 4),
        (false, :stability, nothing, IntrinsicsWrappers.checked_sdiv_int, 5, 4),
        (false, :stability, nothing, IntrinsicsWrappers.checked_smul_int, 5, 4),
        (false, :stability, nothing, IntrinsicsWrappers.checked_srem_int, 5, 4),
        (false, :stability, nothing, IntrinsicsWrappers.checked_ssub_int, 5, 4),
        (false, :stability, nothing, IntrinsicsWrappers.checked_uadd_int, 5, 4),
        (false, :stability, nothing, IntrinsicsWrappers.checked_udiv_int, 5, 4),
        (false, :stability, nothing, IntrinsicsWrappers.checked_umul_int, 5, 4),
        (false, :stability, nothing, IntrinsicsWrappers.checked_urem_int, 5, 4),
        (false, :stability, nothing, IntrinsicsWrappers.checked_usub_int, 5, 4),
        (false, :stability, nothing, IntrinsicsWrappers.copysign_float, 5.0, 4.0),
        (false, :stability, nothing, IntrinsicsWrappers.copysign_float, 5.0, -3.0),
        (false, :stability, nothing, IntrinsicsWrappers.copysign_float, -5.0, 4.0),
        (false, :stability, nothing, IntrinsicsWrappers.copysign_float, -5.0, -3.0),
        (false, :stability, nothing, IntrinsicsWrappers.copysign_float, 5.0f0, 4.0f0),
        (false, :stability, nothing, IntrinsicsWrappers.copysign_float, 5.0f0, -3.0f0),
        (false, :stability, nothing, IntrinsicsWrappers.copysign_float, -5.0f0, 4.0f0),
        (false, :stability, nothing, IntrinsicsWrappers.copysign_float, -5.0f0, -3.0f0),
        (false, :stability, nothing, IntrinsicsWrappers.ctlz_int, 5),
        (false, :stability, nothing, IntrinsicsWrappers.ctpop_int, 5),
        (false, :stability, nothing, IntrinsicsWrappers.cttz_int, 5),
        (false, :stability, nothing, IntrinsicsWrappers.div_float, 5.0, 3.0),
        (false, :stability, nothing, IntrinsicsWrappers.div_float_fast, 5.0, 3.0),
        (false, :stability, nothing, IntrinsicsWrappers.div_float, 5.0f0, 3.0f0),
        (false, :stability, nothing, IntrinsicsWrappers.div_float_fast, 5.0f0, 3.0f0),
        (false, :stability, nothing, IntrinsicsWrappers.eq_float, 5.0, 4.0),
        (false, :stability, nothing, IntrinsicsWrappers.eq_float, 4.0, 4.0),
        (false, :stability, nothing, IntrinsicsWrappers.eq_float, 5.0f0, 4.0f0),
        (false, :stability, nothing, IntrinsicsWrappers.eq_float, 4.0f0, 4.0f0),
        (false, :stability, nothing, IntrinsicsWrappers.eq_float_fast, 5.0, 4.0),
        (false, :stability, nothing, IntrinsicsWrappers.eq_float_fast, 4.0, 4.0),
        (false, :stability, nothing, IntrinsicsWrappers.eq_float_fast, 5.0f0, 4.0f0),
        (false, :stability, nothing, IntrinsicsWrappers.eq_float_fast, 4.0f0, 4.0f0),
        (false, :stability, nothing, IntrinsicsWrappers.eq_int, 5, 4),
        (false, :stability, nothing, IntrinsicsWrappers.eq_int, 4, 4),
        (false, :stability, nothing, IntrinsicsWrappers.flipsign_int, 4, -3),
        (false, :stability, nothing, IntrinsicsWrappers.floor_llvm, 4.1),
        (false, :stability, nothing, IntrinsicsWrappers.fma_float, 5.0, 4.0, 3.0),
        (false, :stability, nothing, IntrinsicsWrappers.fma_float, 5.0f0, 4.0f0, 3.0f0),
        (false, :stability_and_allocs, nothing, IntrinsicsWrappers.fpext, Float64, 5.0f0),
        (false, :stability, nothing, IntrinsicsWrappers.fpiseq, 4.1, 4.0),
        (false, :stability, nothing, IntrinsicsWrappers.fpiseq, 4.0f1, 4.0f0),
        (false, :stability, nothing, IntrinsicsWrappers.fptosi, UInt32, 4.1),
        (false, :stability, nothing, IntrinsicsWrappers.fptoui, Int32, 4.1),
        (false, :stability, nothing, IntrinsicsWrappers.fptrunc, Float32, 5.0),
        (true, :stability, nothing, IntrinsicsWrappers.have_fma, Float64),
        (false, :stability, nothing, IntrinsicsWrappers.le_float, 4.1, 4.0),
        (false, :stability, nothing, IntrinsicsWrappers.le_float, 4.0f1, 4.0f0),
        (false, :stability, nothing, IntrinsicsWrappers.le_float_fast, 4.1, 4.0),
        (false, :stability, nothing, IntrinsicsWrappers.le_float_fast, 4.0f1, 4.0f0),
        # llvm_call -- NEEDS IMPLEMENTING AND TESTING
        (
            false,
            :stability,
            nothing,
            IntrinsicsWrappers.lshr_int,
            1308622848,
            0x0000000000000018,
        ),
        (false, :stability, nothing, IntrinsicsWrappers.lt_float, 4.1, 4.0),
        (false, :stability, nothing, IntrinsicsWrappers.lt_float, 4.0f1, 4.0f0),
        (false, :stability, nothing, IntrinsicsWrappers.lt_float_fast, 4.1, 4.0),
        (false, :stability, nothing, IntrinsicsWrappers.lt_float_fast, 4.0f1, 4.0f0),
        (false, :stability, nothing, IntrinsicsWrappers.mul_float, 5.0, 4.0),
        (false, :stability, nothing, IntrinsicsWrappers.mul_float, 5.0f0, 4.0f0),
        (false, :stability, nothing, IntrinsicsWrappers.mul_float_fast, 5.0, 4.0),
        (false, :stability, nothing, IntrinsicsWrappers.mul_float_fast, 5.0f0, 4.0f0),
        (false, :stability, nothing, IntrinsicsWrappers.mul_int, 5, 4),
        (false, :stability, nothing, IntrinsicsWrappers.muladd_float, 5.0, 4.0, 3.0),
        (false, :stability, nothing, IntrinsicsWrappers.muladd_float, 5.0f0, 4.0f0, 3.0f0),
        (false, :stability, nothing, IntrinsicsWrappers.ne_float, 5.0, 4.0),
        (false, :stability, nothing, IntrinsicsWrappers.ne_float, 5.0f0, 4.0f0),
        (false, :stability, nothing, IntrinsicsWrappers.ne_float_fast, 5.0, 4.0),
        (false, :stability, nothing, IntrinsicsWrappers.ne_float_fast, 5.0f0, 4.0f0),
        (false, :stability, nothing, IntrinsicsWrappers.ne_int, 5, 4),
        (false, :stability, nothing, IntrinsicsWrappers.ne_int, 5, 5),
        (false, :stability, nothing, IntrinsicsWrappers.neg_float, 5.0),
        (false, :stability, nothing, IntrinsicsWrappers.neg_float, 5.0f0),
        (false, :stability, nothing, IntrinsicsWrappers.neg_float_fast, 5.0),
        (false, :stability, nothing, IntrinsicsWrappers.neg_float_fast, 5.0f0),
        (false, :stability, nothing, IntrinsicsWrappers.neg_int, 5),
        (false, :stability, nothing, IntrinsicsWrappers.not_int, 5),
        (false, :stability, nothing, IntrinsicsWrappers.or_int, 5, 5),
        (
            true,
            :stability,
            (skip_chunked=true,),
            IntrinsicsWrappers.pointerref,
            CoDual(p, dp),
            2,
            1,
        ),
        (
            true,
            :stability,
            (skip_chunked=true,),
            IntrinsicsWrappers.pointerref,
            CoDual(q, dq),
            2,
            1,
        ),
        (
            true,
            :stability,
            (skip_chunked=true,),
            IntrinsicsWrappers.pointerset,
            CoDual(p, dp),
            5.0,
            2,
            1,
        ),
        (
            true,
            :stability,
            (skip_chunked=true,),
            IntrinsicsWrappers.pointerset,
            CoDual(q, dq),
            1,
            2,
            1,
        ),
        (
            true,
            :stability,
            (skip_chunked=true,),
            IntrinsicsWrappers.pointerset,
            CoDual(pointer(c), pointer(dc)),
            CoDual(pointer(c_new_val), pointer(dc_new_val)),
            1,
            1,
        ),
        # rem_float -- untested and unimplemented because seemingly unused on master
        # rem_float_fast -- untested and unimplemented because seemingly unused on master
        (false, :stability, nothing, IntrinsicsWrappers.rint_llvm, 5.0),
        (false, :stability, nothing, IntrinsicsWrappers.sdiv_int, 5, 4),
        (false, :stability, nothing, IntrinsicsWrappers.sext_int, Int64, Int32(1308622848)),
        (
            false,
            :stability,
            nothing,
            IntrinsicsWrappers.shl_int,
            1308622848,
            0xffffffffffffffe8,
        ),
        (false, :stability, nothing, IntrinsicsWrappers.sitofp, Float64, 0),
        (false, :stability, nothing, IntrinsicsWrappers.sle_int, 5, 4),
        (false, :stability, nothing, IntrinsicsWrappers.slt_int, 4, 5),
        (false, :stability, nothing, IntrinsicsWrappers.sqrt_llvm, 5.0),
        (false, :stability, nothing, IntrinsicsWrappers.sqrt_llvm, 5.0f0),
        (false, :stability, nothing, IntrinsicsWrappers.sqrt_llvm_fast, 5.0),
        (false, :stability, nothing, IntrinsicsWrappers.sqrt_llvm_fast, 5.0f0),
        (false, :stability, nothing, IntrinsicsWrappers.srem_int, 4, 1),
        (false, :stability, nothing, IntrinsicsWrappers.sub_float, 4.0, 1.0),
        (false, :stability, nothing, IntrinsicsWrappers.sub_float, 4.0f0, 1.0f0),
        (false, :stability, nothing, IntrinsicsWrappers.sub_float_fast, 4.0, 1.0),
        (false, :stability, nothing, IntrinsicsWrappers.sub_float_fast, 4.0f0, 1.0f0),
        (false, :stability, nothing, IntrinsicsWrappers.sub_int, 4, 1),
        (false, :stability, nothing, IntrinsicsWrappers.trunc_int, UInt8, 78),
        (false, :stability, nothing, IntrinsicsWrappers.trunc_llvm, 5.1),
        (false, :stability, nothing, IntrinsicsWrappers.udiv_int, 5, 4),
        (false, :stability, nothing, IntrinsicsWrappers.uitofp, Float16, 4),
        (false, :stability, nothing, IntrinsicsWrappers.ule_int, 5, 4),
        (false, :stability, nothing, IntrinsicsWrappers.ult_int, 5, 4),
        (false, :stability, nothing, IntrinsicsWrappers.urem_int, 5, 4),
        (false, :stability, nothing, IntrinsicsWrappers.xor_int, 5, 4),
        (false, :stability, nothing, IntrinsicsWrappers.zext_int, Int64, 0xffffffff),

        # Non-intrinsic built-ins:
        # Core._abstracttype -- NEEDS IMPLEMENTING AND TESTING
        (false, :none, nothing, __vec_to_tuple, [1.0]),
        (false, :none, nothing, __vec_to_tuple, Any[1.0]),
        (false, :none, nothing, __vec_to_tuple, Any[[1.0]]),
        (false, :none, nothing, __vec_to_tuple, [1]),
        # Core._apply_pure -- NEEDS IMPLEMENTING AND TESTING
        # Core._call_in_world -- NEEDS IMPLEMENTING AND TESTING
        # Core._call_in_world_total -- NEEDS IMPLEMENTING AND TESTING
        # Core._call_latest -- NEEDS IMPLEMENTING AND TESTING
        # Core._compute_sparams -- CONSIDER TESTING
        # Core._equiv_typedef -- NEEDS IMPLEMENTING AND TESTING
        # Core._expr -- NEEDS IMPLEMENTING AND TESTING
        # Core._primitivetype -- NEEDS IMPLEMENTING AND TESTING
        # Core._setsuper! -- NEEDS IMPLEMENTING AND TESTING
        # Core._structtype -- NEEDS IMPLEMENTING AND TESTING
        (false, :none, _range, Core._svec_ref, svec(5, 4), 2),
        (false, :none, _range, Core._svec_ref, svec(5, 4.0), 2),
        (false, :none, _range, Core._svec_ref, svec(5, randn(rng_ctor(1234), 2, 3)), 2),
        (false, :none, (lb=1e-3, ub=500.0), Core.svec, 5, 4.0, randn(rng_ctor(1234), 2, 3)),
        # check svec with no arguments
        (false, :none, _range, Core.svec),
        # check svec with an argument that has both fdata and rdata
        (
            false,
            :none,
            (lb=1e-3, ub=500.0),
            Core.svec,
            (5, 4.0, randn(rng_ctor(1234), 2, 3)),
        ),
        # Core._typebody! -- NEEDS IMPLEMENTING AND TESTING
        (false, :stability, nothing, <:, Float64, Int),
        (false, :stability, nothing, <:, Any, Float64),
        (false, :stability, nothing, <:, Float64, Any),
        (false, :stability, nothing, ===, 5.0, 4.0),
        (false, :stability, nothing, ===, 5.0, randn(5)),
        (false, :stability, nothing, ===, randn(5), randn(3)),
        (false, :stability, nothing, ===, 5.0, 5.0),
        (true, :stability, nothing, Core._typevar, :T, Union{}, Any),
        (false, :none, _range, Core.apply_type, Vector, Float64),
        (false, :none, _range, Core.apply_type, Array, Float64, 2),
        (false, :none, (lb=1e-3, ub=100), compilerbarrier, :type, 5.0),
        # Core.const_arrayref -- NEEDS IMPLEMENTING AND TESTING
        # Core.donotdelete -- NEEDS IMPLEMENTING AND TESTING
        # Core.finalizer -- NEEDS IMPLEMENTING AND TESTING
        # Core.get_binding_type -- NEEDS IMPLEMENTING AND TESTING
        (false, :none, nothing, Core.ifelse, true, randn(5), 1),
        (false, :none, nothing, Core.ifelse, false, randn(5), 2),
        (false, :stability, nothing, Core.ifelse, true, 5, 4),
        (false, :stability, nothing, Core.ifelse, false, true, false),
        (false, :stability, nothing, Core.ifelse, false, 1.0, 2.0),
        (false, :stability, nothing, Core.ifelse, true, 1.0, 2.0),
        (false, :stability, nothing, Core.ifelse, false, randn(5), randn(3)),
        (false, :stability, nothing, Core.ifelse, true, randn(5), randn(3)),
        # Core.set_binding_type! -- NEEDS IMPLEMENTING AND TESTING
        (false, :stability, nothing, Core.sizeof, Float64),
        (false, :stability, nothing, Core.sizeof, randn(5)),
        (false, :stability, nothing, applicable, sin, Float64),
        (false, :stability, nothing, applicable, sin, Type),
        (false, :stability, nothing, applicable, +, Type, Float64),
        (false, :stability, nothing, applicable, +, Float64, Float64),
        (false, :stability, (lb=1e-3, ub=20.0), fieldtype, StructFoo, :a),
        (false, :stability, (lb=1e-3, ub=20.0), fieldtype, StructFoo, :b),
        (false, :stability, (lb=1e-3, ub=20.0), fieldtype, MutableFoo, :a),
        (false, :stability, (lb=1e-3, ub=20.0), fieldtype, MutableFoo, :b),
        # These primals are tiny builtins, so keep some ratio headroom for timing noise.
        (true, :none, (lb=1e-3, ub=350), getfield, StructFoo(5.0), :a),
        (false, :none, (lb=1e-3, ub=350), getfield, StructFoo(5.0, randn(5)), :a),
        (false, :none, (lb=1e-3, ub=350), getfield, StructFoo(5.0, randn(5)), :b),
        (false, :none, nothing, getfield, Pair(1.0, (Float64, Int)), :second),
        # Integer field lookup still merits a slightly wider bound than symbol lookup.
        (true, :none, (lb=1e-3, ub=500), getfield, StructFoo(5.0), 1),
        (false, :none, (lb=1e-3, ub=500), getfield, StructFoo(5.0, randn(5)), 1),
        (false, :none, (lb=1e-3, ub=500), getfield, StructFoo(5.0, randn(5)), 2),
        (true, :none, _range, getfield, MutableFoo(5.0), :a),
        (false, :none, _range, getfield, MutableFoo(5.0, randn(5)), :b),
        (true, :none, nothing, getfield, Base.Event(), :set, :acquire),
        (false, :stability_and_allocs, nothing, getfield, UnitRange{Int}(5:9), :start),
        (false, :stability_and_allocs, nothing, getfield, UnitRange{Int}(5:9), :stop),
        (false, :stability_and_allocs, nothing, getfield, (5.0,), 1),
        (false, :stability_and_allocs, nothing, getfield, (5.0, 4.0), 1),
        (false, :stability_and_allocs, nothing, getfield, (5.0,), 1, false),
        (false, :stability_and_allocs, nothing, getfield, (5.0, 4.0), 1, false),
        (false, :stability_and_allocs, nothing, getfield, (1,), 1, false),
        (false, :stability_and_allocs, nothing, getfield, (1, 2), 1),
        (false, :stability_and_allocs, nothing, getfield, (a=5, b=4), 1),
        (false, :stability_and_allocs, nothing, getfield, (a=5, b=4), 2),
        # getfield on Tuple{Type{T},...} with integer index: the primal is trivial but the
        # rule triggers type-system dispatch, making the ratio large. Loose bounds are intentional.
        (false, :none, (lb=1e-3, ub=200), getfield, (Float64, Float64), 1),
        (false, :none, (lb=1e-3, ub=250), getfield, (Float64, Float64), 2, false),
        (false, :none, _range, getfield, (a=5.0, b=4), 1),
        (false, :none, _range, getfield, (a=5.0, b=4), 2),
        (false, :none, _range, getfield, UInt8, :name),
        (false, :none, _range, getfield, UInt8, :super),
        (true, :none, _range, getfield, UInt8, :layout),
        (false, :none, _range, getfield, UInt8, :hash),
        (false, :none, _range, getfield, UInt8, :flags),
        # getglobal requires compositional testing, because you can't deepcopy a module
        # invoke -- NEEDS IMPLEMENTING AND TESTING
        (false, :stability, nothing, isa, 5.0, Float64),
        (false, :stability, nothing, isa, 1, Float64),
        (false, :stability, nothing, isdefined, MutableFoo(5.0, randn(5)), :sim),
        (false, :stability, nothing, isdefined, MutableFoo(5.0, randn(5)), :a),
        # modifyfield! -- NEEDS IMPLEMENTING AND TESTING
        (false, :stability, nothing, nfields, MutableFoo),
        (false, :stability, nothing, nfields, StructFoo),
        # replacefield! -- NEEDS IMPLEMENTING AND TESTING
        (false, :none, _range, setfield!, MutableFoo(5.0, randn(5)), :a, 4.0),
        (false, :none, nothing, setfield!, MutableFoo(5.0, randn(5)), :b, randn(5)),
        (false, :none, _range, setfield!, MutableFoo(5.0, randn(5)), 1, 4.0),
        (false, :none, _range, setfield!, MutableFoo(5.0, randn(5)), 2, randn(5)),
        (false, :none, _range, setfield!, NonDifferentiableFoo(5, false), 1, 4),
        (false, :none, _range, setfield!, NonDifferentiableFoo(5, true), 2, false),
        (false, :none, _range, setfield!, Ref(5.0), :x, 4.0),
        (false, :none, _range, setfield!, Ref(5.0), 1, 4.0),
        (false, :none, _range, getfield, Ref(5.0), :x),
        (false, :none, _range, getfield, Ref(5.0), :x, false),
        (false, :none, _range, getfield, Ref(1.0 + 2.0im), :x),
        # swapfield! -- NEEDS IMPLEMENTING AND TESTING
        (false, :stability_and_allocs, nothing, tuple, 5.0, 4.0),
        (false, :stability_and_allocs, nothing, tuple, randn(5), 5.0),
        (false, :stability_and_allocs, nothing, tuple, randn(5), randn(4)),
        (false, :stability_and_allocs, nothing, tuple, 5.0, randn(1)),
        (false, :stability_and_allocs, nothing, tuple),
        (false, :stability_and_allocs, nothing, tuple, 1),
        (false, :stability_and_allocs, nothing, tuple, 1, 5),
        (false, :stability_and_allocs, nothing, tuple, 1.0, (5,)),
        (false, :stability, nothing, typeassert, 5.0, Float64),
        (false, :stability, nothing, typeassert, randn(5), Vector{Float64}),
        (false, :stability, nothing, typeof, 5.0),
        (false, :stability, nothing, typeof, randn(5)),
        (true, :stability, (skip_chunked=true,), unsafe_wrap, Array, CoDual(p, dp), 1),
        (
            true,
            :stability,
            (skip_chunked=true,),
            unsafe_wrap,
            Vector{Float64},
            CoDual(p, dp),
            1,
        ),
        (true, :stability, (skip_chunked=true,), unsafe_wrap, Array, CoDual(q, dq), 3),
    ]

    if VERSION > v"1.12-"
        fs = [
            IntrinsicsWrappers.min_float,
            IntrinsicsWrappers.min_float_fast,
            IntrinsicsWrappers.max_float,
            IntrinsicsWrappers.max_float_fast,
        ]
        for P in [Float32, Float64], f in fs
            push!(test_cases, (false, :stability_and_allocs, nothing, f, P(5.0), P(4.0)))
            push!(test_cases, (false, :stability_and_allocs, nothing, f, P(2.0), P(3.1)))
        end
    end

    # Ready-made slots for what `Ptr` seeding cannot express: no partials, the uninit_*
    # placeholder lane at the primal's own address, and addressable lanes at width 2.
    xv, wide = [1.0], zeros(4)
    nodual = Lifted{Ptr{Float64},1}(pointer(xv), NoDual())
    placeholder = Lifted{Ptr{Float64},1}(pointer(xv), (pointer(xv),))
    wide_slot = Lifted{Ptr{Float64},2}(pointer(xv), (pointer(wide), pointer(wide) + 8))
    msg = "no partials storage"
    for (opts, f, args...) in (
        ((throws=(; err=ArgumentError),), IntrinsicsWrappers.bitcast, Float64, 5),
        (
            (throws=(; err=ArgumentError, msg), chunk_size=1),
            IntrinsicsWrappers.pointerref,
            nodual,
            1,
            1,
        ),
        (
            (throws=(; err=ArgumentError, msg), chunk_size=1),
            IntrinsicsWrappers.atomic_pointerset,
            placeholder,
            2.0,
            :monotonic,
        ),
        (
            (throws=(; err=ArgumentError, msg="chunk width 2"), chunk_size=2),
            unsafe_wrap,
            Array,
            wide_slot,
            1,
        ),
    )
        push!(test_cases, (false, :none, (; mode=ForwardMode, opts...), f, args...))
    end
    append!(memory, (xv, wide))
    return test_cases, memory
end

function derived_rule_test_cases(rng_ctor, ::Val{:builtins})
    cs, dcs = __pointers_to_pointers()
    (c_1, c_2, c, c_new_val) = cs
    (dc_1, dc_2, dc, dc_new_val) = dcs

    function f_pointerset(x)
        c_1 = Ref(x)
        c_2 = Ref(x * 2.0)
        p = Ref(Base.unsafe_convert(Ptr{Float64}, c_1))
        GC.@preserve c_1 c_2 p begin
            pointerset(
                Base.unsafe_convert(Ptr{Ptr{Float64}}, p),
                Base.unsafe_convert(Ptr{Float64}, c_2),
                1,
                1,
            )
            unsafe_load(p[])
        end
    end

    function f_atomic_pointerset(x)
        c_1 = Ref(x)
        c_2 = Ref(x * 2.0)
        p = Ref(Base.unsafe_convert(Ptr{Float64}, c_1))
        GC.@preserve c_1 c_2 p begin
            Core.Intrinsics.atomic_pointerset(
                Base.unsafe_convert(Ptr{Ptr{Float64}}, p),
                Base.unsafe_convert(Ptr{Float64}, c_2),
                :monotonic,
            )
            unsafe_load(p[])
        end
    end

    write_real!(r, q) = (r[1]=real(q[1]); nothing)

    # Interface-only: the result steps with the bit pattern, invalidating FD.
    function narrow_through_cvoid(b::Vector{Float64}, x::Float64)
        return GC.@preserve b x * Float64(unsafe_load(Ptr{UInt8}(Ptr{Cvoid}(pointer(b)))))
    end
    function shift_through_cvoid(b::Vector{Float64}, x::Float64)
        return GC.@preserve b x * unsafe_load(Ptr{Float64}(Ptr{Cvoid}(pointer(b)) + 8))
    end

    @noinline pointer_tuple(v) = (Ptr{Cvoid}(pointer(v)), 3v[1])
    @noinline pointer_readref(r) = r[]
    function pointer_aggregate_roundtrip(v)
        return GC.@preserve v begin
            p, s = pointer_readref(Ref(pointer_tuple(v)))
            unsafe_load(Ptr{eltype(v)}(p)) + s
        end
    end

    test_cases = Any[
        (
            false,
            :none,
            nothing,
            x -> length(unsafe_wrap(Array, Ptr{Float64}(0), 0)) + 3x[1] + x[2],
            [2.0, 5.0],
        ),
        (false, :none, (chunk_size=1,), pointer_aggregate_roundtrip, [1.0, 2.0]),
        (true, :none, nothing, narrow_through_cvoid, [1.0, 2.0], 2.0),
        (false, :none, (skip_chunked=true,), shift_through_cvoid, [1.0, 2.0], 2.0),
        (false, :none, nothing, _apply_iterate_equivalent, Base.iterate, *, 5.0, 4.0),
        (false, :none, nothing, _apply_iterate_equivalent, Base.iterate, *, (5.0, 4.0)),
        (false, :none, nothing, _apply_iterate_equivalent, Base.iterate, *, [5.0, 4.0]),
        (false, :none, nothing, _apply_iterate_equivalent, Base.iterate, *, [5.0], (4.0,)),
        (false, :none, nothing, _apply_iterate_equivalent, Base.iterate, *, 3, (4.0,)),
        (
            # 33 arguments is the critical length at which splatting gives up on inferring,
            # and backs off to `Core._apply_iterate`. It's important to check this in order
            # to verify that we don't wind up in an infinite recursion.
            false,
            :none,
            nothing,
            _apply_iterate_equivalent,
            Base.iterate,
            +,
            randn(33),
        ),
        (
            # Check that Core._apply_iterate gets lifted to _apply_iterate_equivalent.
            false,
            :none,
            nothing,
            x -> +(x...),
            randn(33),
        ),
        # Splatted groups whose element types promote must reach the callee unconverted.
        (false, :none, nothing, (r, q) -> write_real!(r..., q...), [[0.0]], [[2.0 + 0im]]),
        (false, :none, nothing, (n, x) -> tuple(n..., x...), [1], [2.0]),
        (false, :none, nothing, (x,) -> +(Irrational[π]..., x...), [2.0]),
        (
            false,
            :none,
            (mode=ReverseMode,),
            (function (x)
                rx = Ref(x)
                return pointerref(bitcast(Ptr{Float64}, pointer_from_objref(rx)), 1, 1)
            end),
            5.0,
        ),
        (
            false,
            :none,
            (mode=ReverseMode,),
            x -> unsafe_load(bitcast(Ptr{Float64}, pointer_from_objref(Ref(x)))),
            5.0,
        ),
        (
            false,
            :none,
            (skip_chunked=true,),
            (v, x) -> (pointerset(pointer(x), v, 2, 1); x),
            3.0,
            randn(5),
        ),
        (
            false,
            :none,
            (skip_chunked=true,),
            x -> unsafe_load(Base.unsafe_convert(Ptr{Float64}, x)),
            randn(5),
        ),
        (
            false,
            :none,
            nothing,
            x -> (pointerset(pointer(x), UInt8(3), 2, 1); x),
            rand(UInt8, 5),
        ),
        # Reverse-only: forward tests cannot compare `Ptr` outputs, and refuse a `Ref`'s address.
        (
            true,
            :none,
            (mode=ReverseMode,),
            (x, v) ->
                unsafe_wrap(Array, pointerset(pointer(x), pointer(v), 1, 1), length(x)),
            CoDual(c, dc),
            CoDual(c_new_val, dc_new_val),
        ),
        (
            true,
            :none,
            (mode=ReverseMode,),
            (x, v) -> unsafe_wrap(
                Array,
                Core.Intrinsics.atomic_pointerset(pointer(x), pointer(v), :monotonic),
                length(x),
            ),
            CoDual(c, dc),
            CoDual(c_new_val, dc_new_val),
        ),
        (true, :none, (mode=ReverseMode,), f_pointerset, CoDual(3.0, 1.0)),
        (true, :none, (mode=ReverseMode,), f_atomic_pointerset, CoDual(3.0, 1.0)),
        (false, :none, nothing, getindex, randn(5), [1, 1]),
        (false, :none, nothing, getindex, randn(5), [1, 2, 2]),
        (false, :none, nothing, setindex!, randn(5), [4.0, 5.0], [1, 1]),
        (false, :none, nothing, setindex!, randn(5), [4.0, 5.0, 6.0], [1, 2, 2]),
        (
            false,
            :none,
            (throws=(; err=ArgumentError, msg="unknown provenance"), mode=ForwardMode),
            x -> (
                b=[1, 2];
                w=GC.@preserve b unsafe_wrap(Array, Ptr{Int}(UInt(pointer(b))), 2)[1];
                x[1] * w + x[2]
            ),
            [2.0, 5.0],
        ),
        # Width 1: wider element-wise pointers have null lanes, so the load refuses first.
        (
            false,
            :none,
            (
                throws=(; err=ArgumentError, msg="must span whole elements"),
                mode=ForwardMode,
                chunk_size=1,
            ),
            x -> (GC.@preserve x unsafe_load(Ptr{Float64}(pointer(x) + 8))),
            [(1.0, 2), (3.0, 4)],
        ),
        # Store `b[1]`, inferred `Any`: storing a `Float64` through `Ptr{Any}` segfaults.
        (
            false,
            :none,
            (
                throws=(;
                    err=ArgumentError, msg="does not address partials of its element type"
                ),
                mode=ForwardMode,
            ),
            x -> (
                v=Any[1.0];
                b=Any[x];
                GC.@preserve v unsafe_store!(pointer(v), b[1]);
                v[1]::Float64
            ),
            3.0,
        ),
    ]
    return test_cases, Any[]
end
