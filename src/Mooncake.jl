module Mooncake

const CC = Core.Compiler

using ADTypes, ExprTools, LinearAlgebra, MistyClosures, PrecompileTools, Random

# There are many clashing names, so we will always qualify uses of names from CRC.
import ChainRulesCore as CRC

using Base:
    IEEEFloat,
    ReshapedArray,
    unsafe_convert,
    unsafe_pointer_to_objref,
    pointer_from_objref,
    arrayref,
    arrayset,
    TwicePrecision,
    twiceprecision
using Base.Iterators: product
using Base.Meta: isexpr
using Core:
    Intrinsics,
    bitcast,
    SimpleVector,
    svec,
    ReturnNode,
    GotoNode,
    GotoIfNot,
    PhiNode,
    PiNode,
    PhiCNode,
    UpsilonNode,
    SSAValue,
    Argument,
    OpaqueClosure,
    compilerbarrier
using Core.Compiler: IRCode, NewInstruction
using Core.Intrinsics: pointerref, pointerset
# `BlasFloat` is `Union{Float32,Float64,ComplexF32,ComplexF64}`.
using LinearAlgebra.BLAS: @blasfunc, BlasInt, trsm!, BlasFloat
using LinearAlgebra.LAPACK: getrf!, getrs!, getri!, trtrs!, potrf!, potrs!
using DispatchDoctor: @stable, @unstable, DispatchDoctor

@static if isdefined(Core, :BFloat16)
    const HalfFloat = Union{Float16,Core.BFloat16}
    # Complex BFloat16 is listed but unsupported: its tangent is a structural Tangent.
    const HalfFloatOrComplex = Union{HalfFloat,ComplexF16,Complex{Core.BFloat16}}
else
    const HalfFloat = Float16
    const HalfFloatOrComplex = Union{HalfFloat,ComplexF16}
end
# BFloat16s.jl supplies BFloat16 arithmetic; methods using it are in `MooncakeBFloat16sExt`.
const IEEEOrBFloat = Union{IEEEFloat,HalfFloat}

# MooncakeBFloat16sExt extends this for BFloat16s.jl's distinct BFloat16, which core cannot name.
_is_ieee_or_bfloat(::Type) = false
_is_ieee_or_bfloat(::Type{<:IEEEOrBFloat}) = true

const FloatOrComplex = Union{IEEEFloat,Complex{<:IEEEFloat}}

DispatchDoctor.register_macro!(
    Symbol("@foldable"), DispatchDoctor.IncompatibleMacro, @__MODULE__
)
DispatchDoctor.register_macro!(
    Symbol("@mooncake_overlay"), DispatchDoctor.IncompatibleMacro, @__MODULE__
)

# Needs to be defined before various other things.
function _foreigncall_ end

"""
    frule!!(f::Lifted, x::Lifted...)

Performs AD in forward mode, possibly modifying the inputs, and returns a `Lifted`.
"""
function frule!! end

"""
    _fcache_derivative_chunked!!(
        cache, ::Val{N}, x_dx::Tuple...; friendly_tangents=false
    )

Internal batched forward-mode interface used by chunked `value_and_derivative!!` and the
forward-mode gradient cache. Conceptually:
- `value_and_derivative!!` calls `_fcache_derivative_chunked!!` when the
  user provides chunk tangents.
- `value_and_gradient!!` seeds standard-basis chunk tangents internally, then repeatedly
  calls `_fcache_derivative_chunked!!` and accumulates the lane
  contributions into gradient buffers.

The generic implementation evaluates one lane at a time via `frule!!` (aka ir-based
forward) / derived forward rules.
"""
function _fcache_derivative_chunked!! end

"""
    build_primitive_frule(sig::Type{<:Tuple})

Construct an frule for signature `sig`. For this function to be called in `build_frule`, you
must also ensure that a method of `_is_primitive(context_type, ForwardMode, sig)` exists,
preferably by using the [@is_primitive](@ref) macro.
The callable returned by this must obey the frule interface, but there are no restrictions
on the type of callable itself. For example, you might return a callable `struct`. By
default, this function returns `frule!!` so, most of the time, you should just implement a
method of `frule!!`.

Mooncake's AD transform constructs primitive forward rules via this builder. However,
manual primitive call sites still exist in hand-written rules, tests, and docs, so direct
methods of `frule!!` may still be needed even when `build_primitive_frule` is defined.
Accordingly, when adding a new rule, it is still usually preferable to define `frule!!`
directly and only overload `build_primitive_frule` when you specifically need
construction-time work.

See also [`build_primitive_rrule`](@ref) for the reverse-mode analogue of this function.

# Extended Help

The purpose of this function is to permit computation at rule construction time, which can
be re-used at runtime. For example, you might wish to derive some information from `sig`
which you use at runtime (e.g. the fdata type of one of the arguments). While constant
propagation will often optimise this kind of computation away, it will sometimes fail to do
so in hard-to-predict circumstances. Consequently, if you need certain computations not to
happen at runtime in order to guarantee good performance, you might wish to e.g. emit a
callable `struct` with type parameters which are the result of this computation. In this
context, the motivation for using this function is the same as that of using staged
programming (e.g. via `@generated` functions) more generally.
"""
build_primitive_frule(@nospecialize(sig::Type)) = frule!!

"""
    rrule!!(f::CoDual, x::CoDual...)

Performs the forwards-pass of AD. The `tangent` field of `f` and each `x` should contain the
forwards tangent data (fdata) associated to each corresponding `primal` field.

Returns a 2-tuple.
The first element, `y`, is a `CoDual` whose `primal` field is the value associated to
running `f.primal(map(x -> x.primal, x)...)`, and whose `tangent` field is its associated
`fdata`.
The second element contains the pullback, which runs the reverse-pass. It maps from
the rdata associated to `y` to the rdata associated to `f` and each `x`.

```jldoctest
using Mooncake: zero_fcodual, CoDual, NoFData, rrule!!
y, pb!! = rrule!!(zero_fcodual(sin), CoDual(5.0, NoFData()))
pb!!(1.0)

# output

(NoRData(), 0.28366218546322625)
```
"""
function rrule!! end

"""
    build_primitive_rrule(sig::Type{<:Tuple})

Construct an rrule for signature `sig`. For this function to be called in `build_rrule`, you
must also ensure that a method of `_is_primitive(context_type, ReverseMode, sig)` exists,
preferably by using the [@is_primitive](@ref) macro.
The callable returned by this must obey the rrule interface, but there are no restrictions
on the type of callable itself. For example, you might return a callable `struct`. By
default, this function returns `rrule!!` so, most of the time, you should just implement a
method of `rrule!!`.

Mooncake's AD transform constructs primitive reverse rules via this builder. However,
manual primitive call sites still exist in hand-written rules, tests, and docs, so direct
methods of `rrule!!` may still be needed even when `build_primitive_rrule` is defined.
Accordingly, when adding a new rule, it is still usually preferable to define `rrule!!`
directly and only overload `build_primitive_rrule` when you specifically need
construction-time work.

# Extended Help

The purpose of this function is to permit computation at rule construction time, which can
be re-used at runtime. For example, you might wish to derive some information from `sig`
which you use at runtime (e.g. the fdata type of one of the arguments). While constant
propagation will often optimise this kind of computation away, it will sometimes fail to do
so in hard-to-predict circumstances. Consequently, if you need certain computations not to
happen at runtime in order to guarantee good performance, you might wish to e.g. emit a
callable `struct` with type parameters which are the result of this computation. In this
context, the motivation for using this function is the same as that of using staged
programming (e.g. via `@generated` functions) more generally.
"""
build_primitive_rrule(@nospecialize(sig::Type)) = rrule!!

#! format: off
@stable default_mode = "disable" default_union_limit = 2 begin
include("utils.jl")
include(joinpath("tangents", "tangents.jl"))
include(joinpath("tangents", "dual.jl"))
include(joinpath("tangents", "fwds_rvs_data.jl"))
include(joinpath("tangents", "codual.jl"))
include(joinpath("nfwd", "Nfwd.jl"))
using .Nfwd:
    NDual, NDualArray, PartialsBlock, NDualRef, tangent_view, _scalar_ndual,
    _nfwd_dual_partial
@static if VERSION >= v"1.11-rc4"
    using .Nfwd: NDualMemoryRef
end
include(joinpath("tangents", "lifted.jl"))
include("debug_mode.jl")
include("stack.jl")

@unstable begin
include(joinpath("interpreter", "contexts.jl"))
include(joinpath("interpreter", "abstract_interpretation.jl"))
# JuliaLang/julia#56201 fixes the compiler bug from Julia 1.13 onwards.
@static if VERSION < v"1.13-"
    include(joinpath("interpreter", "patch_for_319.jl"))
end
include(joinpath("interpreter", "ir_utils.jl"))
include(joinpath("interpreter", "ir_normalisation.jl"))
include(joinpath("interpreter", "zero_like_rdata.jl"))
include(joinpath("interpreter", "forward_mode.jl"))
include(joinpath("interpreter", "reverse_mode.jl"))
end

include("tools_for_rules.jl")
@unstable include("test_utils.jl")
@unstable include("test_resources.jl")
include("interface.jl")

include(joinpath("rules", "avoiding_non_differentiable_code.jl"))
include(joinpath("rules", "blas.jl"))
include(joinpath("rules", "builtins.jl"))
include(joinpath("rules", "complex.jl"))
include(joinpath("rules", "dispatch_doctor.jl"))
include(joinpath("rules", "fastmath.jl"))
include(joinpath("rules", "foreigncall.jl"))
include(joinpath("rules", "iddict.jl"))
include(joinpath("rules", "lapack.jl"))
include(joinpath("rules", "linear_algebra.jl"))
include(joinpath("rules", "low_level_maths.jl"))
include(joinpath("rules", "misc.jl"))
include(joinpath("rules", "misty_closures.jl"))
include(joinpath("rules", "new.jl"))
include(joinpath("rules", "random.jl"))
include(joinpath("rules", "tasks.jl"))
include(joinpath("rules", "twice_precision.jl"))
include(joinpath("rules", "bfloat16.jl"))
@static if VERSION >= v"1.11-rc4"
    include(joinpath("rules", "memory.jl"))
else
    include(joinpath("rules", "array_legacy.jl"))
end
@static if VERSION >= v"1.11-"
    include(joinpath("rules", "scopedvalues.jl"))
end

include(joinpath("rules", "threads.jl"))
include(joinpath("rules", "performance_patches.jl"))
include(joinpath("rules", "rules_via_nfwd.jl"))
include(joinpath("rules", "high_order_derivative_patches.jl"))

include("config.jl")
include("developer_tools.jl")
@unstable include("skill_utils.jl")

# Public, not exported
include("public.jl")

end
#! format: on

@public Config, value_and_pullback!!, prepare_pullback_cache
@public Dual
@public Lifted

# Public, exported
export prepare_gradient_cache, value_and_gradient!!     # reverse
export prepare_derivative_cache, value_and_derivative!! # forward
export value_and_jacobian!!
export prepare_hvp_cache, value_and_hvp!!
export prepare_hessian_cache, value_gradient_and_hessian!!

include("precompile.jl")

end
