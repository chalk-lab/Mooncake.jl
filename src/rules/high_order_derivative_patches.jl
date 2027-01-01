# Without this, zeroing the `@zero_derivative` return value below duals every cached rule.
tangent_type(::Type{<:MooncakeInterpreter}) = NoTangent

@zero_derivative MinimalCtx Tuple{typeof(get_interpreter),Type{<:Mode}}
@zero_derivative MinimalCtx Tuple{typeof(get_interpreter),Type{<:Mode},UInt}
@zero_derivative MinimalCtx Tuple{
    typeof(build_rrule_checks),MooncakeInterpreter,Any,Bool,Bool,Bool
}
@zero_derivative MinimalCtx Tuple{typeof(is_primitive),Type,Type{<:Mode},Any,UInt}
# Input checks of `value_and_gradient!!(::Cache, ...)`. Forward mode cannot differentiate
# them: `_is_possibly_aliased` takes `pointer_from_objref` of arrays.
@zero_derivative MinimalCtx Tuple{typeof(_check_fits_cache),Cache,Tuple}
@zero_derivative MinimalCtx Tuple{typeof(_is_reusable_tangent),Tuple,Tuple,Bool}

@is_primitive MinimalCtx Tuple{
    typeof(build_derived_rrule),MooncakeInterpreter{C},Any,Any,Bool
} where {C}

# `DerivedFoRRule{D}` (near `compile_for_rule`) holds one `Lifted` rule slot and
# reuses it across calls, safe because the rule's Stacks self-reset within each
# forward+reverse pass; `D === Nothing` is the primitive-passthrough sentinel.
# `LazyFoRRule` / `DynamicFoRRule` are the frule for `build_derived_rrule`, returning a
# fresh `Lifted` per call with Stacks cloned via `_for_rule_cached_dual`, since nested AD can
# re-enter the rule before the previous call's Stacks have self-reset.
# `build_primitive_frule` selects between those two via `__build_primitive_frule`
# (@generated):
#
#   • Concrete Trule → LazyFoRRule{Trule,Tfwd,Trvs}: fully-typed single-slot cache.
#     Zero virtual dispatch on cache hits. Safe because each instance lives at exactly
#     one call site in the compiled IR, so only one inner signature ever reaches it.
#
#   • Non-concrete Trule (Trule = Any) → DynamicFoRRule: Dict-keyed cache. Arises
#     when build_rrule's @nospecialize sig_or_mi causes the forward-mode compiler to
#     see SMI=Any/S=Any, yielding Trule=Any. The single frule call site is then
#     shared by multiple LazyDerivedRule instances (different inner functions), so a
#     single-slot cache would serve the wrong rule — see DynamicFoRRule for key design.
#
# The shared `FoRRule` suffix is a family label, not a contract: unlike reverse-mode
# `DerivedRule`, none of the three is called with primal args to return AD output.
mutable struct LazyFoRRule{Trule,Tfwd,Trvs}
    rule::Trule
    fwd_dual_callable::Tfwd
    rvs_dual_callable::Trvs
    LazyFoRRule{Trule,Tfwd,Trvs}() where {Trule,Tfwd,Trvs} = new()
end

# Dict-keyed cache for the non-concrete (Any) case of __build_primitive_frule.
# Cache key is (sig, debug_mode, chunk_width):
#   - sig        distinguishes inner functions sharing the @nospecialize call site.
#                We intentionally do not key on sig_or_mi: the compiled DerivedRule is a
#                function of the signature-level IR selected here, and each reachable
#                MethodInstance at this call site currently has a unique sig. If that
#                assumption ever breaks (two MethodInstances with the same sig but different
#                IR), we would silently serve the wrong cached rule, producing incorrect
#                derivatives. A future fix would be to key on sig_or_mi instead.
#   - debug_mode is included because DebugRRule and plain DerivedRule have different
#     field layouts; serving one to a caller expecting the other causes FieldError on the
#     `new_rule.rule` access in _for_rule_cached_dual's debug branch.
#   - chunk_width is the width the cached dual callables were compiled at.
# Not thread-safe: the Dict is mutated without a lock (same caveat as LazyFoRRule's
# bare field assignment).
mutable struct DynamicFoRRule
    cache::Dict{Tuple{Any,Bool,Int},Tuple{Any,Any,Any}}  # key => (rule, fwd_dc, rvs_dc)
    DynamicFoRRule() = new(Dict{Tuple{Any,Bool,Int},Tuple{Any,Any,Any}}())
end

# A copied forward rule (see `build_frule`) starts with empty caches, like `LazyFRule`.
_copy(::P) where {P<:LazyFoRRule} = P()
_copy(::DynamicFoRRule) = DynamicFoRRule()

@generated function __build_primitive_frule(
    sig::Type{<:Tuple{typeof(build_derived_rrule),MooncakeInterpreter{C},SMI,S,Bool}}
) where {C,SMI,S}
    Trule = Core.Compiler.return_type(
        build_derived_rrule, Tuple{MooncakeInterpreter{C},SMI,S,Bool}
    )
    # build_derived_rrule is called inside build_rrule with @nospecialize sig_or_mi, so
    # the forward-mode compiler sees SMI=Any/S=Any here, causing inference to return Any
    # for Trule. Guard against this: fieldtype(Any, :fwds_oc) would throw FieldError.
    # Use DynamicFoRRule (dict-keyed cache) rather than LazyFoRRule{Any,Any,Any}: the
    # shared call site in build_rrule's frule may be reached with different inner
    # signatures (e.g. collect vs num_to_vec when _build_rule! is called for multiple
    # LazyDerivedRule instances), so a single-slot cache is incorrect.
    if !isconcretetype(Trule)
        return :(DynamicFoRRule())
    end
    # Extract DerivedRule from the DebugRRule wrapper (if present) to access
    # the forward and reverse closure field types.
    # build_derived_rrule always returns a DerivedRule (or DebugRRule{DerivedRule{...}}),
    # so inner always has :fwds_oc and :pb_oc_ref. Guard against any other inner type
    # (e.g. a primitive wrapped in DebugRRule) that would throw FieldError here.
    inner = Trule <: DebugRRule ? fieldtype(Trule, :rule) : Trule
    if !hasfield(inner, :fwds_oc) || !hasfield(inner, :pb_oc_ref)
        return :(DynamicFoRRule())
    end
    fwds_oc_T = fieldtype(inner, :fwds_oc)
    rvs_oc_T = fieldtype(fieldtype(inner, :pb_oc_ref), :x)
    interp_fwd_T = MooncakeInterpreter{C,ForwardMode}
    Tfwd = Core.Compiler.return_type(build_frule, Tuple{interp_fwd_T,fwds_oc_T})
    Trvs = Core.Compiler.return_type(build_frule, Tuple{interp_fwd_T,rvs_oc_T})
    # Fall back to DynamicFoRRule if inference cannot pin down the dual callable types;
    # LazyFoRRule{Trule,Any,Any} would defeat its own purpose (typed single-slot cache).
    if !isconcretetype(Tfwd) || !isconcretetype(Trvs)
        return :(DynamicFoRRule())
    end
    return :(LazyFoRRule{$Trule,$Tfwd,$Trvs}())
end

function build_primitive_frule(
    sig::Type{<:Tuple{typeof(build_derived_rrule),MooncakeInterpreter{C},SMI,S,Bool}}
) where {C,SMI,S}
    return __build_primitive_frule(sig)
end

# LazyFoRRule / DynamicFoRRule are frules for build_derived_rrule:
#
#   build_derived_rrule : (interp, sig_or_mi, sig, debug_mode) → rrule
#   LazyFoRRule         : (Lifted(build_derived_rrule, ·), Lifted(interp, ·), ...) → Lifted(rrule, t_rule)
#                         where t_rule = J_{build_derived_rrule} · (t_interp, ...)
#
# _for_rule_cached_dual and _compile_for_rule are shared helpers used by both.

# `fwds_oc` and `pb_oc` share captures, so one cache must span the whole rule.
for (f, internal) in
    ((:zero_dual, :_zero_dual_internal), (:uninit_dual, :_uninit_dual_internal))
    @eval @inline $f(w::Val{N}, x::DerivedRule) where {N} = $internal(
        w, x, IdDict{Any,Any}()
    )
end
@inline function randn_dual(w::Val{N}, rng::AbstractRNG, x::DerivedRule) where {N}
    return _randn_dual_internal(w, rng, x, IdDict{Any,Any}())
end

# Return a `Lifted` slot for a compiled (rule, fwd_dc, rvs_dc). It reuses these
# forward-optimised callables: `zero_dual(Val(N), rule)` would derive reverse-mode IR.
# On a cache hit, pass `_copy`s of all three, so that the call gets fresh empty Stacks.
#
# Stack aliasing invariant: fwd_oc and rvs_oc share the same comms Stack objects from
# shared_data (fwd_oc.captures[i] === rvs_oc.captures[i]).  Their tangent Stacks must
# also be aliased: the fwds tangent pass writes to comms tangent Stacks and the rvs
# tangent pass reads from the same objects.  One IdDict seeds both captures
# tuples, so aliased primal objects get one tangent Stack.
# _copy(Stack{T}) resets each primal Stack to empty; regenerating captures_tangent from
# the fresh primal keeps tangent Stacks size-consistent.
function _for_rule_cached_dual(rule, fwd_dc, rvs_dc, ::Val{N}, debug_mode::Bool) where {N}
    inner = debug_mode ? rule.rule : rule
    fwd_caps = inner.fwds_oc.oc.captures
    rvs_caps = inner.pb_oc_ref[].oc.captures
    d = IdDict()
    fwd_capsV = Lifted{typeof(fwd_caps),N}(
        fwd_caps, _zero_dual_internal(Val(N), fwd_caps, d)
    )
    rvs_capsV = Lifted{typeof(rvs_caps),N}(
        rvs_caps, _zero_dual_internal(Val(N), rvs_caps, d)
    )
    fwd_dc = N == 1 ? fwd_dc : MistyClosureFRule(fwd_dc)
    rvs_dc = N == 1 ? rvs_dc : MistyClosureFRule(rvs_dc)
    innerV = ImmutableDual((;
        fwds_oc=MistyClosureTangent(fwd_capsV, fwd_dc),
        pb_oc_ref=MutableDual((;
            x=PossiblyUninitTangent(MistyClosureTangent(rvs_capsV, rvs_dc))
        )),
        nargs=NoDual(),
    ))
    V = debug_mode ? ImmutableDual((; rule=innerV)) : innerV
    return Lifted{typeof(rule),N,typeof(V)}(rule, V)
end

# First-call compilation helper: build a DerivedRule (+ dual callables) for
# (interp, sig_or_mi, sig, debug_mode). Returns (rule, fwd_dc, rvs_dc).
function _compile_for_rule(
    interp::MooncakeInterpreter{C}, sig_or_mi, sig, debug_mode::Bool; chunk_size::Int=1
) where {C}
    @nospecialize sig_or_mi sig

    # Keep primitive rules as static call boundaries until after the forward transform.
    dri = generate_ir(
        interp, sig_or_mi; debug_mode, do_optimize=false, noinline_primitive_rules=true
    )

    # noinline_primitive_rules protects primitive-rule calls. Protect increment!! too:
    # inlining can erase its arithmetic before forward AD selects the rules. Apply
    # this protection to other internals if their rule boundaries are lost likewise.
    # Global do_inline=false prevents inlining needed to eliminate temporary allocations.
    for inst in dri.rvs_ir.stmts
        ex = stmt(inst)
        if Meta.isexpr(ex, :call) && ex.args[1] === increment!!
            CC.setindex!(inst, CC.getindex(inst, :flag) | CC.IR_FLAG_NOINLINE, :flag)
        end
    end

    # Optimize and build the primal DerivedRule.
    raw_rule = let
        optimized_fwd_ir = optimise_ir!(CC.copy(dri.fwd_ir))
        optimized_rvs_ir = optimise_ir!(CC.copy(dri.rvs_ir))
        fwd_oc = misty_closure(dri.fwd_ret_type, optimized_fwd_ir, dri.shared_data...)
        rvs_oc = misty_closure(dri.rvs_ret_type, optimized_rvs_ir, dri.shared_data...)
        nargs = num_args(dri.info)
        sig_flat = flatten_va_sig(sig, dri.isva, nargs)
        DerivedRule(sig_flat, fwd_oc, Ref(rvs_oc), dri.isva, Val(nargs))
    end

    # Build forward-mode dual callables for the fwd and rvs passes.
    # Use a forward-mode interpreter to block inlining of frules during optimisation.
    # NOTE: the first call's rule slot embeds fwd_dc and rvs_dc. Callers that cache
    # (rule, fwd_dc, rvs_dc) and later call _for_rule_cached_dual must use _copy to get
    # fresh Stacks — do not reuse these objects directly.
    fwd_dc, rvs_dc = let
        interp_forward = MooncakeInterpreter(C, ForwardMode; world=interp.world)
        optimized_fwd_ir = optimise_ir!(dri.fwd_ir; interp=interp_forward)
        optimized_rvs_ir = optimise_ir!(dri.rvs_ir; interp=interp_forward)
        fwd_oc = misty_closure(dri.fwd_ret_type, optimized_fwd_ir, dri.shared_data...)
        rvs_oc = misty_closure(dri.rvs_ret_type, optimized_rvs_ir, dri.shared_data...)
        fwd_dc = build_frule(
            interp_forward, fwd_oc; skip_world_age_check=true, debug_mode, chunk_size
        )
        rvs_dc = build_frule(
            interp_forward, rvs_oc; skip_world_age_check=true, debug_mode, chunk_size
        )
        fwd_dc, rvs_dc
    end

    rule = debug_mode ? DebugRRule(raw_rule) : raw_rule
    return rule, fwd_dc, rvs_dc
end

function (cache::LazyFoRRule{Trule,Tfwd,Trvs})(
    ::Lifted{typeof(build_derived_rrule),Nw},
    _interp::Lifted{<:MooncakeInterpreter{C}},
    _sig_or_mi::Lifted,
    _sig::Lifted,
    _debug_mode::Lifted{Bool},
) where {Trule,Tfwd,Trvs,C,Nw}
    @nospecialize _sig_or_mi _sig

    debug_mode = primal(_debug_mode)

    # Cache hit: reuse compiled artifacts with fresh empty Stacks. sig is not
    # re-checked because each LazyFoRRule lives at exactly one call site in the
    # compiled IR (inside a fixed-grad_f closure), so the inner signature and chunk
    # width are invariant for its lifetime. debug_mode is checked below because the
    # cached rule layout differs between DebugRRule and plain DerivedRule.
    if isdefined(cache, :rule)
        if debug_mode != (cache.rule isa DebugRRule)
            error(
                "LazyFoRRule cache hit with debug_mode=$debug_mode but cached rule is " *
                "$(typeof(cache.rule)); debug_mode must be consistent across calls.",
            )
        end
        return _for_rule_cached_dual(
            _copy(cache.rule),
            _copy(cache.fwd_dual_callable),
            _copy(cache.rvs_dual_callable),
            Val(Nw),
            debug_mode,
        )
    end

    # First call: compile, populate the single-slot cache, return.
    rule, fwd_dc, rvs_dc = _compile_for_rule(
        primal(_interp), primal(_sig_or_mi), primal(_sig), debug_mode; chunk_size=Nw
    )
    cache.rule = rule
    cache.fwd_dual_callable = fwd_dc
    cache.rvs_dual_callable = rvs_dc
    return _for_rule_cached_dual(rule, fwd_dc, rvs_dc, Val(Nw), debug_mode)
end

function (cache::DynamicFoRRule)(
    ::Lifted{typeof(build_derived_rrule),Nw},
    _interp::Lifted{<:MooncakeInterpreter{C}},
    _sig_or_mi::Lifted,
    _sig::Lifted,
    _debug_mode::Lifted{Bool},
) where {C,Nw}
    @nospecialize _sig_or_mi _sig

    debug_mode = primal(_debug_mode)

    # Key on (sig, debug_mode): sig distinguishes inner functions sharing this call
    # site, while sig_or_mi is intentionally omitted because the compiled rule is
    # determined by the signature-level IR selected here and each relevant
    # MethodInstance currently has a unique sig. debug_mode is included because
    # DebugRRule and DerivedRule have different field layouts — serving one to a
    # caller expecting the other causes FieldError.
    dict_key = (primal(_sig), debug_mode, Nw)

    entry = get(cache.cache, dict_key, nothing)
    if entry !== nothing
        rule, fwd_dc, rvs_dc = map(_copy, entry)
        return _for_rule_cached_dual(rule, fwd_dc, rvs_dc, Val(Nw), debug_mode)
    end

    # First call for this key: compile, cache, return.
    rule, fwd_dc, rvs_dc = _compile_for_rule(
        primal(_interp), primal(_sig_or_mi), primal(_sig), debug_mode; chunk_size=Nw
    )
    cache.cache[dict_key] = (rule, fwd_dc, rvs_dc)
    return _for_rule_cached_dual(rule, fwd_dc, rvs_dc, Val(Nw), debug_mode)
end

function rrule!!(
    ::CoDual{typeof(build_derived_rrule)},
    _interp::CoDual{<:MooncakeInterpreter},
    _sig_or_mi::CoDual,
    _sig::CoDual,
    _debug_mode::CoDual{Bool},
)
    throw(
        ArgumentError(
            "Reverse-over-reverse differentiation is not supported. " *
            "Encountered attempt to differentiate build_derived_rrule in reverse mode.",
        ),
    )
end

# Holds a pre-built `Lifted` rule slot so forward AD sees the forward-mode-compiled
# dual callables; `zero_tangent` would re-derive them over the reverse-mode-optimised primal
# IR, reintroducing the bug `_compile_for_rule` exists to avoid.
# `tangent_type` is `NoTangent` because the tangent rides inside the cached `Lifted`, which
# is pinned to the world age at prep: rebuild the `HVPCache` if methods change afterwards.
struct DerivedFoRRule{D}
    rule_dual::D
end
function compile_for_rule(f, x...; debug_mode::Bool=false)
    sig = _typeof((f, x...))
    interp = get_interpreter(ReverseMode)
    if is_primitive(DefaultCtx, ReverseMode, sig, interp.world)
        return DerivedFoRRule{Nothing}(nothing)
    end
    rule, fwd_dc, rvs_dc = _compile_for_rule(interp, sig, sig, debug_mode)
    return DerivedFoRRule(_for_rule_cached_dual(rule, fwd_dc, rvs_dc, Val(1), debug_mode))
end
tangent_type(::Type{<:DerivedFoRRule}) = NoTangent

get_inner_rrule(r::DerivedFoRRule{<:Lifted}) = primal(r.rule_dual)
@is_primitive MinimalCtx Tuple{typeof(get_inner_rrule),<:DerivedFoRRule{<:Lifted}}
function frule!!(
    ::Lifted{typeof(get_inner_rrule),Nw}, r::Lifted{<:DerivedFoRRule{<:Lifted},Nw}
) where {Nw}
    return primal(r).rule_dual
end
function rrule!!(::CoDual{typeof(get_inner_rrule)}, ::CoDual{<:DerivedFoRRule{<:Lifted}})
    throw(
        ArgumentError(
            "DerivedFoRRule is forward-over-reverse only; reverse-mode " *
            "differentiation through it is not supported.",
        ),
    )
end

# TODO: This is a workaround for forward-over-reverse. Primitives in reverse mode can get
# inlined when building the forward rule, exposing internal ccalls that lack an frule!!.
# For example, `dataids` is a reverse-mode primitive, but inlining it exposes
# `jl_genericmemory_owner`. The proper fix is to prevent primitive inlining during
# forward-over-reverse by forwarding `inlining_policy` through `BugPatchInterpreter` to
# `MooncakeInterpreter` during `optimise_ir!`, but this causes allocation regressions.
# See https://github.com/chalk-lab/Mooncake.jl/pull/878 for details.
# TODO: can be removed once we improve the performance of differentiating through building
# rules, such that the DI test will pass with no inner prep without this workaround.
@static if VERSION >= v"1.11-"
    function frule!!(
        ::Lifted{typeof(_foreigncall_),Nw},
        ::Lifted{Val{:jl_genericmemory_owner},Nw},
        ::Lifted{Val{Any},Nw},
        ::Lifted{Tuple{Val{Any}},Nw},
        ::Lifted{Val{0},Nw},
        ::Lifted{Val{:ccall},Nw},
        a::Lifted{<:Memory},
    ) where {Nw}
        return zero_lifted(Val(Nw), ccall(:jl_genericmemory_owner, Any, (Any,), primal(a)))
    end
    function rrule!!(
        ::CoDual{typeof(_foreigncall_)},
        ::CoDual{Val{:jl_genericmemory_owner}},
        ::CoDual{Val{Any}},
        ::CoDual{Tuple{Val{Any}}},
        ::CoDual{Val{0}},
        ::CoDual{Val{:ccall}},
        a::CoDual{<:Memory},
    )
        y = zero_fcodual(ccall(:jl_genericmemory_owner, Any, (Any,), primal(a)))
        return y, NoPullback(ntuple(_ -> NoRData(), 7))
    end
end

# On 1.11, inlining the `Memory` constructor's `rrule!!` exposes this allocation.
@static if v"1.11-" < VERSION < v"1.12-"
    function frule!!(
        ::Lifted{typeof(_foreigncall_),Nw},
        ::Lifted{Val{:jl_alloc_genericmemory},Nw},
        ::Lifted, # return type
        ::Lifted, # arg types are (Any, Int)
        ::Lifted, # nreq
        ::Lifted, # calling convention
        T::Lifted{Type{Memory{P}},Nw},
        n::Lifted{Int},
        args::Vararg{Lifted},
    ) where {Nw,P}
        return frule!!(T, zero_lifted(Val(Nw), undef), n)
    end
end

# This rule is potentially unnecessary if fixes are made elsewhere,
# but currently fixes differentiating through zero_tangent_internal for Arrays.
@zero_derivative MinimalCtx Tuple{typeof(zero_tangent),Any}

@static if VERSION < v"1.11-"
    function frule!!(
        ::Lifted{typeof(_foreigncall_),Nw},
        ::Lifted{Val{:jl_alloc_array_1d},Nw},
        ::Lifted{Val{Vector{P}},Nw},
        ::Lifted{Tuple{Val{Any},Val{Int}},Nw},
        ::Lifted{Val{0},Nw},
        ::Lifted{Val{:ccall},Nw},
        ::Lifted{Type{Vector{P}},Nw},
        n::Lifted{Int},
        args::Vararg{Lifted},
    ) where {Nw,P}
        _n = primal(n)
        y = ccall(:jl_alloc_array_1d, Vector{P}, (Any, Int), Vector{P}, _n)
        return Lifted{Vector{P},Nw}(y, uninit_dual(Val(Nw), y))
    end
    function frule!!(
        ::Lifted{typeof(_foreigncall_),Nw},
        ::Lifted{Val{:jl_alloc_array_2d},Nw},
        ::Lifted{Val{Matrix{P}},Nw},
        ::Lifted{Tuple{Val{Any},Val{Int},Val{Int}},Nw},
        ::Lifted{Val{0},Nw},
        ::Lifted{Val{:ccall},Nw},
        ::Lifted{Type{Matrix{P}},Nw},
        m::Lifted{Int},
        n::Lifted{Int},
        args::Vararg{Lifted},
    ) where {Nw,P}
        _m, _n = primal(m), primal(n)
        y = ccall(:jl_alloc_array_2d, Matrix{P}, (Any, Int, Int), Matrix{P}, _m, _n)
        return Lifted{Matrix{P},Nw}(y, uninit_dual(Val(Nw), y))
    end
    function frule!!(
        ::Lifted{typeof(_foreigncall_),Nw},
        ::Lifted{Val{:jl_alloc_array_3d},Nw},
        ::Lifted{Val{Array{P,3}},Nw},
        ::Lifted{Tuple{Val{Any},Val{Int},Val{Int},Val{Int}},Nw},
        ::Lifted{Val{0},Nw},
        ::Lifted{Val{:ccall},Nw},
        ::Lifted{Type{Array{P,3}},Nw},
        l::Lifted{Int},
        m::Lifted{Int},
        n::Lifted{Int},
        args::Vararg{Lifted},
    ) where {Nw,P}
        _l, _m, _n = primal(l), primal(m), primal(n)
        y = ccall(
            :jl_alloc_array_3d, Array{P,3}, (Any, Int, Int, Int), Array{P,3}, _l, _m, _n
        )
        return Lifted{Array{P,3},Nw}(y, uninit_dual(Val(Nw), y))
    end
end
