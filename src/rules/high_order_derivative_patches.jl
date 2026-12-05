# Without this, zeroing the `@zero_derivative` return value below duals every cached rule.
tangent_type(::Type{<:MooncakeInterpreter}) = NoTangent

@zero_derivative MinimalCtx Tuple{typeof(lock),ReentrantLock} ForwardMode
@zero_derivative MinimalCtx Tuple{typeof(unlock),ReentrantLock} ForwardMode
@zero_derivative MinimalCtx Tuple{typeof(get_interpreter),Type{<:Mode}}
@zero_derivative MinimalCtx Tuple{typeof(get_interpreter),Type{<:Mode},UInt}
@zero_derivative MinimalCtx Tuple{
    typeof(build_rrule_checks),MooncakeInterpreter,Any,Bool,Bool,Bool
}
@zero_derivative MinimalCtx Tuple{typeof(is_primitive),Type,Type{<:Mode},Any,UInt}

@is_primitive MinimalCtx Tuple{
    typeof(build_derived_rrule),MooncakeInterpreter{C},Any,Any,Bool
} where {C}

# `DerivedFoRRule{D}` (near `compile_for_rule`) holds one `Dual(rule, rule_tangent)` and
# reuses it across calls, safe because the rule's Stacks self-reset within each
# forward+reverse pass; `D === Nothing` is the primitive-passthrough sentinel.
# `LazyFoRRule` / `DynamicFoRRule` are the frule for `build_derived_rrule`, returning a
# fresh `Dual` per call with Stacks cloned via `_for_rule_cached_dual`, since nested AD can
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
    lock::ReentrantLock
    rule::Trule
    fwd_dual_callable::Tfwd
    rvs_dual_callable::Trvs
    LazyFoRRule{Trule,Tfwd,Trvs}() where {Trule,Tfwd,Trvs} = new(ReentrantLock())
end

# Dict-keyed cache for the non-concrete (Any) case of __build_primitive_frule.
# Cache key is (sig, debug_mode):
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
mutable struct DynamicFoRRule
    cache::Dict{Tuple{Any,Bool},Tuple{Any,Any,Any}}  # (sig, debug_mode) => (rule, fwd_dc, rvs_dc)
    lock::ReentrantLock
    DynamicFoRRule() = new(Dict{Tuple{Any,Bool},Tuple{Any,Any,Any}}(), ReentrantLock())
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
#   LazyFoRRule         : (Dual(build_derived_rrule, ·), Dual(interp, ·), ...) → Dual(rrule, t_rule)
#                         where t_rule = J_{build_derived_rrule} · (t_interp, ...)
#
# _for_rule_cached_dual and _compile_for_rule are shared helpers used by both.

# Cache-hit helper: given a previously compiled (rule, fwd_dc, rvs_dc), return
# Dual(rule, rule_tangent) with fresh empty Stacks for this call.
#
# Stack aliasing invariant: fwd_oc and rvs_oc share the same comms Stack objects from
# shared_data (fwd_oc.captures[i] === rvs_oc.captures[i]).  Their tangent Stacks must
# also be aliased: the fwds tangent pass writes to comms tangent Stacks and the rvs
# tangent pass reads from the same objects.  zero_tangent uses an IdDict internally, so
# calling it jointly on both captures tuples ensures
# captures_tangent[1][i] === captures_tangent[2][i] for aliased primal objects.
# _copy(Stack{T}) resets each primal Stack to empty; regenerating captures_tangent from
# the fresh primal keeps tangent Stacks size-consistent.
function _for_rule_cached_dual(rule, fwd_dc, rvs_dc, debug_mode::Bool)
    new_rule = _copy(rule)
    inner_rule = debug_mode ? new_rule.rule : new_rule
    captures_tangent = zero_tangent((
        inner_rule.fwds_oc.oc.captures, inner_rule.pb_oc_ref[].oc.captures
    ))
    inner_tangent = Tangent((;
        fwds_oc=MistyClosureTangent(captures_tangent[1], _copy(fwd_dc)),
        pb_oc_ref=MutableTangent((;
            x=PossiblyUninitTangent(MistyClosureTangent(captures_tangent[2], _copy(rvs_dc)))
        )),
        nargs=NoTangent(),
    ))
    rule_tangent = debug_mode ? Tangent((; rule=inner_tangent)) : inner_tangent
    return Dual(new_rule, rule_tangent)
end

# First-call compilation helper: build a DerivedRule (+ dual callables + tangent) for
# (interp, sig_or_mi, sig, debug_mode). Returns (rule, fwd_dc, rvs_dc, rule_tangent).
function _compile_for_rule(args...)
    return with_build_ids() do
        _compile_for_rule_locked(args...)
    end
end

function _compile_for_rule_locked(
    interp::MooncakeInterpreter{C}, sig_or_mi, sig, debug_mode::Bool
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
    #
    # Aliasing: fwd_oc and rvs_oc share the comms Stack objects from dri.shared_data
    # (fwd_oc.oc.captures[i] === rvs_oc.oc.captures[i] for shared slots).  Calling
    # zero_tangent jointly on (fwd_oc.oc.captures, rvs_oc.oc.captures) preserves this
    # aliasing in the returned captures_tangent, so the tangent Stacks written by the
    # forward-tangent pass are the same objects read by the reverse-tangent pass.
    # NOTE: fwd_dc and rvs_dc returned here alias with the tangent embedded in
    # raw_rule_tangent (fwds_oc / pb_oc_ref fields). Callers that cache (rule, fwd_dc,
    # rvs_dc) and later call _for_rule_cached_dual must use _copy to get fresh Stacks
    # and a new independent tangent — do not reuse these objects directly.
    fwd_dc, rvs_dc, raw_rule_tangent = let
        interp_forward = MooncakeInterpreter(C, ForwardMode; world=interp.world)
        optimized_fwd_ir = optimise_ir!(dri.fwd_ir; interp=interp_forward)
        optimized_rvs_ir = optimise_ir!(dri.rvs_ir; interp=interp_forward)
        fwd_oc = misty_closure(dri.fwd_ret_type, optimized_fwd_ir, dri.shared_data...)
        rvs_oc = misty_closure(dri.rvs_ret_type, optimized_rvs_ir, dri.shared_data...)
        captures_tangent = zero_tangent((fwd_oc.oc.captures, rvs_oc.oc.captures))
        fwd_dc = build_frule(interp_forward, fwd_oc; skip_world_age_check=true, debug_mode)
        rvs_dc = build_frule(interp_forward, rvs_oc; skip_world_age_check=true, debug_mode)
        tangent = Tangent((;
            fwds_oc=MistyClosureTangent(captures_tangent[1], fwd_dc),
            pb_oc_ref=MutableTangent((;
                x=PossiblyUninitTangent(MistyClosureTangent(captures_tangent[2], rvs_dc))
            )),
            nargs=NoTangent(),
        ))
        fwd_dc, rvs_dc, tangent
    end

    rule = debug_mode ? DebugRRule(raw_rule) : raw_rule
    rule_tangent = debug_mode ? Tangent((; rule=raw_rule_tangent)) : raw_rule_tangent
    return rule, fwd_dc, rvs_dc, rule_tangent
end

function (cache::LazyFoRRule{Trule,Tfwd,Trvs})(
    ::Dual{typeof(build_derived_rrule)},
    _interp::Dual{<:MooncakeInterpreter{C}},
    _sig_or_mi::Dual,
    _sig::Dual,
    _debug_mode::Dual{Bool},
) where {Trule,Tfwd,Trvs,C}
    @nospecialize _sig_or_mi _sig

    debug_mode = primal(_debug_mode)

    # Cache hit: reuse compiled artifacts with fresh empty Stacks. sig is not
    # re-checked because each LazyFoRRule lives at exactly one call site in the
    # compiled IR (inside a fixed-grad_f closure), so the inner signature is
    # invariant for its lifetime. debug_mode is checked below because the cached rule
    # layout differs between DebugRRule and plain DerivedRule.
    entry = @lock cache.lock if isdefined(cache, :rule)
        (cache.rule, cache.fwd_dual_callable, cache.rvs_dual_callable)
    else
        nothing
    end
    if entry === nothing
        entry = lock(MOONCAKE_INFERENCE_LOCK) do
            cached = @lock cache.lock if isdefined(cache, :rule)
                (cache.rule, cache.fwd_dual_callable, cache.rvs_dual_callable)
            else
                nothing
            end
            if cached === nothing
                rule, fwd_dc, rvs_dc, _ = _compile_for_rule(
                    primal(_interp), primal(_sig_or_mi), primal(_sig), debug_mode
                )
                @lock cache.lock begin
                    cache.rule = rule
                    cache.fwd_dual_callable = fwd_dc
                    cache.rvs_dual_callable = rvs_dc
                end
                cached = (rule, fwd_dc, rvs_dc)
            end
            cached
        end
    end
    rule, fwd_dc, rvs_dc = entry
    if debug_mode != (rule isa DebugRRule)
        error(
            "LazyFoRRule cache hit with debug_mode=$debug_mode but cached rule is " *
            "$(typeof(rule)); debug_mode must be consistent across calls.",
        )
    end
    return _for_rule_cached_dual(rule, fwd_dc, rvs_dc, debug_mode)
end

function (cache::DynamicFoRRule)(
    ::Dual{typeof(build_derived_rrule)},
    _interp::Dual{<:MooncakeInterpreter{C}},
    _sig_or_mi::Dual,
    _sig::Dual,
    _debug_mode::Dual{Bool},
) where {C}
    @nospecialize _sig_or_mi _sig

    debug_mode = primal(_debug_mode)

    # Key on (sig, debug_mode): sig distinguishes inner functions sharing this call
    # site, while sig_or_mi is intentionally omitted because the compiled rule is
    # determined by the signature-level IR selected here and each relevant
    # MethodInstance currently has a unique sig. debug_mode is included because
    # DebugRRule and DerivedRule have different field layouts — serving one to a
    # caller expecting the other causes FieldError.
    dict_key = (primal(_sig), debug_mode)

    entry = @lock cache.lock get(cache.cache, dict_key, nothing)
    if entry === nothing
        entry = lock(MOONCAKE_INFERENCE_LOCK) do
            cached = @lock cache.lock get(cache.cache, dict_key, nothing)
            if cached === nothing
                rule, fwd_dc, rvs_dc, _ = _compile_for_rule(
                    primal(_interp), primal(_sig_or_mi), primal(_sig), debug_mode
                )
                cached = (rule, fwd_dc, rvs_dc)
                @lock cache.lock cache.cache[dict_key] = cached
            end
            cached
        end
    end
    rule, fwd_dc, rvs_dc = entry
    return _for_rule_cached_dual(rule, fwd_dc, rvs_dc, debug_mode)
end

struct PooledFoRPullback{P,R}
    pullback::P
    rule::R
    pool::DynamicRulePool
    lock::ReentrantLock
    world::UInt
    debug_mode::Bool
    used::Threads.Atomic{Bool}
end

tangent_type(::Type{<:PooledFoRPullback}) = NoTangent
@is_primitive DefaultCtx ForwardMode Tuple{PooledFoRPullback,Vararg}

function (pb::PooledFoRPullback)(dy...)
    Threads.atomic_cas!(pb.used, false, true) && error("Pullback already called")
    return primal(pb.pullback)(dy...)
end

function frule!!(pb::Dual{<:PooledFoRPullback}, dy::Vararg{Dual,N}) where {N}
    pooled = primal(pb)
    Threads.atomic_cas!(pooled.used, false, true) && error("Pullback already called")
    sig = _typeof((primal(pooled.pullback), map(primal, dy)...))
    forward_rule = get!(pooled.rule[3], sig) do
        lock(MOONCAKE_INFERENCE_LOCK) do
            interp = get_interpreter(ForwardMode, pooled.world)
            build_frule(
                interp, sig; debug_mode=pooled.debug_mode, skip_world_age_check=true
            )
        end
    end
    result = __call_rule(forward_rule, (pooled.pullback, dy...))
    @lock pooled.lock push!(pooled.pool.available, pooled.rule)
    return result
end

@is_primitive DefaultCtx ForwardMode Tuple{DynamicDerivedRule,Vararg}
function frule!!(dynamic::Dual{<:DynamicDerivedRule}, args::Vararg{Dual,N}) where {N}
    dynamic_rule = primal(dynamic)
    sig = Tuple{map(arg -> Base._stable_typeof(primal(primal(arg))), args)...}
    key = (sig, Tuple{map(typeof, args)...}, dynamic_rule.debug_mode)
    pool = @lock dynamic_rule.lock get(dynamic_rule.cache, key, nothing)
    if pool === nothing
        pool = lock(MOONCAKE_INFERENCE_LOCK) do
            cached = @lock dynamic_rule.lock get(dynamic_rule.cache, key, nothing)
            if cached === nothing
                interp = get_interpreter(ReverseMode, dynamic_rule.world)
                if is_primitive(DefaultCtx, ReverseMode, sig, interp.world)
                    rule = build_rrule(
                        interp,
                        sig;
                        debug_mode=dynamic_rule.debug_mode,
                        skip_world_age_check=true,
                    )
                    template = (rule, nothing, nothing)
                else
                    rule, fwd_dc, rvs_dc, _ = _compile_for_rule(
                        interp, sig, sig, dynamic_rule.debug_mode
                    )
                    template = (rule, fwd_dc, rvs_dc)
                end
                cached = DynamicRulePool(template, Any[])
                @lock dynamic_rule.lock dynamic_rule.cache[key] = cached
            end
            cached
        end
    end
    canonical_args = map(args) do arg
        codual = primal(arg)
        if primal(codual) isa Type
            return Dual(CoDual(primal(codual), tangent(codual)), tangent(arg))
        end
        return arg
    end
    owned = @lock dynamic_rule.lock isempty(pool.available) ? nothing : pop!(pool.available)
    if owned === nothing
        rule, fwd_dc, rvs_dc = pool.template
        rule_dual = if fwd_dc === nothing
            zero_dual(rule)
        else
            _for_rule_cached_dual(rule, fwd_dc, rvs_dc, dynamic_rule.debug_mode)
        end
        forward_rule = lock(MOONCAKE_INFERENCE_LOCK) do
            interp = get_interpreter(ForwardMode, dynamic_rule.world)
            call_sig = _typeof((primal(rule_dual), map(primal, canonical_args)...))
            build_frule(
                interp,
                call_sig;
                debug_mode=dynamic_rule.debug_mode,
                skip_world_age_check=true,
            )
        end
        owned = (rule_dual, forward_rule, Dict{Any,Any}())
    end
    rule_dual, forward_rule, _ = owned
    output = __call_rule(forward_rule, (rule_dual, canonical_args...))
    result, pullback = primal(output)
    output_tangent = tangent(output)
    result_tangent, pullback_tangent =
        output_tangent isa NoTangent ? (NoTangent(), NoTangent()) : output_tangent
    pooled = PooledFoRPullback(
        Dual(pullback, pullback_tangent),
        owned,
        pool,
        dynamic_rule.lock,
        dynamic_rule.world,
        dynamic_rule.debug_mode,
        Threads.Atomic{Bool}(false),
    )
    return Dual(
        (result, pooled),
        result_tangent isa NoTangent ? NoTangent() : (result_tangent, NoTangent()),
    )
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

# Holds a pre-built `Dual(rule, rule_tangent)` so forward AD sees the forward-mode-compiled
# dual callables; `zero_tangent` would re-derive them over the reverse-mode-optimised primal
# IR, reintroducing the bug `_compile_for_rule` exists to avoid.
# `tangent_type` is `NoTangent` because the tangent rides inside the cached `Dual`, which is
# pinned to the world age at prep: rebuild the `HVPCache` if methods change afterwards.
struct DerivedFoRRule{D}
    rule_dual::D
end
function compile_for_rule(f, x...; debug_mode::Bool=false)
    sig = _typeof((f, x...))
    interp = get_interpreter(ReverseMode)
    if is_primitive(DefaultCtx, ReverseMode, sig, interp.world)
        return DerivedFoRRule{Nothing}(nothing)
    end
    rule, _, _, rule_tangent = _compile_for_rule(interp, sig, sig, debug_mode)
    return DerivedFoRRule(Dual(rule, rule_tangent))
end
tangent_type(::Type{<:DerivedFoRRule}) = NoTangent

get_inner_rrule(r::DerivedFoRRule{<:Dual}) = primal(r.rule_dual)
@is_primitive MinimalCtx Tuple{typeof(get_inner_rrule),<:DerivedFoRRule{<:Dual}}
function frule!!(::Dual{typeof(get_inner_rrule)}, r::Dual{<:DerivedFoRRule{<:Dual}})
    return primal(r).rule_dual
end
function rrule!!(::CoDual{typeof(get_inner_rrule)}, ::CoDual{<:DerivedFoRRule{<:Dual}})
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
        ::Dual{typeof(_foreigncall_)},
        ::Dual{Val{:jl_genericmemory_owner}},
        ::Dual{Val{Any}},
        ::Dual{Tuple{Val{Any}}},
        ::Dual{Val{0}},
        ::Dual{Val{:ccall}},
        a::Dual{<:Memory},
    )
        return zero_dual(ccall(:jl_genericmemory_owner, Any, (Any,), primal(a)))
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

# This rule is potentially unnecessary if fixes are made elsewhere,
# but currently fixes differentiating through zero_tangent_internal for Arrays.
@zero_derivative MinimalCtx Tuple{typeof(zero_tangent),Any}

@static if VERSION < v"1.11-"
    @generated function frule!!(
        ::Dual{typeof(_foreigncall_)},
        ::Dual{Val{:jl_alloc_array_1d}},
        ::Dual{Val{Vector{P}}},
        ::Dual{Tuple{Val{Any},Val{Int}}},
        ::Dual{Val{0}},
        ::Dual{Val{:ccall}},
        ::Dual{Type{Vector{P}}},
        n::Dual{Int},
        args::Vararg{Dual},
    ) where {P}
        T = tangent_type(P)
        return quote
            _n = primal(n)
            y = ccall(:jl_alloc_array_1d, Vector{$P}, (Any, Int), Vector{$P}, _n)
            dy = ccall(:jl_alloc_array_1d, Vector{$T}, (Any, Int), Vector{$T}, _n)
            return Dual(y, dy)
        end
    end
    @generated function frule!!(
        ::Dual{typeof(_foreigncall_)},
        ::Dual{Val{:jl_alloc_array_2d}},
        ::Dual{Val{Matrix{P}}},
        ::Dual{Tuple{Val{Any},Val{Int},Val{Int}}},
        ::Dual{Val{0}},
        ::Dual{Val{:ccall}},
        ::Dual{Type{Matrix{P}}},
        m::Dual{Int},
        n::Dual{Int},
        args::Vararg{Dual},
    ) where {P}
        T = tangent_type(P)
        return quote
            _m, _n = primal(m), primal(n)
            y = ccall(:jl_alloc_array_2d, Matrix{$P}, (Any, Int, Int), Matrix{$P}, _m, _n)
            dy = ccall(:jl_alloc_array_2d, Matrix{$T}, (Any, Int, Int), Matrix{$T}, _m, _n)
            return Dual(y, dy)
        end
    end
    @generated function frule!!(
        ::Dual{typeof(_foreigncall_)},
        ::Dual{Val{:jl_alloc_array_3d}},
        ::Dual{Val{Array{P,3}}},
        ::Dual{Tuple{Val{Any},Val{Int},Val{Int},Val{Int}}},
        ::Dual{Val{0}},
        ::Dual{Val{:ccall}},
        ::Dual{Type{Array{P,3}}},
        l::Dual{Int},
        m::Dual{Int},
        n::Dual{Int},
        args::Vararg{Dual},
    ) where {P}
        T = tangent_type(P)
        return quote
            _l, _m, _n = primal(l), primal(m), primal(n)
            y = ccall(
                :jl_alloc_array_3d,
                Array{$P,3},
                (Any, Int, Int, Int),
                Array{$P,3},
                _l,
                _m,
                _n,
            )
            dy = ccall(
                :jl_alloc_array_3d,
                Array{$T,3},
                (Any, Int, Int, Int),
                Array{$T,3},
                _l,
                _m,
                _n,
            )
            return Dual(y, dy)
        end
    end
end
