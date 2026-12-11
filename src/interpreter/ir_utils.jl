#
# Shared IR primitives, used by both modes and by `ir_utils` itself. They live here, not with
# the reverse-mode working IR in `reverse_mode.jl`, because both mode files are loaded after
# this one.
#

const _id_count::Dict{Int,Int32} = Dict{Int,Int32}()

"""
    ID()

An `ID` (read: unique name) is just a wrapper around an `Int32`. Uniqueness is ensured via a
global counter, which is incremented each time that an `ID` is created.

This counter can be reset using `seed_id!` if you need to ensure deterministic `ID`s are
produced, in the same way that seed for random number generators can be set.
"""
struct ID
    id::Int32
    function ID()
        current_thread_id = Threads.threadid()
        id_count = get(_id_count, current_thread_id, Int32(0))
        _id_count[current_thread_id] = id_count + Int32(1)
        return new(id_count)
    end
end

Base.copy(id::ID) = id

"""
    seed_id!()

Set the global counter used to ensure ID uniqueness to 0. This is useful when you want to
ensure determinism between two runs of the same function which makes use of `ID`s.

This is akin to setting the random seed associated to a random number generator globally.
"""
function seed_id!()
    return global _id_count[Threads.threadid()] = 0
end

"""
    const InstVector = Vector{NewInstruction}

Note: the `CC.NewInstruction` type is used to represent instructions because it has the
correct fields. While it is only used to represent new instructions in `Core.Compiler`, it
is used to represent all instructions in the working-IR layer.
"""
const InstVector = Vector{NewInstruction}

"""
    new_inst(stmt, type=Any, flag=CC.IR_FLAG_REFINED; noinline=false)::NewInstruction

Create a `NewInstruction` with fields:
- `stmt` = `stmt`
- `type` = `type`
- `info` = `CC.NoCallInfo()`
- `line` = `Int32(1)`
- `flag` = `flag`, with `CC.IR_FLAG_NOINLINE` added when `noinline=true`
"""
function new_inst(
    @nospecialize(stmt),
    @nospecialize(type)=Any,
    flag=CC.IR_FLAG_REFINED;
    noinline::Bool=false,
)
    noinline && (flag |= CC.IR_FLAG_NOINLINE)
    return NewInstruction(stmt, type, CC.NoCallInfo(), Int32(1), flag)
end

"""
    __line_numbers_to_block_numbers!(insts::Vector{Any}, cfg::CC.CFG)

Converts any edges in `GotoNode`s, `GotoIfNot`s, `PhiNode`s, and `:enter` expressions which
refer to line numbers into references to block numbers. The `cfg` provides the information
required to perform this conversion.

For context, `CodeInfo` objects have references to line numbers, while `IRCode` uses
block numbers.

This code is copied over directly from the body of `Core.Compiler.inflate_ir!`.
"""
function __line_numbers_to_block_numbers!(insts::Vector{Any}, cfg::CC.CFG)
    for i in eachindex(insts)
        stmt = insts[i]
        if isa(stmt, GotoNode)
            insts[i] = GotoNode(CC.block_for_inst(cfg, stmt.label))
        elseif isa(stmt, GotoIfNot)
            insts[i] = GotoIfNot(stmt.cond, CC.block_for_inst(cfg, stmt.dest))
        elseif isa(stmt, PhiNode)
            insts[i] = PhiNode(
                Int32[CC.block_for_inst(cfg, Int(edge)) for edge in stmt.edges], stmt.values
            )
        elseif Meta.isexpr(stmt, :enter)
            stmt.args[1] = CC.block_for_inst(cfg, stmt.args[1]::Int)
            insts[i] = stmt
        end
    end
    return insts
end

stmt_field_name() = @static VERSION < v"1.11" ? :inst : :stmt

"""
    stmt(ir::CC.InstructionStream)

Get the field containing the instructions in `ir`. This changed name in 1.11 from `inst` to
`stmt`.
"""
stmt(ir::CC.InstructionStream) = CC.getfield(ir, stmt_field_name())

"""
    stmt(x::CC.Instruction)

Get the statement from `x`. This field changed name in 1.11 from `inst` to `stmt`.
"""
stmt(x::CC.Instruction) = CC.getindex(x, stmt_field_name())

set_stmt!(ir::IRCode, ssa::SSAValue, a) = set_ir!(ir, ssa, stmt_field_name(), a)

get_ir(ir::IRCode, idx::SSAValue) = CC.getindex(ir, idx)
get_ir(ir::IRCode, idx::SSAValue, name::Symbol) = CC.getindex(get_ir(ir, idx), name)

"""

"""
function set_ir!(ir::IRCode, idx::SSAValue, name::Symbol, value)
    return CC.setindex!(CC.getindex(ir, idx), value, name)
end

function replace_call!(ir, idx::SSAValue, new_call)
    set_ir!(ir, idx, :inst, new_call)
    set_ir!(ir, idx, :type, Any)
    set_ir!(ir, idx, :info, CC.NoCallInfo())
    set_ir!(ir, idx, :flag, CC.IR_FLAG_REFINED)
    return nothing
end

"""
    ircode(
        inst::Vector{Any},
        argtypes::Vector{Any},
        sptypes::Vector{CC.VarState}=CC.VarState[],
    ) -> IRCode

Constructs an instance of an `IRCode`. This is useful for constructing test cases with known
properties.

No optimisations or type inference are performed on the resulting `IRCode`, so that
the `IRCode` contains exactly what is intended by the caller. Please make use of
`infer_types!` if you require the types to be inferred.

Edges in `PhiNode`s, `GotoIfNot`s, and `GotoNode`s found in `inst` must refer to lines (as
in `CodeInfo`). In the `IRCode` returned by this function, these line references are
translated into block references.
"""
function ircode(
    insts::Vector{Any}, argtypes::Vector{Any}, sptypes::Vector{CC.VarState}=CC.VarState[]
)
    cfg = CC.compute_basic_blocks(insts)
    insts = __line_numbers_to_block_numbers!(insts, cfg)
    stmts = __insts_to_instruction_stream(insts)
    @static if VERSION > v"1.12-"
        linetable = CC.DebugInfoStream(nothing, CC.DebugInfo(:Mooncake), length(insts))
    else
        linetable = [CC.LineInfoNode(Mooncake, :ircode, :ir_utils, Int32(1), Int32(0))]
    end
    meta = Expr[]
    return CC.IRCode(stmts, cfg, linetable, argtypes, meta, CC.VarState[])
end

"""
    __insts_to_instruction_stream(insts::Vector{Any})

Produces an instruction stream whose
- `stmt` (v1.11 and up) / `inst` (v1.10) field is `insts`,
- `type` field is all `Any`,
- `info` field is all `Core.Compiler.NoCallInfo`,
- `line` field is all `Int32(1)`, and
- `flag` field is all `Core.Compiler.IR_FLAG_REFINED`.

As such, if you wish to ensure that your `IRCode` prints nicely, you should ensure that its
linetable field has at least one element.
"""
function __insts_to_instruction_stream(insts::Vector{Any})
    n = length(insts)
    @static if VERSION > v"1.12-"
        lineinfo = Int32[]
        for _ in 1:n
            push!(lineinfo, 1, 0, 0)
        end
    else
        lineinfo = ones(Int32, n)
    end
    return CC.InstructionStream(
        insts,
        Any[Any for _ in 1:n],
        CC.CallInfo[CC.NoCallInfo() for _ in 1:n],
        lineinfo,
        fill(CC.IR_FLAG_REFINED, n),
    )
end

"""
    infer_ir!(ir::IRCode) -> IRCode

Runs type inference on `ir`, which mutates `ir`, and returns it.

Note: the compiler will not infer the types of anything where the corrsponding element of
`ir.stmts.flag` is not set to `Core.Compiler.IR_FLAG_REFINED`. Nor will it attempt to refine
the type of the value returned by a `:invoke` expressions. Consequently, if you find that
the types in your IR are not being refined, you may wish to check that neither of these
things are happening.
"""
function infer_ir!(ir::IRCode)
    return __infer_ir!(ir, CC.NativeInterpreter(), __get_toplevel_mi_from_ir(ir, Mooncake))
end

# Given some IR, generates a MethodInstance suitable for passing to infer_ir!, if you don't
# already have one with the right argument types. Credit to @oxinabox:
# https://gist.github.com/oxinabox/cdcffc1392f91a2f6d80b2524726d802#file-example-jl-L54
function __get_toplevel_mi_from_ir(ir, _module::Module)
    mi = ccall(:jl_new_method_instance_uninit, Ref{Core.MethodInstance}, ())
    mi.specTypes = Tuple{map(CC.widenconst, ir.argtypes)...}
    mi.def = _module
    return mi
end

# Run type inference and constant propagation on the ir. Credit to @oxinabox:
# https://gist.github.com/oxinabox/cdcffc1392f91a2f6d80b2524726d802#file-example-jl-L54
function __infer_ir!(ir, interp::CC.AbstractInterpreter, mi::CC.MethodInstance)
    @static if VERSION >= v"1.12-"
        nargs = length(ir.argtypes) - 1
        # For now, we always set isva to false, as it doesn't seem to be used
        # by inference. In the future we could pass it from the callsites of
        # optimise_ir! down to here if needed.
        isva = false
        propagate_inbounds = true
        spec_info = CC.SpecInfo(nargs, isva, propagate_inbounds, nothing)
        max_world = min_world = world = get_inference_world(interp)
        # Julia 1.14 (JuliaLang/julia#61714) dropped the redundant `world` argument -- it is
        # now always taken from `get_inference_world(interp)`, which is what we were
        # passing anyway.
        @static if VERSION >= v"1.14-"
            irsv = CC.IRInterpretationState(
                interp, spec_info, ir, mi, ir.argtypes, min_world, max_world
            )
        else
            irsv = CC.IRInterpretationState(
                interp, spec_info, ir, mi, ir.argtypes, world, min_world, max_world
            )
        end
        rt = CC.ir_abstract_constant_propagation(interp, irsv)
    else
        method_info = CC.MethodInfo(true, nothing)#=propagate_inbounds=#
        min_world = world = get_inference_world(interp)
        max_world = Base.get_world_counter()
        irsv = CC.IRInterpretationState(
            interp, method_info, ir, mi, ir.argtypes, world, min_world, max_world
        )
        rt = CC._ir_abstract_constant_propagation(interp, irsv)
    end
    return ir
end

# Julia 1.10 reprocess_instruction! lacks Upsilon/PhiC handling and can replace refined
# Upsilons with QuoteNodes, failing PhiC verification. Leave both untouched.
@static if VERSION < v"1.11"
    function CC.reprocess_instruction!(
        interp::BugPatchInterpreter,
        idx::Int,
        bb::Union{Int,Nothing},
        @nospecialize(inst),
        @nospecialize(typ),
        irsv::CC.IRInterpretationState,
    )
        inst isa Union{UpsilonNode,PhiCNode} && return false
        return @invoke CC.reprocess_instruction!(
            interp::CC.AbstractInterpreter, idx, bb, inst, typ, irsv
        )
    end
end

# In automatically generated code, it is meaningless to include code coverage effects.
# Moreover, it seems to cause some serious inference problems. Consequently, it makes sense
# to remove such effects before optimising IRCode.
function __strip_coverage!(ir::IRCode)
    for n in eachindex(stmt(ir.stmts))
        if Meta.isexpr(stmt(ir.stmts)[n], :code_coverage_effect)
            stmt(ir.stmts)[n] = nothing
        end
    end
    return ir
end

"""
    optimise_ir!(ir::IRCode, show_ir=false)

Run a fairly standard optimisation pass on `ir`. If `show_ir` is `true`, displays the IR
to `stdout` at various points in the pipeline -- this is sometimes useful for debugging.
"""
function optimise_ir!(ir::IRCode; show_ir=false, do_inline=true, interp=nothing)
    if show_ir
        println("Pre-optimization")
        display(ir)
        println()
    end
    CC.verify_ir(ir)
    ir = __strip_coverage!(ir)
    ir = CC.compact!(ir)
    @static if VERSION ≥ v"1.14-"
        # 1.14 inlines the callee body that inference recorded at the call site, not the
        # one in `interp`'s cache, so infer with `interp` to keep its primitives as calls.
        infer_interp = isnothing(interp) ? CC.NativeInterpreter() : interp
    elseif VERSION ≥ v"1.13-"
        infer_interp = CC.NativeInterpreter()
    else
        # 319 -- see patch_for_319.jl for context
        infer_interp = BugPatchInterpreter()
    end
    local_interp = isnothing(interp) ? infer_interp : interp
    mi = __get_toplevel_mi_from_ir(ir, @__MODULE__)
    ir = __infer_ir!(ir, infer_interp, mi)
    if show_ir
        println("Post-inference")
        display(ir)
        println()
    end
    inline_state = CC.InliningState(local_interp)
    CC.verify_ir(ir)
    if do_inline
        ir = CC.ssa_inlining_pass!(ir, inline_state, true)#=propagate_inbounds=#
        ir = CC.compact!(ir)
    end
    ir = __strip_coverage!(ir)
    ir = CC.sroa_pass!(ir, inline_state)

    @static if VERSION < v"1.11-"
        ir = CC.adce_pass!(ir, inline_state)
    else
        ir, _ = CC.adce_pass!(ir, inline_state)
    end

    ir = CC.compact!(ir)
    # CC.verify_ir(ir, true, false, CC.optimizer_lattice(local_interp))
    @static if VERSION > v"1.12-"
        CC.verify_linetable(ir.debuginfo, length(ir.stmts), true)
    else
        CC.verify_linetable(ir.linetable, true)
    end
    if show_ir
        println("Post-optimization")
        display(ir)
        println()
    end
    return ir
end

# Handles difference between 1.10 and 1.11.
get_matches(x::CC.MethodLookupResult) = x.matches
get_matches(x::Vector{Any}) = x

"""
    lookup_ir(
        interp::AbstractInterpreter,
        sig_or_mi::Union{Type{<:Tuple}, Core.MethodInstance},
    )::Tuple{IRCode, T}

Get the unique IR associated to `sig_or_mi` under `interp`. Throws `ArgumentError`s if
there is no code found, or if more than one `IRCode` instance returned. On Julia 1.14,
global accesses through `Core.BindingPartition`s are rewritten into `GlobalRef`-based forms.

Returns a tuple containing the `IRCode` and its return type.
"""
function lookup_ir(
    interp::CC.AbstractInterpreter, tt::Type{<:Tuple}; optimize_until=nothing
)
    matches = CC.findall(tt, CC.method_table(interp))
    asts = []
    for match in get_matches(matches.matches)
        match = match::Core.MethodMatch
        @static if VERSION < v"1.11-"
            meth = Base.func_for_method_checked(match.method, tt, match.sparams)
            (code, ty) = CC.typeinf_ircode(
                interp, meth, match.spec_types, match.sparams, optimize_until
            )
        else
            (code, ty) = Core.Compiler.typeinf_ircode(interp, match, optimize_until)
        end
        if code === nothing
            push!(asts, match.method => Any)
        else
            push!(asts, globalrefs_from_partitions!(code) => ty)
        end
    end
    if isempty(asts)
        msg =
            "No methods found for signature: $tt.\n" *
            "\n" *
            "This is often caused by accidentally trying to get Mooncake.jl to " *
            "differentiate a call (directly or indirectly) which does not exist. For " *
            "example, defining\n" *
            "\n" *
            "f(x::Float64) = sin(x)\n" *
            "build_rrule(Tuple{typeof(f), Int})\n" *
            "\n" *
            "would cause this error, because there are no methods of `f` which accept " *
            "an `Int` argument."
        throw(ArgumentError(msg))
    elseif length(asts) > 1
        throw(ArgumentError("More than one method found for signature $tt."))
    end
    return only(asts)
end

function lookup_ir(
    interp::CC.AbstractInterpreter, mi::Core.MethodInstance; optimize_until=nothing
)
    ir, ty = CC.typeinf_ircode(interp, mi.def, mi.specTypes, mi.sparam_vals, optimize_until)
    return globalrefs_from_partitions!(ir), ty
end

function lookup_ir(::CC.AbstractInterpreter, mc::MistyClosure; optimize_until=nothing)
    return globalrefs_from_partitions!(mc.ir[]), return_type(mc.oc)
end

globalrefs_from_partitions!(ir) = ir
@static if isdefined(Core, :getglobal_partition)
    # JuliaLang/julia#62452 (Julia 1.14) lets optimised IR access globals through
    # `Core.BindingPartition`s and `Core.*global_partition` builtins. Rewrite reads, writes and
    # definedness checks into the forms earlier Julia versions produce, which the rest of
    # Mooncake handles. Replace constant partitions in value position by their values, as the
    # verifier now rejects most `GlobalRef`s there.
    function globalrefs_from_partitions!(ir::IRCode)
        insts = stmt(ir.stmts)
        for n in eachindex(insts)
            insts[n] = partition_operands(globalref_stmt(insts[n]))
        end
        return ir
    end
    function globalref_stmt(@nospecialize(inst))
        inst isa Core.BindingPartition && return Base.partition_owner(inst).globalref
        if Meta.isexpr(inst, :(=)) && inst.args[1] isa Core.BindingPartition
            return global_call(:setglobal!, inst.args[1], inst.args[2])
        end
        Meta.isexpr(inst, :call) || return inst
        f = __get_arg(inst.args[1])
        if f === Core.getglobal_partition # (gr, partition, order)
            gr, order = inst.args[2].value, inst.args[4]
            order == QuoteNode(:unordered) && return gr # as for a `GlobalRef` read
            ord = order == QuoteNode(:monotonic) ? () : (order,) # `getglobal`'s default
            return Expr(
                :call, GlobalRef(Core, :getglobal), gr.mod, QuoteNode(gr.name), ord...
            )
        elseif f === Core.setglobal_partition # (partition, value[, order])
            return global_call(:setglobal!, inst.args[2].value, inst.args[3:end]...)
        elseif f === Core.isdefinedglobal_partition # (partition, order)
            return global_call(:isdefined, inst.args[2].value, inst.args[3])
        end
        return inst
    end
    function global_call(f::Symbol, p::Core.BindingPartition, args...)
        gr = Base.partition_owner(p).globalref
        return Expr(:call, GlobalRef(Core, f), gr.mod, QuoteNode(gr.name), args...)
    end
    function partition_operands(@nospecialize(x))
        if x isa Core.BindingPartition
            Base.is_defined_const_binding(Base.binding_kind(x)) || return globalref_stmt(x)
            return CC.quoted(Base.partition_restriction(x))
        end
        # Recurse into all `Expr` args to also reach `:foreigncall` library tuples.
        x isa Expr && return Expr(x.head, map(partition_operands, x.args)...)
        # Other nodes (`PhiNode`, `PiNode`, `ReturnNode`, ...) only hold leaf operands.
        urs = CC.userefs(x)
        for ur in urs
            ur[] isa Core.BindingPartition && (ur[] = partition_operands(ur[]))
        end
        return urs[]
    end
end

@static if VERSION > v"1.12-"
    """
        set_valid_world!(ir::IRCode, world::UInt)::IRCode

    (1.12+ only)
    Create a shallow copy of the given IR code, with its `valid_worlds` field updated
    to a single valid world. This allows the compiler to perform more inlining.

    In particular, if the IR comes from say a function `f` which makes a call to another
    function `g` which only got defined after `f`, then at the min_world when `f` was
    defined, `g` was not available yet. If we restrict the IR to a world where `g` is
    available then `g` can be inlined.

    Pinning to a single world is also a precondition for `normalise!`: it lets
    `CC.verify_ir`'s partitioned-binding const check accept the IR's GlobalRefs without
    rewriting them. This is why every rule-build entry point calls `set_valid_world!`
    immediately after `lookup_ir`, before `normalise!`.

    Will error if `world` is not in the existing `valid_worlds` of `ir`.
    """
    function set_valid_world!(ir::IRCode, world::UInt)
        if world ∉ ir.valid_worlds
            error("World $world is not valid for this IRCode: $(ir.valid_worlds).")
        end
        return CC.IRCode(
            ir.stmts,
            ir.cfg,
            ir.debuginfo,
            ir.argtypes,
            ir.meta,
            ir.sptypes,
            CC.WorldRange(world, world),
        )
    end
end

return_type(::Core.OpaqueClosure{A,B}) where {A,B} = B

"""
    is_unreachable_return_node(x::ReturnNode)

Determine whehter `x` is a `ReturnNode`, and if it is, if it is also unreachable. This is
purely a function of whether or not its `val` field is defined or not.
"""
is_unreachable_return_node(x::ReturnNode) = !isdefined(x, :val)
is_unreachable_return_node(x) = false

"""
    UnhandledLanguageFeatureException(message::String)

An exception used to indicate that some aspect of the Julia language which AD cannot handle
has been encountered.
"""
struct UnhandledLanguageFeatureException <: Exception
    msg::String
end

"""
    unhandled_feature(msg::String)

Throw an `UnhandledLanguageFeatureException` with message `msg`.
"""
unhandled_feature(msg::String) = throw(UnhandledLanguageFeatureException(msg))

# `with`/`@with` enter a scope through an `EnterNode`, which reverse mode reports as try/catch
# and forward mode fails inside the handler of; refuse it here with a clear message.
function check_scopedvalue_entry(ir::IRCode)
    @static if VERSION >= v"1.11-"
        for inst in stmt(ir.stmts)
            if inst isa Core.EnterNode && isdefined(inst, :scope)
                throw_scopedvalue_error()
            end
        end
    end
    return nothing
end

"""
    replace_uses_with!(stmt, def::Union{Argument, SSAValue}, val)

Replace all uses of `def` with `val` in the single statement `stmt`.
Note: this function is highly incomplete, really only working correctly for a specific
function in `ir_normalisation.jl`. You probably do not want to use it.
"""
function replace_uses_with!(stmt, def::Union{Argument,SSAValue}, val)
    if stmt isa Expr
        stmt.args = Any[arg === def ? val : arg for arg in stmt.args]
        return stmt
    elseif stmt isa GotoIfNot
        if stmt.cond === def
            @assert val isa Bool
            return GotoIfNot(val, stmt.dest)
        else
            return stmt
        end
    else
        return stmt
    end
end

"""
    characterised_used_ssas(stmts::Vector{Any})::Vector{Bool}

For each statement in `stmts`, determine whether the SSAValue that it corresponds to has
any uses in the other statements. In particular, if `SSAValue(n)` has any uses in `stmts`,
the `n`th element of the returned `Vector{Bool}` will be `true`, and `false` otherwise.

This function will usually be applied to the `stmts` field of an `CC.InstructionStream`.
"""
function characterised_used_ssas(stmts::Vector{Any})::Vector{Bool}
    is_used = fill(false, length(stmts))
    for stmt in stmts

        # Manually written-out iteration to avoid Core.Compiler type piracy.
        urs = CC.userefs(stmt)
        v = CC.iterate(urs)
        while v !== nothing
            (use_ref, state) = v
            use = CC.getindex(use_ref)
            if use isa SSAValue
                is_used[use.id] = true
            end
            v = CC.iterate(urs, state)
        end
    end
    return is_used
end
