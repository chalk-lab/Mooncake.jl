"""
    primal_ir(interp::MooncakeInterpreter, sig::Type{<:Tuple}; normalize=true)::IRCode

!!! warning
    This is not part of the public interface of Mooncake. As such, it may change as
    part of a non-breaking release of the package.

Get the `Core.Compiler.IRCode` associated to `sig`. Roughly equivalent to
`Base.code_ircode_by_type(sig; interp)`.

Unlike `fwd_ir` and `rvs_ir`, this function does not attempt to derive a reverse rule.

# Keyword Arguments
- `normalize::Bool`: if `true` (default), apply Mooncake's IR normalisation pass so the
    returned IR matches what the AD pipeline uses internally. Set to `false` to skip
    normalisation, which allows inspection of primal IR for functions containing code that
    Mooncake cannot normalise (e.g. `llvmcall`, unsupported intrinsics).

For example, if you wanted to get the IR associated to the call `map(sin, randn(10))`, you
could do one of the following calls:
```jldoctest; setup = :(using Mooncake)
julia> using Mooncake: primal_ir, get_interpreter, ReverseMode

julia> primal_ir(get_interpreter(ReverseMode), Tuple{typeof(map), typeof(sin), Vector{Float64}}) isa Core.Compiler.IRCode
true
julia> primal_ir(get_interpreter(ReverseMode), typeof((map, sin, randn(10)))) isa Core.Compiler.IRCode
true
```
"""
function primal_ir(interp::MooncakeInterpreter, sig::Type{<:Tuple}; normalize=true)::IRCode
    return @lock MOONCAKE_INFERENCE_LOCK _primal_ir(interp, sig; normalize)
end

function _primal_ir(interp::MooncakeInterpreter, sig::Type{<:Tuple}; normalize=true)::IRCode
    ir, _ = lookup_ir(interp, sig)
    @static if VERSION > v"1.12-"
        # Pin to one world so verify_ir's GlobalRef check passes; see `set_valid_world!`.
        ir = set_valid_world!(ir, interp.world)
    end
    normalize || return ir
    _, spnames = is_vararg_and_sparam_names(sig)
    return normalise!(
        ir, spnames; preserve_gc=interp isa MooncakeInterpreter{<:Any,ForwardMode}
    )
end

"""
    dual_ir(
        sig::Type{<:Tuple};
        interp=get_interpreter(), debug_mode::Bool=false, do_inline::Bool=true,
    )

!!! warning
    This is not part of the public interface of Mooncake. As such, it may change as
    part of a non-breaking release of the package.


Generate the `Core.Compiler.IRCode` used to perform forwards-mode AD. Take a look
at how `build_frule` makes use of `generate_dual_ir` to see exactly how this is used in
practice.

For example, if you wanted to get the IR associated to forwards-mode AD for the call
`map(sin, randn(10))`, you could do either of the following:
```jldoctest; setup = :(using Mooncake)
julia> Mooncake.dual_ir(Tuple{typeof(map), typeof(sin), Vector{Float64}}) isa Core.Compiler.IRCode
true
julia> Mooncake.dual_ir(typeof((map, sin, randn(10)))) isa Core.Compiler.IRCode
true
```

# Arguments
- `sig::Type{<:Tuple}`: the signature of the call to be differentiated.

# Keyword Arguments
- `interp`: the interpreter to use to obtain the primal IR.
- `debug_mode::Bool`: whether the generated IR should make use of Mooncake's debug mode.
- `do_inline::Bool`: whether to apply an inlining pass prior to returning the ir generated
    by this function. This is `true` by default, but setting it to `false` can sometimes be
    helpful if you need to understand what function calls are generated in order to perform
    AD, before lots of it gets inlined away.
"""
function dual_ir(
    sig::Type{<:Tuple};
    interp=get_interpreter(ForwardMode),
    debug_mode::Bool=false,
    do_inline::Bool=true,
)
    return generate_dual_ir(interp, sig; debug_mode, do_inline)[1]
end

"""
    fwd_ir(
        sig::Type{<:Tuple};
        interp=get_interpreter(), debug_mode::Bool=false, do_inline::Bool=true
    )::IRCode

!!! warning
    This is not part of the public interface of Mooncake. As such, it may change as
    part of a non-breaking release of the package.

Generate the `Core.Compiler.IRCode` used to construct the forwards-pass of reverse-mode AD.
Take a look at how `build_rrule` makes use of `generate_ir` to see exactly how this is used
in practice.

For example, if you wanted to get the IR associated to the forwards pass for the call
`map(sin, randn(10))`, you could do either of the following:
```jldoctest; setup = :(using Mooncake)
julia> Mooncake.fwd_ir(Tuple{typeof(map), typeof(sin), Vector{Float64}}) isa Core.Compiler.IRCode
true
julia> Mooncake.fwd_ir(typeof((map, sin, randn(10)))) isa Core.Compiler.IRCode
true
```

# Arguments
- `sig::Type{<:Tuple}`: the signature of the call to be differentiated.

# Keyword Arguments
- `interp`: the interpreter to use to obtain the primal IR.
- `debug_mode::Bool`: whether the generated IR should make use of Mooncake's debug mode.
- `do_inline::Bool`: whether to apply an inlining pass prior to returning the ir generated
    by this function. This is `true` by default, but setting it to `false` can sometimes be
    helpful if you need to understand what function calls are generated in order to perform
    AD, before lots of it gets inlined away.
"""
function fwd_ir(
    sig::Type{<:Tuple};
    interp=get_interpreter(ReverseMode),
    debug_mode::Bool=false,
    do_inline::Bool=true,
)::IRCode
    return generate_ir(interp, sig; debug_mode, do_inline).fwd_ir
end

"""
    rvs_ir(
        sig::Type{<:Tuple};
        interp=get_interpreter(), debug_mode::Bool=false, do_inline::Bool=true
    )::IRCode

!!! warning
    This is not part of the public interface of Mooncake. As such, it may change as
    part of a non-breaking release of the package.

Generate the `Core.Compiler.IRCode` used to construct the reverse-pass of reverse-mode AD.
Take a look at how `build_rrule` makes use of `generate_ir` to see exactly how this is used
in practice.

For example, if you wanted to get the IR associated to the reverse pass for the call
`map(sin, randn(10))`, you could do either of the following:
```jldoctest; setup = :(using Mooncake)
julia> Mooncake.rvs_ir(Tuple{typeof(map), typeof(sin), Vector{Float64}}) isa Core.Compiler.IRCode
true
julia> Mooncake.rvs_ir(typeof((map, sin, randn(10)))) isa Core.Compiler.IRCode
true
```

# Arguments
- `sig::Type{<:Tuple}`: the signature of the call to be differentiated.

# Keyword Arguments
- `interp`: the interpreter to use to obtain the primal IR.
- `debug_mode::Bool`: whether the generated IR should make use of Mooncake's debug mode.
- `do_inline::Bool`: whether to apply an inlining pass prior to returning the ir generated
    by this function. This is `true` by default, but setting it to `false` can sometimes be
    helpful if you need to understand what function calls are generated in order to perform
    AD, before lots of it gets inlined away.
"""
function rvs_ir(
    sig::Type{<:Tuple};
    interp=get_interpreter(ReverseMode),
    debug_mode::Bool=false,
    do_inline::Bool=true,
)::IRCode
    return generate_ir(interp, sig; debug_mode, do_inline).rvs_ir
end
