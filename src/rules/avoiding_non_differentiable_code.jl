# Avoid troublesome bitcast magic -- we can't handle converting from pointer to UInt,
# because we drop the gradient, because the tangent type of integers is NoTangent.
# https://github.com/JuliaLang/julia/blob/9f9e989f241fad1ae03c3920c20a93d8017a5b8f/base/pointer.jl#L282
@is_primitive MinimalCtx Tuple{typeof(Base.:(+)),Ptr,Integer}
@is_primitive MinimalCtx Tuple{typeof(Base.:(-)),Ptr,Integer}
@inline function frule!!(
    f::Lifted{<:Union{typeof(+),typeof(-)},Nw},
    x::Lifted{P,Nw,PointerDual{Nw}},
    y::Lifted{<:Integer},
) where {Nw,P<:Ptr}
    op, n = primal(f), primal(y)
    v = tangent(x)
    T = eltype(P)
    # An odd source marks partials laid out like the primal, so a byte offset carries over.
    offset =
        if iszero(n) ||
            all(==(C_NULL), v.lanes) ||
            isodd(v.source) ||
            v.source === _pointer_source(NoDual) ||
            v.source === _pointer_source(NoTangent)
            n
        elseif v.source === _pointer_source(dual_type(Val(Nw), T))
            stride = Base.elsize(Vector{T})
            !Base.isbitsunion(T) && stride > 0 && iszero(rem(n, stride)) || throw(
                ArgumentError("Forward-mode pointer offsets must span whole elements.")
            )
            div(n, stride) * Base.elsize(Vector{dual_type(Val(Nw), T)})
        else
            # Re-typed and object storage have no known dual stride.
            throw(
                ArgumentError(
                    "Forward-mode pointer offsets through re-typed or object storage " *
                    "cannot locate the partials. Use reverse mode.",
                ),
            )
        end
    lanes = map(d -> d == C_NULL ? d : op(d, offset), v.lanes)
    return Lifted{P,Nw}(op(primal(x), n), PointerDual(lanes, v))
end
function rrule!!(f::CoDual{typeof(Base.:(+))}, x::CoDual{<:Ptr}, y::CoDual{<:Integer})
    dx = tangent(x)
    return CoDual(primal(x) + primal(y), dx == C_NULL ? dx : dx + primal(y)),
    NoPullback(f, x, y)
end
function rrule!!(f::CoDual{typeof(Base.:(-))}, x::CoDual{<:Ptr}, y::CoDual{<:Integer})
    dx = tangent(x)
    return CoDual(primal(x) - primal(y), dx == C_NULL ? dx : dx - primal(y)),
    NoPullback(f, x, y)
end

@zero_derivative MinimalCtx Tuple{typeof(randn),AbstractRNG,Vararg}
@zero_derivative MinimalCtx Tuple{typeof(string),Vararg}
@zero_derivative MinimalCtx Tuple{Type{Symbol},Vararg}
@zero_derivative MinimalCtx Tuple{Type{Float64},Any,RoundingMode}
@zero_derivative MinimalCtx Tuple{Type{Float32},Any,RoundingMode}
@zero_derivative MinimalCtx Tuple{Type{Float16},Any,RoundingMode}
@zero_derivative MinimalCtx Tuple{typeof(==),Type,Type}

# Primitive only if `f` cannot write to anything with a derivative, captured or iterated.
function _is_primitive(
    ::Type{DefaultCtx}, ::Type{<:Mode}, ::Type{T}
) where {T<:Tuple{typeof(count),Any,Any}}
    T isa DataType || return false
    _, F, X = T.parameters
    E = X <: Union{StridedArray,BitArray} ? eltype(X) : X
    R = Union{Regex,Base.RegexMatchIterator}
    return all(P -> P <: R || fdata_type(tangent_type(P)) === NoFData, (F, E))
end
frule!!(c::Lifted{typeof(count)}, f::Lifted, x::Lifted) = zero_derivative(c, f, x)
rrule!!(c::CoDual{typeof(count)}, f::CoDual, x::CoDual) = zero_adjoint(c, f, x)

# Logging: String-related primitive rules
using Base: getindex, getproperty
using Base.Threads: Atomic
using Mooncake: zero_fcodual, MinimalCtx, @is_primitive, NoPullback, CoDual
using Base.CoreLogging: LogLevel, handle_message, invokelatest
import Base.CoreLogging as CoreLogging

# Rule for accessing an Atomic{T}-wrapped Integer with Base.getindex, since deriving a rule
# results in encountering an Atomic->Int address bitcast followed by an LLVM atomic load call.
@zero_derivative MinimalCtx Tuple{typeof(getindex),Atomic{I}} where {I<:Integer}

# Some Base String-related rrules:
@zero_derivative MinimalCtx Tuple{typeof(print),Vararg}
@zero_derivative MinimalCtx Tuple{typeof(println),Vararg}
@zero_derivative MinimalCtx Tuple{typeof(show),Vararg}
@zero_derivative MinimalCtx Tuple{typeof(normpath),String}

# Separate kwargs and non-kwargs Base.sprint rules are required. Julia compilation only gives a
# common lowered IR for any Base.sprint calls. Refer to issue #558 and PR
# https://github.com/chalk-lab/Mooncake.jl/pull/659 for another sneaky appearance of this
# problem + fix.
@zero_derivative MinimalCtx Tuple{typeof(sprint),Vararg}
@zero_derivative MinimalCtx Tuple{typeof(Core.kwcall),NamedTuple,typeof(sprint),Vararg}

# Base.CoreLogging @logmsg related primitives.
@zero_derivative MinimalCtx Tuple{
    typeof(Base._replace_init),String,Tuple{Pair{String,String}},Int64
}
@zero_derivative MinimalCtx Tuple{
    typeof(CoreLogging.current_logger_for_env),LogLevel,Symbol,Module
}
@zero_derivative MinimalCtx Tuple{
    typeof(Core._call_latest),
    typeof(Base.CoreLogging.shouldlog),
    Any,
    LogLevel,
    Module,
    Symbol,
    Symbol,
}

# On 1.12+, @invokelatest uses Base.invokelatest/invokelatest_gr, not Core._call_latest.
@static if VERSION < v"1.12-"
    @zero_derivative MinimalCtx Tuple{
        typeof(Core._call_latest),
        typeof(CoreLogging.handle_message),
        Any,
        Base.CoreLogging.LogLevel,
        String,
        Module,
        Symbol,
        Symbol,
        String,
        Int64,
    }
end

# Package loading internals; also needed for extension code paths.
@zero_derivative MinimalCtx Tuple{Type{Base.PkgId},Module}
@zero_derivative MinimalCtx Tuple{typeof(Base.get_extension),Base.PkgId,Symbol}

@static if VERSION ≥ v"1.12-"
    @zero_derivative MinimalCtx Tuple{typeof(Base.fixup_stdlib_path),String}
    @zero_derivative MinimalCtx Tuple{
        typeof(CoreLogging.handle_message_nothrow),
        Any,
        CoreLogging.LogLevel,
        String,
        Module,
        Symbol,
        Symbol,
        String,
        Int64,
    }
    @zero_derivative MinimalCtx Tuple{
        typeof(Core.kwcall),NamedTuple,typeof(CoreLogging.handle_message_nothrow),Vararg
    }
end

# The kwargs variant is dead on 1.12+ for the same reason.
@static if VERSION < v"1.12-"
    @zero_derivative(
        MinimalCtx,
        Tuple{
            typeof(Core._call_latest),
            typeof(Core.kwcall),
            NamedTuple,
            typeof(CoreLogging.handle_message),
            Any,
            Base.CoreLogging.LogLevel,
            String,
            Module,
            Symbol,
            Symbol,
            String,
            Int64,
        }
    )
end

function hand_written_rule_test_cases(rng_ctor, ::Val{:avoiding_non_differentiable_code})
    _x = Ref(5.0)
    _dx = Ref(4.0)
    _ptrs = CoDual(
        bitcast(Ptr{Float64}, pointer_from_objref(_x)),
        bitcast(Ptr{Float64}, pointer_from_objref(_dx)),
    )
    test_cases = vcat(
        Any[
            # Rules to avoid pointer type conversions.
            (true, :stability_and_allocs, (skip_chunked=true,), +, _ptrs, 2),
            (true, :stability_and_allocs, (skip_chunked=true,), -, _ptrs, 2),
            # Rules for handling Atomic read operations.
            (false, :stability_and_allocs, nothing, getindex, Atomic{Int64}(rand(1:100))),
            (false, :stability_and_allocs, nothing, getindex, Atomic{Int32}(rand(1:100))),
            (false, :stability_and_allocs, nothing, getindex, Atomic{Int16}(rand(1:100))),
        ],

        # Rules in order to avoid introducing determinism.
        reduce(
            vcat,
            map([Xoshiro(1), TaskLocalRNG()]) do rng
                return Any[
                    (true, :stability_and_allocs, nothing, randn, rng),
                    (true, :stability, nothing, randn, rng, 2),
                    (true, :stability, nothing, randn, rng, 3, 2),
                ]
            end,
        ),
        (false, :stability_and_allocs, nothing, count, isfinite, view([1.0, -2.0], 1:2)),

        # Rules to make string-related functionality work properly.
        (false, :stability, nothing, string, 'H'),
        (false, :stability, nothing, Base.normpath, "/home/user/../folder/./file.txt"),
        (
            false,
            :stability,
            nothing,
            Base._replace_init,
            "hello world",
            ("hello" => "hi",),
            1,
        ),

        # non-kwargs sprint rule test
        (false, :stability, nothing, sprint, show, "Testing sprint"),

        # Rules to make Symbol-related functionality work properly.
        (false, :stability_and_allocs, nothing, Symbol, "hello"),
        (false, :stability_and_allocs, nothing, Symbol, UInt8[1, 2]),

        # Julia Base functions have type stability issues in version 1.12
        (
            false,
            VERSION >= v"1.12-" ? :none : :stability_and_allocs,
            nothing,
            Float64,
            π,
            RoundDown,
        ),
        (
            false,
            VERSION >= v"1.12-" ? :none : :stability_and_allocs,
            nothing,
            Float64,
            π,
            RoundUp,
        ),
        (
            true,
            VERSION >= v"1.12-" ? :none : :stability_and_allocs,
            nothing,
            Float32,
            π,
            RoundDown,
        ),
        (
            true,
            VERSION >= v"1.12-" ? :none : :stability_and_allocs,
            nothing,
            Float32,
            π,
            RoundUp,
        ),

        # F16 works fine even in 1.12
        (true, :stability_and_allocs, nothing, Float16, π, RoundDown),
        (true, :stability_and_allocs, nothing, Float16, π, RoundUp),
    )
    memory = Any[_x, _dx]
    return test_cases, memory
end

function derived_rule_test_cases(rng_ctor, ::Val{:avoiding_non_differentiable_code})
    function testloggingmacro1(x)
        @warn "Testing @warn macro"
    end

    function testloggingmacro2(x)
        @info "Testing @info macro"
    end

    function testloggingmacro3(x)
        @error "Testing @error macro"
    end

    function testloggingmacro4(x)
        @debug "Testing @debug macro"
    end

    function testloggingmacro5(x; kw1=rand(1:100))
        @info "Testing @info macro with kwargs" x kw1
    end

    # Base.sprint kwargs rule test
    function testloggingmacro6(x)
        return sprint(show, x; context=nothing)
    end

    function testloggingmacro7(x)
        return repr(x; context=nothing)
    end

    function testloggingmacro8(x)
        return repr(x)
    end

    function testloggingmacro9(x)
        @show x
    end

    function count_prints(x)
        n = 0.0
        s = sprint(io -> foreach(e -> (n += 1.0; print(io, e)), 1:3))
        return x * n * length(s)
    end

    function read_printed(io, s, x)
        seekstart(io)
        print(io, s)
        return x * io.data[100]
    end

    test_cases = vcat(
        Any[
            # `count` callbacks that write to a captured or an iterated `Ref`.
            (
                false,
                :none,
                nothing,
                x -> (r=Ref(x); count(_ -> (r[] *= 2; true), 1:2); r[]),
                5.0,
            ),
            (
                false,
                :none,
                nothing,
                x -> (r=Ref(x); count(e -> (e[] *= 2; true), [r]); r[]),
                5.0,
            ),
            (false, :none, (mode=ForwardMode,), x -> x * count(r"a", "banana"), 5.0),

            # Package loading internals: Module can't be deepcopied, so test via closures
            # that capture the module and take a differentiable Float64 arg instead.
            (false, :none, nothing, (x) -> (Base.PkgId(Base); x), 1.0),
            (
                false,
                :none,
                nothing,
                (x) -> (Base.get_extension(Base.PkgId(Base), :GenericTestExt); x),
                1.0,
            ),

            # Tests for Base.CoreLogging, @show macros and string related functions.
            (false, :none, nothing, (x) -> print(x), "Testing print"),
            (false, :none, nothing, (x) -> println(x), "Testing println"),
            (false, :none, nothing, (x) -> show(x), "Testing show"),
            (false, :none, nothing, testloggingmacro1, rand(1:100)),
            (false, :none, nothing, testloggingmacro2, rand(1:100)),
            (false, :none, nothing, testloggingmacro3, rand(1:100)),
            (false, :none, nothing, testloggingmacro4, rand(1:100)),
            (false, :none, nothing, testloggingmacro5, rand(1:100)),
            (false, :none, nothing, testloggingmacro6, rand(1:100)),
            (false, :none, nothing, testloggingmacro7, rand(1:100)),
            (false, :none, nothing, testloggingmacro8, rand(1:100)),
            (false, :none, nothing, testloggingmacro9, rand(1:100)),

            # Reads after a zero-derivative call must see the state it changed.
            (false, :none, nothing, count_prints, 2.0),
            (true, :none, (mode=ForwardMode,), read_printed, IOBuffer(), "a"^100, 2.0),
        ],
    )
    return test_cases, Any[]
end
