function foo(x)
    y = 0.0
    try
        if x > 0
            error("")
        end
        y = x
    catch
        y = 2x
    end
    return y
end

# `y` is unassigned at `try` entry; the `catch` reads the exception and may rethrow it.
function try_rethrow(x)
    local y
    try
        y = 2x
        x > 1 && error("")
        x > 0 && throw(DomainError(x))
    catch e
        x > 2 && rethrow(e)
        e isa ErrorException && rethrow()
        x > 0.7 && return e.val
    end
    return y
end

# Helpers for the world-advance staleness test below (issue #1218).
# `stale_fwd_lazy` uses LazyFRule; `stale_fwd_dyn` uses DynamicFRule.
stale_fwd_inner(x) = Float32(x) * 2.0f0
@noinline stale_fwd_callee(x) = stale_fwd_inner(x)
# Two `:invoke` levels: one for the pinned rebuild, one for the rules that rebuild itself
# constructs, which predicted at the current world until they were given the pinned one.
@noinline stale_fwd_mid(x) = stale_fwd_callee(x)
stale_fwd_lazy(x) = stale_fwd_mid(x)
const STALE_FWD_FNS = Function[stale_fwd_mid]
stale_fwd_dyn(x) = (STALE_FWD_FNS[1])(x)

@noinline refined_fwd_inner(x) =
    sizeof(x) == sizeof(typeof(x)) ? x : Base.inferencebarrier(x)
@noinline refined_fwd_outer(x) = refined_fwd_inner(x)
refined_fwd(x) = refined_fwd_outer(x)

# Hide the callee to exercise dynamic rule caching.
fwd_cache_dyn(x) = Base.inferencebarrier(sin)(x)::Float64 + x

# A rule builds a constant's V once, so every read must reconcile it with the global's value.
module FwdChangedGlobals
mutable struct Params
    scale::Float64
end
mutable struct Box
    array::Any
end
const params = Params(3.0)
const ref = Ref([3.0])
const box = Box([3.0])
const anyarray = Any[3.0]
const dict = IdDict{Symbol,Any}(:a => 3.0)
const tup = Ref((3.0, 4.0))
const vector = [3.0]
const anyvector = Any[3.0]
const anyref = Ref(Any[3.0])
const anytuple = (Any[3.0],)
const dicttyped = Dict(:a => 3.0)
const memref = Ref(VERSION >= v"1.11-rc4" ? Memory{Any}([3.0]) : Any[3.0])
read_params(x) = x * params.scale
read_ref(x) = x * ref[][end]
read_box(x) = x * box.array[end]
read_any(x) = x * sum(anyarray[1])
read_dict(x) = x * get(dict, :z, 1.0)
read_tup(x) = x * sum(tup[])
read_sum(x) = x * sum(vector)
read_anyvector(x) = x * sum(anyvector)
read_anyref(x) = x * sum(anyref[])
read_anytuple(x) = x * sum(anytuple[1])
read_dicttyped(x) = x * dicttyped[:a]
read_memref(x) = x * memref[][end]
set_rehash!(d, v) = (d[:a]=v; Base.rehash!(d, 16Int(v)))
# Past 32 fields a read refreshes a tuple in groups and a struct field by field.
@eval struct Wide
    $([:($(Symbol(:f, i))::Float64) for i in 1:40]...)
end
wide(v) = ntuple(i -> i == 40 ? v : 3.0, 40)
const widetuple = Ref(wide(3.0))
const widestruct = Ref(Wide(wide(3.0)...))
read_widetuple(x) = x * widetuple[][40]
read_widestruct(x) = x * widestruct[].f40
struct Optional
    r::Any
    Optional() = new()
    Optional(r) = new(r)
end
mutable struct MutableOptional
    r::Any
    MutableOptional() = new()
end
const optional = Ref(Optional())
const mutopt = Ref(MutableOptional())
read_optional(x) = (u=optional[]; isdefined(u, :r) ? x * u.r : 0.0)
read_mutopt(x) = (m=mutopt[]; isdefined(m, :r) ? x * m.r : 0.0)
end

# WeakRefs expose premature collection of primal and partials storage without
# dereferencing stale pointers.
const GC_PRESERVE_OWNERS = Ref((WeakRef(nothing), WeakRef(nothing)))
gc_preserve_storage(x) = @static VERSION >= v"1.11-" ? x.ref.mem : x
# The partials of an `NDualArray` live in one block whose parent vector owns the storage.
function gc_preserve_partials(v)
    gc_preserve_storage(getfield(getfield(v, :partials_block), :parent))
end
function gc_preserve_observe(x)
    GC_PRESERVE_OWNERS[] = (
        WeakRef(gc_preserve_storage(x)), WeakRef(gc_preserve_storage(x))
    )
    return x
end
Mooncake.@is_primitive DefaultCtx ForwardMode Tuple{
    typeof(gc_preserve_observe),Vector{Float64}
}
function Mooncake.frule!!(::Lifted{typeof(gc_preserve_observe),Nw}, x::Lifted) where {Nw}
    GC_PRESERVE_OWNERS[] = (
        WeakRef(gc_preserve_storage(primal(x))), WeakRef(gc_preserve_partials(tangent(x)))
    )
    return x
end
@noinline function gc_preserve_alive(::Ptr{Float64})
    GC.gc(true)
    return map(w -> w.value !== nothing, GC_PRESERVE_OWNERS[])
end
Mooncake.@zero_derivative DefaultCtx Tuple{typeof(gc_preserve_alive),Ptr{Float64}}
function gc_preserve_probe(x)
    a = gc_preserve_observe(copy(x))
    return GC.@preserve a gc_preserve_alive(pointer(a))
end

@testset "s2s_forward_mode_ad" begin
    @testset "rule return type after normalisation (#1327)" begin
        for x in (1.0f0, 1.0), debug_mode in (false, true)
            rule = Mooncake.build_frule(refined_fwd, x; debug_mode)
            result = rule(
                Mooncake.zero_lifted(Val(1), refined_fwd), Mooncake.lift(x, one(x))
            )
            @test primal(result) === x
            @test tangent(result, 1) === one(x)
        end
    end

    @testset "GC preservation of primal and tangent storage (issue #1303)" begin
        # Observe collection without dereferencing a potentially stale pointer.
        @test gc_preserve_probe([1.0, 2.0]) == (true, true)
        rule = Mooncake.build_frule(gc_preserve_probe, [1.0, 2.0])
        for _ in 1:2
            result = rule(
                Mooncake.zero_lifted(Val(1), gc_preserve_probe),
                Mooncake.lift([1.0, 2.0], [3.0, 4.0]),
            )
            @test primal(result) == (true, true)
            GC.gc(true)
            @test all(w -> w.value === nothing, GC_PRESERVE_OWNERS[])
        end
    end

    test_cases = collect(enumerate(TestResources.generate_test_functions()))
    @testset "$n - $(_typeof((fx)))" for (n, (int_only, pf, opts, fx...)) in test_cases
        @info "$n: $(_typeof(fx))"
        rng = Xoshiro(123546)
        mode = ForwardMode
        opts isa NamedTuple && get(opts, :mode, mode) !== mode && continue
        skip_chunked = opts isa NamedTuple && get(opts, :skip_chunked, false)
        TestUtils.test_rule(
            rng,
            fx...;
            perf_flag=pf,
            interface_only=int_only,
            is_primitive=false,
            mode,
            skip_chunked,
        )
    end

    @testset "integration testing for invalid global ref errors" begin
        @static if VERSION > v"1.12-"
            @test_throws(
                Mooncake.UnhandledLanguageFeatureException,
                Mooncake.build_frule(Mooncake.TestResources.non_const_global_ref, 5.0)
            )
        end
    end

    # Try try-catch statements.
    @testset "try-catch" begin
        rng = StableRNG(123)
        perf_flag = :none
        interface_only = false
        is_primitive = false
        mode = ForwardMode
        TestUtils.test_rule(rng, foo, 5.0; perf_flag, interface_only, is_primitive, mode)
        TestUtils.test_rule(
            rng, try_rethrow, 0.5; perf_flag, interface_only, is_primitive, mode
        )
        TestUtils.test_rule_throws(rng, try_rethrow, 3.0; err=ErrorException, mode)
        TestUtils.test_rule_throws(rng, try_rethrow, 2.0; err=ErrorException, mode)
        @testset "NaN derivative from a caught exception, width $N" for N in (1, 8)
            rule = Mooncake.build_frule(try_rethrow, 0.8; chunk_size=N)
            f = Mooncake.zero_lifted(Val(N), try_rethrow)
            x = Mooncake.randn_lifted(Val(N), rng, 0.8)
            y = rule(f, x)
            @test all(k -> isnan(tangent(y, k)), 1:N)
        end
    end

    @testset "globals changed between forward calls" begin
        G = FwdChangedGlobals
        call(rule, f, w) = rule(
            Mooncake.zero_lifted(Val(w), f),
            Lifted{Float64,w}(2.0, Mooncake.Nfwd.NDual(2.0, ntuple(_ -> 1.0, w))),
        )
        rules(f) = [(Mooncake.build_frule(f, 2.0; chunk_size=w), w) for w in (1, 8)]
        @testset "$(nameof(f))" for (f, change!) in (
            (G.read_params, v -> G.params.scale = v),
            (G.read_ref, v -> G.ref[] = v == 3.0 ? [v] : [v - 1, v]),
            (G.read_box, v -> G.box.array = v == 3.0 ? [v] : (v,)),
            (G.read_any, v -> G.anyarray[1] = v == 3.0 ? v : [v]),
            (G.read_dict, v -> v == 3.0 ? delete!(G.dict, :z) : (G.dict[:z] = v)),
            (G.read_tup, v -> G.tup[] = (v, 0.0)),
            (G.read_widetuple, v -> G.widetuple[] = G.wide(v)),
            (G.read_widestruct, v -> G.widestruct[] = G.Wide(G.wide(v)...)),
            (G.read_optional, v -> G.optional[] = v == 3.0 ? G.Optional() : G.Optional(v)),
            (
                G.read_mutopt,
                v -> v == 3.0 ? (G.mutopt[] = G.MutableOptional()) : (G.mutopt[].r = v),
            ),
            (G.read_dicttyped, v -> G.set_rehash!(G.dicttyped, v)),
            (G.read_memref, v -> G.memref[] = typeof(G.memref[])(v == 3.0 ? [v] : [0, v])),
        )
            change!(3.0)
            built = rules(f)
            try
                for (rule, w) in built, v in (7.0, 4.0)
                    change!(v)
                    out = call(rule, f, w)
                    @test primal(out) == 2v && all(k -> tangent(out, k) == v, 1:w)
                end
            finally
                change!(3.0)
            end
        end
        @testset "grown $(nameof(f))" for (f, a) in (
            (G.read_sum, G.vector),
            (G.read_anyref, G.anyref[]),
            (G.read_anytuple, G.anytuple[1]),
        )
            resize!(a, 1)
            Mooncake.empty_mooncake_caches!()
            built = rules(f)
            push!(a, 7.0)
            try
                for (rule, w) in built
                    out = call(rule, f, w)
                    @test primal(out) == 2f(1.0) && all(k -> tangent(out, k) == f(1.0), 1:w)
                end
            finally
                resize!(a, 1)
            end
        end
        # A constant's root V is built once, and growing a structural one outgrows it.
        @testset "grown read_anyvector refused" begin
            Mooncake.empty_mooncake_caches!()
            built = rules(G.read_anyvector)
            push!(G.anyvector, 7.0)
            try
                for (rule, w) in built
                    @test_throws "resized outside differentiated code" call(
                        rule, G.read_anyvector, w
                    )
                end
            finally
                resize!(G.anyvector, 1)
            end
        end
    end

    @testset "capture in ReturnNode regression test" begin
        struct RegTestStruct
            x::Vector{Float64}
            RegTestStruct() = new()
        end
        f(x) = RegTestStruct()
        TestUtils.test_rule(
            StableRNG(123), f, 1.0; perf_flag=:none, is_primitive=false, mode=ForwardMode
        )
    end

    # Without the fix the lazy path throws a `convert` MethodError in _build_rule!; both
    # paths must return the build-world result (Float32), not the post-advance (Float64).
    @testset "stale rule build-world after world advance (issue #1218)" begin
        lazy = Mooncake.build_frule(stale_fwd_lazy, 1.5)
        dyn = Mooncake.build_frule(stale_fwd_dyn, 1.5)
        @eval stale_fwd_inner(x::Float64) = x * 2.0  # advance world; tightens callee's type
        lazy_out = Base.invokelatest(
            lazy, Mooncake.zero_lifted(Val(1), stale_fwd_lazy), Mooncake.lift(1.5, 1.0)
        )
        dyn_out = Base.invokelatest(
            dyn, Mooncake.zero_lifted(Val(1), stale_fwd_dyn), Mooncake.lift(1.5, 1.0)
        )
        @test Mooncake.primal(lazy_out) === 3.0f0
        @test Mooncake.primal(dyn_out) === 3.0f0
    end

    # Separate builds must not share mutable DynamicFRule caches (threads / nested AD).
    @testset "cache-hit returns an independent rule copy" begin
        interp = Mooncake.MooncakeInterpreter(ForwardMode)
        sig = Tuple{typeof(fwd_cache_dyn),Float64}
        r1 = Mooncake.build_frule(interp, sig; skip_world_age_check=true)
        r2 = Mooncake.build_frule(interp, sig; skip_world_age_check=true)  # cache HIT
        dyns1 = filter(c -> c isa Mooncake.DynamicFRule, collect(r1.fwd_oc.oc.captures))
        dyns2 = filter(c -> c isa Mooncake.DynamicFRule, collect(r2.fwd_oc.oc.captures))
        # Julia 1.10 resolves the callee without a DynamicFRule capture. On 1.11+,
        # only() also detects regressions that lose the expected capture.
        @static if VERSION >= v"1.11-"
            dyn1 = only(dyns1)
            dyn2 = only(dyns2)
            @test dyn1 !== dyn2
            @test dyn1.cache !== dyn2.cache
        end
    end
end;
