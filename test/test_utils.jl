# Registry `throws` cases cannot capture harness assertion failures.
struct OracleTestSet <: Test.AbstractTestSet
    results::Vector{Any}
end
OracleTestSet(description) = OracleTestSet(Any[])
Test.record(ts::OracleTestSet, result) = push!(ts.results, result)
function Test.finish(ts::OracleTestSet)
    parent = Test.get_testset()
    parent isa OracleTestSet && Test.record(parent, ts)
    return ts
end
function oracle_result_count(ts, T)
    sum(ts.results; init=0) do result
        result isa Test.AbstractTestSet && return oracle_result_count(result, T)
        return T isa Type ? result isa T : T(result)
    end
end

# Expose unchecked width-one results and wrong lanes written only into arguments.
_bad_square(x::Float64) = x * x
Mooncake.@is_primitive MinimalCtx ForwardMode Tuple{typeof(_bad_square),Float64}
function Mooncake.frule!!(::Lifted{typeof(_bad_square),N}, x::Lifted{Float64,N}) where {N}
    y = primal(x)^2
    return Lifted{Float64,N}(
        y, Mooncake.Nfwd.NDual{Float64,N}(y, 99 .* tangent(x).partials)
    )
end
_bad_square(x::Mooncake.TestResources.Foo) = x.x^2
Mooncake.@is_primitive MinimalCtx ForwardMode Tuple{
    typeof(_bad_square),Mooncake.TestResources.Foo
}
function Mooncake.frule!!(
    ::Lifted{typeof(_bad_square),N}, x::Lifted{Mooncake.TestResources.Foo,N}
) where {N}
    y = primal(x).x^2
    d = getfield(tangent(x), :fields).x
    return Lifted{typeof(y),N}(
        y, Mooncake.Nfwd.NDual(y, ntuple(_ -> 2 * primal(x).x * d.partials[1], Val(N)))
    )
end
# A second argument, comparable or not, must not switch the lane comparison off.
_bad_square(x::Float64, ::Any) = x * x
Mooncake.@is_primitive MinimalCtx ForwardMode Tuple{typeof(_bad_square),Float64,Any}
function Mooncake.frule!!(
    ::Lifted{typeof(_bad_square),N}, x::Lifted{Float64,N}, ::Lifted
) where {N}
    y = primal(x)^2
    d = tangent(x).partials[1]
    return Lifted{Float64,N}(
        y, Mooncake.Nfwd.NDual{Float64,N}(y, ntuple(_ -> 2 * primal(x) * d, Val(N)))
    )
end
# Store into an unassigned slot, whose seed lanes read equal, broadcasting lane 1.
_bad_setany!(v::Vector{Any}, x::Float64) = (v[1]=x; nothing)
Mooncake.@is_primitive MinimalCtx ForwardMode Tuple{
    typeof(_bad_setany!),Vector{Any},Float64
}
function Mooncake.frule!!(
    ::Lifted{typeof(_bad_setany!),N}, v::Lifted{Vector{Any},N}, x::Lifted{Float64,N}
) where {N}
    primal(v)[1] = primal(x)
    d = tangent(x).partials[1]
    tangent(v)[1] = Mooncake.Nfwd.NDual{Float64,N}(primal(x), ntuple(_ -> d, Val(N)))
    return Mooncake.zero_lifted(Val(N), nothing)
end
_bad_double!(r::Base.RefValue{Float64}) = (r[] *= 2; nothing)
Mooncake.@is_primitive MinimalCtx ForwardMode Tuple{
    typeof(_bad_double!),Base.RefValue{Float64}
}
function Mooncake.frule!!(
    ::Lifted{typeof(_bad_double!),N}, r::Lifted{Base.RefValue{Float64},N}
) where {N}
    primal(r)[] *= 2
    d = getfield(tangent(r), :partials)
    d[] = ntuple(k -> (k == 1 ? 2 : 99) * d[][k], Val(N))
    return Mooncake.zero_lifted(Val(N), nothing)
end

# Wide results of the wrong width, or of a non-canonical forward value.
_bad_wide_width(x::Float64) = x
Mooncake.@is_primitive MinimalCtx ForwardMode Tuple{typeof(_bad_wide_width),Float64}
function Mooncake.frule!!(
    ::Lifted{typeof(_bad_wide_width),N}, x::Lifted{Float64,N}
) where {N}
    N == 1 && return x
    d = Mooncake.Nfwd.NDual(primal(x), (tangent(x).partials..., 0.0))
    return Lifted{Float64,N + 1}(primal(x), d)
end
_bad_wide_vec(x::Float64) = Any[x]
Mooncake.@is_primitive MinimalCtx ForwardMode Tuple{typeof(_bad_wide_vec),Float64}
function Mooncake.frule!!(::Lifted{typeof(_bad_wide_vec),N}, x::Lifted{Float64,N}) where {N}
    p = Any[primal(x)]
    return Lifted{typeof(p),N}(p, N == 1 ? Any[tangent(x)] : [tangent(x)])
end
# A correct rule whose second argument holds the first.
_alias_add!(a, b) = (a[1] += b[1][1]; nothing)
Mooncake.@is_primitive MinimalCtx ForwardMode Tuple{
    typeof(_alias_add!),Vector{Float64},Tuple{Vector{Float64}}
}
function Mooncake.frule!!(::Lifted{typeof(_alias_add!),N}, a::Lifted, b::Lifted) where {N}
    tangent(a)[1] += tangent(b)[1][1]
    return Mooncake.zero_lifted(Val(N), nothing)
end
# A correct rule whose first two arguments may be one direction-free array.
_set1!(a, b, v) = (a[1]=v; nothing)
Mooncake.@is_primitive MinimalCtx ForwardMode Tuple{
    typeof(_set1!),Vector{Vector{Float64}},Vector{Vector{Float64}},Vector{Float64}
}
function Mooncake.frule!!(
    ::Lifted{typeof(_set1!),N}, a::Lifted, b::Lifted, v::Lifted
) where {N}
    primal(a)[1] = primal(v)
    tangent(a)[1] = tangent(v)
    return Mooncake.zero_lifted(Val(N), nothing)
end
# Throws exactly when its arguments share partials.
_shared_partials(a, b) = nothing
Mooncake.@is_primitive MinimalCtx ForwardMode Tuple{
    typeof(_shared_partials),Vector{Float64},Vector{Float64}
}
function Mooncake.frule!!(
    ::Lifted{typeof(_shared_partials),N}, a::Lifted, b::Lifted
) where {N}
    tangent(a) === tangent(b) && throw(ArgumentError("shared partials"))
    return Mooncake.zero_lifted(Val(N), nothing)
end

_bad_array_storage(x::Float64) = Any[x]
Mooncake.@is_primitive MinimalCtx ForwardMode Tuple{typeof(_bad_array_storage),Float64}
function Mooncake.frule!!(
    ::Lifted{typeof(_bad_array_storage),N}, x::Lifted{Float64,N}
) where {N}
    p = _bad_array_storage(primal(x))
    return Lifted{typeof(p),N}(p, N == 1 ? Any[tangent(x)] : Any[])
end

# Repeat an in-place primal update per lane, which only a wide call reveals.
_bad_add!(x::Vector{Float64}, y::Vector{Float64}) = (x .+= y; nothing)
Mooncake.@is_primitive MinimalCtx ForwardMode Tuple{
    typeof(_bad_add!),Vector{Float64},Vector{Float64}
}
function Mooncake.frule!!(
    ::Lifted{typeof(_bad_add!),N},
    x::Lifted{Vector{Float64},N},
    y::Lifted{Vector{Float64},N},
) where {N}
    for k in 1:N
        primal(x) .+= primal(y)
        tangent_view(tangent(x), k) .+= tangent_view(tangent(y), k)
    end
    return Mooncake.zero_lifted(Val(N), nothing)
end
# Return the argument with detached partials.
_bad_scale!(x::Vector{Float64}) = (x .*= 2; x)
Mooncake.@is_primitive MinimalCtx ForwardMode Tuple{typeof(_bad_scale!),Vector{Float64}}
function Mooncake.frule!!(
    ::Lifted{typeof(_bad_scale!),N}, x::Lifted{Vector{Float64},N}
) where {N}
    primal(x) .*= 2
    y = Mooncake.zero_lifted(Val(N), primal(x))
    for k in 1:N
        tangent_view(tangent(x), k) .*= 2
        tangent_view(tangent(y), k) .= tangent_view(tangent(x), k)
    end
    return y
end
# Return the mutable argument with a copy of its scalar partials, detached from it.
_bad_touch(x) = x
Mooncake.@is_primitive MinimalCtx ForwardMode Tuple{
    typeof(_bad_touch),Mooncake.TestResources.TypeStableMutableStruct{Float64}
}
function Mooncake.frule!!(::Lifted{typeof(_bad_touch),N}, x::Lifted) where {N}
    y = Mooncake.zero_lifted(Val(N), primal(x))
    tangent(y).fields = tangent(x).fields
    return y
end
# Detach only at width > 1, which the width-one checks cannot see.
_bad_wide_scale!(x::Vector{Float64}) = _bad_scale!(x)
Mooncake.@is_primitive MinimalCtx ForwardMode Tuple{
    typeof(_bad_wide_scale!),Vector{Float64}
}
function Mooncake.frule!!(
    ::Lifted{typeof(_bad_wide_scale!),N}, x::Lifted{Vector{Float64},N}
) where {N}
    N > 1 && return Mooncake.frule!!(Mooncake.zero_lifted(Val(N), _bad_scale!), x)
    primal(x) .*= 2
    tangent_view(tangent(x), 1) .*= 2
    return x
end
# Return a new primal over the argument's partials.
_bad_copy(x::Vector{Float64}) = copy(x)
Mooncake.@is_primitive MinimalCtx ForwardMode Tuple{typeof(_bad_copy),Vector{Float64}}
function Mooncake.frule!!(
    ::Lifted{typeof(_bad_copy),N}, x::Lifted{Vector{Float64},N}
) where {N}
    y = copy(primal(x))
    t = tangent(x)
    return Lifted{Vector{Float64},N}(y, typeof(t)(y, getfield(t, :partials_block)))
end
_bad_copy(x::Vector{Vector{Float64}}) = copy(x)
Mooncake.@is_primitive MinimalCtx ForwardMode Tuple{
    typeof(_bad_copy),Vector{Vector{Float64}}
}
function Mooncake.frule!!(
    ::Lifted{typeof(_bad_copy),N}, x::Lifted{Vector{Vector{Float64}},N}
) where {N}
    t = tangent(x)
    return Lifted{Vector{Vector{Float64}},N}(copy(primal(x)), vec(reshape(t, 1, length(t))))
end

@testset "test_utils" begin
    @testset "has_equal_data" begin
        @test !has_equal_data(5.0, 4.0)
        @test has_equal_data(5.0, 5.0)
        @test has_equal_data(Float64(NaN), Float64(NaN))
        @test !has_equal_data(5.0, NaN)
        @test has_equal_data(Float64, Float64)
        @test !has_equal_data(Float64, Float32)
        @test has_equal_data(Float64.name, Float64.name)
        @test !has_equal_data(Float64.name, Float32.name)
        @test !has_equal_data(ones(1), ones(2))
        @test !has_equal_data(randn(5), randn(5))
        @test has_equal_data(ones(5), ones(5))
        @test has_equal_data(Base, Base)
        @test !has_equal_data(Base, Core)
        @test has_equal_data(:a, :a)
        @test !has_equal_data(:a, :b)
        @test has_equal_data(GlobalRef(Base, :sin), GlobalRef(Base, :sin))
        @test !has_equal_data(GlobalRef(Base, :sin), GlobalRef(Base, :cos))
        @test !has_equal_data(GlobalRef(Base, :sin), GlobalRef(Core, :sin))
        @test has_equal_data(Complex(5.0, 4.0), Complex(5.0, 4.0))[]
        @test !has_equal_data(Complex(5.0, 4.0), Complex(5.0, 5.0))
        @test !has_equal_data(Diagonal(randn(5)), Diagonal(randn(5)))
        @test has_equal_data(Diagonal(ones(5)), Diagonal(ones(5)))
        @test has_equal_data("hello", "hello")
        @test !has_equal_data("hello", "goodbye")
        @test has_equal_data(
            TypeUnstableMutableStruct(4.0, 5), TypeUnstableMutableStruct(4.0, 5)
        )
        @test !has_equal_data(
            TypeUnstableMutableStruct(4.0, 5), TypeUnstableMutableStruct(4.0, 6)
        )
        @test has_equal_data(TypeUnstableStruct(4.0, 5), TypeUnstableStruct(4.0, 5))
        @test !has_equal_data(TypeUnstableStruct(0.0), TypeUnstableStruct(4.0))
        @test has_equal_data(
            make_circular_reference_struct(), make_circular_reference_struct()
        )
        @test has_equal_data(
            make_indirect_circular_reference_struct(),
            make_indirect_circular_reference_struct(),
        )
        @test has_equal_data(
            make_circular_reference_array(), make_circular_reference_array()
        )
        @test has_equal_data(
            make_indirect_circular_reference_array(),
            make_indirect_circular_reference_array(),
        )
        @test !has_equal_data(
            (s=make_circular_reference_struct(); s.a=1.0; s),
            (t=make_circular_reference_struct(); t.a=2.0; t),
        )
        @test !has_equal_data(
            (a=make_indirect_circular_reference_array(); a[1][1]=1.0; a),
            (b=make_indirect_circular_reference_array(); b[1][1]=2.0; b),
        )
        @test !has_equal_data(
            (s=make_indirect_circular_reference_struct(); s.b.a=1.0; s),
            (t=make_indirect_circular_reference_struct(); t.b.a=2.0; t),
        )
        @test !has_equal_data(
            (a=make_indirect_circular_reference_array(); a[1][1]=1.0; a),
            (b=make_indirect_circular_reference_array(); b[1][1]=2.0; b),
        )

        m = only(methods(sin, (Float64,)))
        @test has_equal_data(m, m)
        # `m.specializations` is a bare `MethodInstance` or an svec with `#undef` slots;
        # `Base.specializations` normalises both.
        mi = first(Base.specializations(m))
        @test has_equal_data(mi, mi)
    end
    @testset "populate_address_map" begin
        @testset "primitive types" begin
            @test isempty(populate_address_map(5.0, 5.0))
            @test isempty(populate_address_map(5, NoTangent()))
        end
        @testset "ComplexF64" begin
            x = ComplexF64(5.0, 4.0)
            dx = zero_tangent(x)
            @test isempty(populate_address_map(x, dx))
        end
        @testset "Array" begin
            m = populate_address_map(randn(2), randn(2))
            @test length(m) == 1

            p = [randn(2), randn(1)]
            t = zero_tangent(p)
            @test length(populate_address_map(p, t)) == 3

            p2 = [p, p]
            t2 = [t, t]
            @test length(populate_address_map(p2, t2)) == 4
            @test_throws AssertionError populate_address_map(
                p2, [zero_tangent(p), zero_tangent(p)]
            )
        end
        @testset "immutable type" begin
            p = TestResources.StructFoo(5.0, randn(2))
            t = zero_tangent(p)
            m = populate_address_map(p, t)
            @test length(m) == 1
        end
        @testset "mutable type" begin
            p = TestResources.MutableFoo(5.0, randn(2))
            t = zero_tangent(p)
            @test length(populate_address_map(p, t)) == 2
        end
        @testset "Tuple" begin
            p = (5.0, randn(3))
            t = zero_tangent(p)
            @test length(populate_address_map(p, t)) == 1

            p2 = (p, p)
            @test_throws AssertionError populate_address_map(
                p2, (zero_tangent(p), zero_tangent(p))
            )

            p = TestResources.MutableFoo(5.0, randn(2))
            p2 = (p, p)
            @test_throws AssertionError populate_address_map(
                p2, (zero_tangent(p), zero_tangent(p))
            )
        end
        @testset "views" begin
            p = view(randn(5, 4), 1:2, 1:3)
            t = zero_tangent(p)
            @test length(populate_address_map(p, zero_tangent(p))) == 1
        end
    end
    if TestUtils._test_mode_filter() in (nothing, ForwardMode)
        @testset "structural forward representations" begin
            captured = @testset OracleTestSet "truncated storage" begin
                TestUtils.test_rule(
                    Xoshiro(1),
                    _bad_array_storage,
                    2.0;
                    mode=ForwardMode,
                    perf_flag=:none,
                    print_results=false,
                )
            end
            @test oracle_result_count(captured, Test.Fail) > 0
            @test oracle_result_count(captured, Test.Error) == 0
            v = tangent(Mooncake.zero_lifted(Val(1), Any[1.0]))
            @test !TestUtils._chunked_v_invariant(reshape([1.0], 1, 1), v)
            for (p, q) in ((Any[1.0], Any[2.0]), (Core.svec(1.0), Core.svec(2.0)))
                @test !TestUtils._chunked_v_invariant((p, q), (v, v))
            end
            p = TestResources.TypeStableMutableStruct{Float64}(1.0, 1.0)
            q = TestResources.TypeStableMutableStruct{Float64}(2.0, 1.0)
            v = tangent(Mooncake.zero_lifted(Val(1), p))
            @test !TestUtils._chunked_v_invariant((p, q), (v, v))
            @static if VERSION >= v"1.11-rc4"
                p = memoryref(Memory{Float64}([1.0]))
                for N in (1, 8)
                    vs = tangent(Mooncake.zero_lifted(Val(N), (p, p.mem)))
                    v = vs[1]
                    @test length(TestUtils._forward_address_map((p, p.mem), vs)) == 1
                    other = tangent(Mooncake.zero_lifted(Val(N), p))
                    @test_throws AssertionError TestUtils._forward_address_map(
                        (p, p), (v, other)
                    )
                    q = memoryref(copy(p.mem))
                    @test_throws AssertionError TestUtils._forward_address_map(
                        (p, q), (v, v)
                    )
                end
            end
            for tuple_cycle in (false, true)
                p = make_circular_reference_struct()
                tuple_cycle && (p.b = (p,))
                TestUtils.test_frule_correctness(
                    Xoshiro(1),
                    Mooncake.zero_lifted(Val(1), identity),
                    Mooncake.randn_lifted(Val(1), Xoshiro(1), p);
                    frule=(f, x) -> x,
                    unsafe_perturb=false,
                )
            end
        end
    end
    if TestUtils._test_mode_filter() in (nothing, ForwardMode)
        @testset "bad in-place forward rules are caught" begin
            captured = @testset OracleTestSet "per-lane primal update" begin
                TestUtils.test_rule(
                    Xoshiro(1),
                    _bad_add!,
                    [1.0, 2.0],
                    [3.0, 4.0];
                    mode=ForwardMode,
                    print_results=false,
                )
            end
            @test oracle_result_count(captured, Test.Fail) > 0
            @test oracle_result_count(captured, Test.Error) == 0
            # The aliasing check asserts outside `@test`, so it records an error.
            captured = @testset OracleTestSet "detached partials" begin
                TestUtils.test_rule(
                    Xoshiro(1),
                    _bad_scale!,
                    [1.0, 2.0];
                    mode=ForwardMode,
                    print_results=false,
                )
            end
            aliasing(r) = r isa Test.Error && occursin("Aliasing not preserved", r.value)
            @test oracle_result_count(captured, aliasing) > 0
            for (f, x) in (
                (_bad_touch, TestResources.TypeStableMutableStruct{Float64}(1.0, 2.0)),
                (_bad_wide_scale!, [1.0, 2.0]),
                (_bad_copy, [1.0, 2.0]),
                (_bad_copy, [[1.0], [2.0]]),
            )
                captured = @testset OracleTestSet "$f" begin
                    TestUtils.test_rule(
                        Xoshiro(1), f, x; mode=ForwardMode, print_results=false
                    )
                end
                @test oracle_result_count(captured, aliasing) > 0
            end
        end
    end
    @testset "address_maps_are_consistent" begin
        f = TestResources.my_setfield!
        x = (TestResources.MutableFoo(5.0, randn(5)), :b, randn(5))
        x̄ = map(zero_tangent, x)
        input_addr_map = populate_address_map(x, x̄)
        f_f̄ = CoDual(f, zero_tangent(f))
        x_x̄ = map(CoDual, x, x̄)
        y_ȳ, _ = Mooncake.rrule!!(f_f̄, x_x̄...)
        z = (x..., primal(y_ȳ))
        z̄ = (x̄..., tangent(y_ȳ))
        @test_throws AssertionError populate_address_map(z, z̄)
    end
    @testset "count_allocs" begin
        # Function form: zero-alloc functions return 0.
        @test TestUtils.count_allocs(identity, 1.0) == 0
        @test TestUtils.count_allocs(+, 1.0, 2.0) == 0
        @test TestUtils.count_allocs(Base.sin, 1.0) == 0
        # Regression: non-isbits arg (heap object). An @noinline barrier would box the
        # array when passing it through the Vararg tuple, causing a spurious allocation
        # on Julia 1.10. The @generated design avoids the barrier entirely.
        @test TestUtils.count_allocs(length, [1, 2, 3]) == 0
        # Regression: Type{T} arg. A plain Vararg method widens Type{Float64} to DataType,
        # causing a spurious boxing allocation on Julia 1.12. The @generated design
        # specialises on element types and preserves the concrete Type{T} parameter.
        @test TestUtils.count_allocs(isbitstype, Float64) == 0
        @test TestUtils.count_allocs(Mooncake.fdata_type, Tuple{Float64}) == 0
        @test TestUtils.count_allocs(Mooncake.fdata_type, Tuple{Vector{Float64}}) == 0
    end
    @testset "max_fd_step kwarg for testing rules" begin
        # log is a primitive in Mooncake, so we wrap it in a lambda to test the derived-rule
        # path. The input 0.005 is close to the boundary of log's domain (x > 0), so we cap
        # the FD step at 1e-3 to avoid perturbing into x ≤ 0.
        TestUtils.test_rule(
            StableRNG(123),
            x -> log(x),
            0.005;
            is_primitive=false,
            print_results=false,
            max_fd_step=1e-3,
        )
    end

    @testset "_deepcopy_all preserves cross-argument aliasing" begin
        # Per-element copies would sever cross-argument aliases before a rule sees them.
        x = [1.0, 2.0]
        c = Mooncake.TestUtils._deepcopy_all((sum, x, x))
        @test c[2] === c[3]
        c[2][1] = 99.0
        @test x[1] == 1.0
        y = [1.0, 2.0]
        d = Mooncake.TestUtils._deepcopy_all((sum, x, y))
        @test d[2] !== d[3]
        # `Module` keeps its carve-out; a tuple-level `deepcopy` would lose it.
        @test Mooncake.TestUtils._deepcopy(Base, IdDict()) === Base
    end
    @testset "test_rule seeds coherent aliases" begin
        seen = Tuple{Bool,Bool}[]
        f = (a, b) -> nothing
        function frule(f, a, b)
            push!(seen, (primal(a) === primal(b), tangent(a) === tangent(b)))
            return Mooncake.zero_lifted(Val(1), nothing)
        end
        x = [1.0]
        TestUtils.test_rule(
            StableRNG(123), f, x, x; frule, mode=ForwardMode, interface_only=true
        )
        @test length(seen) == (TestUtils._test_mode_filter() === ReverseMode ? 0 : 1)
        @test all(p && t for (p, t) in seen)
        empty!(seen)
        d = Mooncake.zero_lifted(Val(1), x)
        TestUtils.test_frule_interface(Mooncake.zero_lifted(Val(1), f), d, d; frule)
        @test seen == [(true, true)]
        empty!(seen)
        z = CoDual(x, [2.0])
        TestUtils.test_rule(
            StableRNG(123), f, z, z; frule, mode=ForwardMode, interface_only=true
        )
        @test length(seen) == (TestUtils._test_mode_filter() === ReverseMode ? 0 : 1)
        @test all(p && t for (p, t) in seen)
        TestUtils.test_rule_throws(
            StableRNG(123), _shared_partials, z, z; msg="shared partials", mode=ForwardMode
        )
        # Every check, finite differences and width-one lane runs included, sees the alias.
        if TestUtils._test_mode_filter() in (nothing, ForwardMode)
            TestUtils.test_rule(StableRNG(123), _alias_add!, x, (x,); mode=ForwardMode)
            A = Vector{Vector{Float64}}(undef, 1)
            TestUtils.test_rule(StableRNG(123), _set1!, A, A, [2.0]; mode=ForwardMode)
            # A pin may share storage only with itself. The refusal is the harness's own,
            # raised while seeding, which a `throws` row cannot express.
            aliased = Any[(z, x)]
            # On 1.10 `deepcopy` gives a reshape its own buffer, so no alias reaches seeding.
            p = Any[1.0]
            VERSION >= v"1.11-rc4" &&
                push!(aliased, (CoDual(p, Any[2.0]), reshape(p, 1, 1)))
            refused(r) = r isa Test.Error && occursin("same `CoDual`", r.value)
            for args in aliased
                captured = @testset OracleTestSet "pinned alias" begin
                    TestUtils.test_rule(
                        StableRNG(123),
                        f,
                        args...;
                        frule,
                        mode=ForwardMode,
                        interface_only=true,
                    )
                end
                @test oracle_result_count(captured, refused) == 1
            end
            @test_throws "same `CoDual`" TestUtils.test_rule_throws(
                StableRNG(123),
                _shared_partials,
                z,
                x;
                msg="shared partials",
                mode=ForwardMode,
            )
        end
    end

    @testset "a pinned tangent spreads over distinct lanes" begin
        # Identical directions would let broadcasting lane 1 pass the per-lane oracle.
        lanes(z, N) = Mooncake.tangent(TestUtils._pin_lanes(Val(N), z))
        p = lanes(CoDual(2.0, 1.5), 8).partials
        @test p[1] == 1.5                      # lane 1 is the pin exactly
        @test length(unique(p)) == 8           # ...and no two lanes agree
        @test lanes(CoDual(2.0, 1.5), 1).partials == (1.5,)
        # Zero pins must still reach BLAS iszero(dα) paths at every width.
        @test all(iszero, lanes(CoDual(2.0, 0.0), 8).partials)
        c = lanes(CoDual(2.0 + 0.0im, 1.0 + 2.0im), 8)
        @test real(c).partials[1] == 1.0
        @test imag(c).partials[1] == 2.0
        @test length(unique(real(c).partials)) == 8
    end

    @testset "lane relevance is decided exactly" begin
        # Tolerance must not erase small nonzero directions when substituting zero seeds.
        @test !TestUtils._lane_reads_equal(3.31826f-4, 6.63652f-4)
        # Zero and non-differentiable reads still qualify as direction-free.
        @test TestUtils._lane_reads_equal(0.0f0, 0.0f0)
        @test TestUtils._lane_reads_equal(
            fill(Mooncake.NoDual(), 3), fill(Mooncake.NoDual(), 3)
        )
    end

    @testset "oracle validation" begin
        # Malformed references must not let a case assert nothing.
        f(x, y) = x * y
        run(o) = TestUtils.test_rule(
            Xoshiro(1),
            f,
            2.0,
            3.0;
            is_primitive=false,
            mode=Mooncake.ForwardMode,
            print_results=false,
            oracle=o,
        )
        for oracle in ((;), (vlaue=6.0,), (value=6.0, extra=1), 6.0)
            @test_throws ArgumentError run(oracle)
        end
        # A value-only reference still validates derivatives by finite differences.
        run((value=6.0,))
        bad_frule(args...) = Lifted{Float64,1}(
            4.0, Mooncake.Nfwd.NDual{Float64,1}(4.0, (0.0,))
        )
        bad_rrule(args...) = (zero_fcodual(4.0), dy -> (NoRData(), 0.0 * dy))
        for (mode, kwargs) in (
            (ForwardMode, (; frule=bad_frule)),
            (ReverseMode, (; rrule=bad_rrule, output_tangent=1.0)),
        )
            TestUtils._test_mode_filter() in (nothing, mode) || continue
            captured = @testset OracleTestSet "partial oracle" begin
                test_rule(
                    Xoshiro(1),
                    x -> x^2,
                    2.0;
                    mode,
                    print_results=false,
                    perf_flag=:none,
                    is_primitive=false,
                    oracle=(value=4.0,),
                    kwargs...,
                )
            end
            @test oracle_result_count(captured, Test.Fail) == 1
            @test oracle_result_count(captured, Test.Error) == 0
        end
        # A reverse `deriv` cannot see an argument's fdata, so it is refused there.
        if TestUtils._test_mode_filter() in (nothing, ReverseMode)
            captured = @testset OracleTestSet "fdata oracle" begin
                test_rule(
                    Xoshiro(1),
                    x -> sum(x),
                    [2.0, 3.0];
                    mode=ReverseMode,
                    is_primitive=false,
                    print_results=false,
                    oracle=(value=5.0, deriv=(NoRData(), NoRData())),
                    output_tangent=1.0,
                )
            end
            refused(r) = r isa Test.Error && occursin("carrying fdata", r.value)
            @test oracle_result_count(captured, refused) == 1
        end
    end

    if TestUtils._test_mode_filter() in (nothing, ForwardMode)
        @testset "chunked lanes are validated" begin
            cycle = Mooncake.MutableDual{NamedTuple{(:next,),Tuple{Any}}}()
            cycle.fields = (next=cycle,)
            @test TestUtils._chunk_lane_checkable(cycle)
            @test !TestUtils._chunk_lane_checkable((cycle, nothing))
            v = tangent(Mooncake.zero_lifted(Val(2), [[1.0], [2.0]]))
            @test TestUtils._chunk_lane_checkable(v)
            for (f, x, chunk_size, skipped) in (
                (_bad_square, (2.0,), 8, 0),
                (_bad_double!, (Ref(1.0),), nothing, 0),
                (_bad_setany!, (Vector{Any}(undef, 1), 2.0), nothing, 0),
                (_bad_square, (Mooncake.TestResources.Foo(2.0),), nothing, 0),
                (_bad_square, (2.0, [[1.0], [2.0]]), nothing, 0),
                (_bad_square, (2.0, TestResources.MutableFoo(2.0)), nothing, 0),
                (_bad_wide_width, (2.0,), 8, 0),
                (_bad_wide_vec, (2.0,), 8, 0),
            )
                captured = @testset OracleTestSet "$f" begin
                    test_rule(
                        Xoshiro(1),
                        f,
                        x...;
                        mode=ForwardMode,
                        chunk_size,
                        print_results=false,
                        perf_flag=:none,
                    )
                end
                @test oracle_result_count(captured, Test.Fail) > 0
                @test oracle_result_count(captured, Test.Error) == 0
                @test oracle_result_count(captured, Test.Broken) == skipped
            end
        end
    end

    if TestUtils._test_mode_filter() in (nothing, ReverseMode)
        @testset "reverse restoration and output seeding" begin
            # Restoring a wrapper's input includes the parent's unused triangle.
            function corrupt_rrule(f, x)
                pb = Mooncake.NoPullback(f, x)
                return zero_fcodual(0.0), dy -> (parent(primal(x))[2, 1]=999.0; pb(dy))
            end
            captured = @testset OracleTestSet "corrupt parent" begin
                test_rule(
                    Xoshiro(1),
                    x -> 0.0,
                    Symmetric([1.0 2.0; 3.0 4.0]);
                    rrule=corrupt_rrule,
                    mode=ReverseMode,
                    print_results=false,
                )
            end
            @test oracle_result_count(captured, Test.Fail) > 0
            # The pullback must receive the output's fdata seed.
            for (deriv, fails) in ((1.0, 0), (0.0, 1))
                captured = @testset OracleTestSet "array output" begin
                    test_rule(
                        Xoshiro(1),
                        x -> [x],
                        2.0;
                        mode=ReverseMode,
                        is_primitive=false,
                        print_results=false,
                        oracle=(value=[2.0], deriv=(NoRData(), deriv)),
                        output_tangent=[1.0],
                    )
                end
                @test oracle_result_count(captured, Test.Fail) == fails
                @test oracle_result_count(captured, Test.Error) == 0
            end
        end
    end

    @testset "forward chunk widths" begin
        # `chunk_size === nothing` is "unspecified", not "pin to 1" — `run_rule_test_cases`
        # passes it for every row, so conflating the two would run every case at width 1.
        @test TestUtils._fwd_widths(false, nothing) == (1, 8)
        @test TestUtils._fwd_widths(true, nothing) == (1,)
        @test TestUtils._fwd_widths(false, 4) == (4,)
        @test TestUtils._fwd_widths(true, 1) == (1,)
        # A pin the path cannot satisfy is refused rather than dropped, end to end.
        for (opts, msg) in (
            ((skip_chunked=true, chunk_size=8), "`skip_chunked=true`"),
            ((interface_only=true, chunk_size=8), "`interface_only=true`"),
            ((chunk_size=0,), "`chunk_size` must be positive"),
            ((chunk_size=-1,), "`chunk_size` must be positive"),
            ((throws=ArgumentError, chunk_size=-1), "`chunk_size` must be positive"),
            ((throws=ArgumentError, skip_chunked=true), "checks only the refusal"),
            ((oracle=(_...) -> true, chunk_size=0), "`chunk_size` must be positive"),
            ((oracle=(_...) -> true, interface_only=true), "function `oracle`"),
        )
            TestUtils._test_throws(ArgumentError, msg) do
                test_rule(Xoshiro(1), sin, 1.0; opts...)
            end
        end
        # A function `oracle` without `mode` runs once, whether or not `TEST_MODE` is set.
        result = test_rule(Xoshiro(1), sin, 1.0; oracle=(_, f, x) -> f(x) == sin(x))
        @test result isa Test.Pass
    end
end
