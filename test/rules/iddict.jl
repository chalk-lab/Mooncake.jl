@testset "iddict" begin
    @testset "IdDict tangent functionality" begin
        p = IdDict(true => 5.0, false => 4.0)
        T = IdDict{Bool,Float64}
        TestUtils.test_tangent(sr(123456), p, T; interface_only=false, perf=false)
        TestUtils.test_tangent_splitting(sr(123456), p)
        # Keys sharing an array must share its partials.
        arr = [1.0, 2.0]
        TestUtils.test_lifted(
            sr(123456), IdDict{Symbol,Any}(:a => 5.0, :x => arr, :y => arr)
        )
    end
    @testset "Forward lazy insertion and values" begin
        function get_and_collect(x)
            d = IdDict{Symbol,Vector{Float64}}()
            @assert get!(() -> x, d, :found) === x
            y = get!(() -> error("default called on a hit"), d, :found)
            @assert y === x
            get!(() -> 2x, d, :other)
            return sum(v -> sum(abs2, v), collect(values(d))) + sum(y)
        end
        function get_and_convert(x)
            d = IdDict{Symbol,Float64}()
            return get!(() -> x^2, d, :key) + d[:key]
        end
        x, dx = [1.2, -0.8], [0.4, -0.1]
        for (f, p, dp, expected, deriv) in (
            (get_and_collect, x, dx, 5sum(abs2, x) + sum(x), 10sum(x .* dx) + sum(dx)),
            (get_and_convert, 0.5f0, 0.75f0, 0.5, 1.5),
        )
            cache = Mooncake.prepare_derivative_cache(f, p)
            value, tangent = Mooncake.value_and_derivative!!(
                cache, (f, NoTangent()), (p, dp)
            )
            @test value ≈ expected
            @test tangent ≈ deriv
        end
    end
    TestUtils.run_rule_test_cases(StableRNG, Val(:iddict))
end
