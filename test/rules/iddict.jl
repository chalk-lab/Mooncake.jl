@testset "iddict" begin
    @testset "IdDict tangent functionality" begin
        p = IdDict(true => 5.0, false => 4.0)
        T = IdDict{Bool,Float64}
        TestUtils.test_tangent(sr(123456), p, T; interface_only=false, perf=false)
        TestUtils.test_tangent_splitting(sr(123456), p)
    end
    @testset "Forward lazy lookup and iteration" begin
        function lazy_hit_and_miss(x)
            d = IdDict{Symbol,Float64}()
            inserted = get!(() -> Float32(x^2), d, :a)
            present = get!(() -> error("default evaluated on hit"), d, :a)
            return inserted + present + d[:a]
        end

        function dict_length(x)
            d = IdDict{Symbol,Float64}()
            d[:a] = x
            return length(d) * x^2
        end

        function dict_iteration(x)
            d = IdDict{Symbol,Float64}()
            d[:a] = x^2
            d[:b] = 3x
            return sum(v for (_, v) in d) + sum(values(d))
        end

        function dict_alias(x)
            d = IdDict{Symbol,Vector{Float64}}()
            a = get!(() -> [x], d, :a)
            (_, b), _ = iterate(d)
            b[1] *= x
            return a[1]
        end

        for (f, expected) in (
            (lazy_hit_and_miss, (27.0, 18.0)),
            (dict_length, (9.0, 6.0)),
            (dict_iteration, (36.0, 18.0)),
            (dict_alias, (9.0, 6.0)),
        )
            @testset "$f" begin
                cache = Mooncake.prepare_derivative_cache(f, 3.0)
                @test Mooncake.value_and_derivative!!(
                    cache, (f, Mooncake.NoTangent()), (3.0, 1.0)
                ) == expected
            end
        end
    end
    TestUtils.run_rule_test_cases(StableRNG, Val(:iddict))
end
