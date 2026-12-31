module MooncakeStatisticsExt

using Mooncake: Mooncake, @mooncake_overlay
using Statistics: Statistics

# The promotion closure in `mean` hides scalar rules for `f`.
@mooncake_overlay function Statistics._mean(
    f::F, A::Array{<:Union{AbstractFloat,Complex}}, dims::Dims
) where {F,Dims}
    isempty(A) && return sum(f, A; dims) / 0
    n = dims isa Colon ? length(A) : mapreduce(i -> size(A, i), *, unique(dims); init=1)
    x1 = f(first(A)) / 1
    T = Base.promote_op(Mooncake.scalarrule_internal, F, eltype(A))
    g = T <: Tuple{typeof(x1),Any} ? f : x -> Statistics._mean_promote(x1, f(x))
    y = sum(g, A; dims)
    return dims isa Colon ? y / n : (y ./= n)
end

end
