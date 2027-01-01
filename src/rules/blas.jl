# Like BLAS and LAPACK, the rules here and in `lapack.jl` assume outputs overlap no operand.

function blas_name(name::Symbol)
    return (BLAS.USE_BLAS64 ? Symbol(name, "64_") : name, Symbol(BLAS.libblastrampoline))
end

function _trans(flag, mat)
    flag === 'T' && return transpose(mat)
    flag === 'C' && return adjoint(mat)
    flag === 'N' && return mat
    throw(error("Unrecognised flag $flag"))
end

function _blas_flag(x)
    flag = primal(x)
    'a' <= flag <= 'z' &&
        throw(ArgumentError("lowercase BLAS/LAPACK flag '$flag' is unsupported"))
    return flag
end

function tri!(A, u::Char, d::Char)
    return u == 'L' ? tril!(A, d == 'U' ? -1 : 0) : triu!(A, d == 'U' ? 1 : 0)
end

const BlasRealFloat = Union{Float32,Float64}
const BlasComplexFloat = Union{ComplexF32,ComplexF64}

# `view(x, a:b)` for an `Array` `x` of any dimensionality: a linear-index view reshapes
# its parent, and reshaping an `Array` yields an `Array`.
const ContiguousSubVector{P} = SubArray{P,1,Vector{P},Tuple{UnitRange{Int}},true}

# `StridedArray` admits `AbstractGPUArray <: DenseArray`; scalar loops and `arrayify` need
# `Array` or `Memory` storage, so rules on this type leave other dense arrays to the stdlib.
const _CPUDenseArray = @static VERSION < v"1.11-" ? Array : Union{Array,Memory}
const _CPUContiguousArray = Union{
    _CPUDenseArray,Base.StridedFastContiguousSubArray{T,N,<:_CPUDenseArray} where {T,N}
}
const _CPUReinterpretArray =
    Base.StridedReinterpretArray{T,N,<:_CPUContiguousArray} where {T,N}
const _CPUReshapedArray = Base.StridedReshapedArray{
    T,N,<:Union{_CPUContiguousArray,_CPUReinterpretArray}
} where {T,N}
const _CPUStridedArray{T,N} = Union{
    Array{T,N},
    Base.StridedSubArray{
        T,N,<:Union{_CPUDenseArray,_CPUReinterpretArray,_CPUReshapedArray}
    },
    _CPUReinterpretArray{T,N},
    _CPUReshapedArray{T,N},
}

_fields(x::Tangent) = x.fields
_fields(x::FData) = x.data

# Stands in for a wrapper's tangent in `arrayify`, which then rebuilds the primal's wrappers
# around `f(leaf)`, `leaf` being the slot of the innermost array.
struct LeafMap{N,F,V}
    f::F
    rep::V
end
LeafMap{N}(f::F, rep::V) where {N,F,V} = LeafMap{N,F,V}(f, rep)
@inline _fields(d::LeafMap{N}) where {N} = map(v -> LeafMap{N}(d.f, v), d.rep.fields)

const TangentOrFData = Union{Tangent,FData,LeafMap{<:Any,<:Any,<:ImmutableDual}}

"""
    arrayify(x::CoDual{<:AbstractArray{<:BlasFloat}})

Return the primal field of `x`, and convert its fdata into an array of the same type as the
primal. This operation is not guaranteed to be possible for all array types, but seems to be
possible for all array types of interest so far.

## Convention

Every `arrayify` overload preserves the wrapper type: the returned tangent is always wrapped
in the same concrete type as the primal (e.g. `Diagonal` → `Diagonal`, `Adjoint` → `Adjoint`,
`Symmetric` → `Symmetric`).
The exception is a unit-triangular primal: its tangent is a lazy strict-triangle view, not
wrapped in the primal's type, that reads zeros outside the strict triangle, writes through
to the original storage inside it, and throws on a nonzero store outside it. A wrapper over
a unit-triangular parent keeps its outer type but wraps that view, so its parent type
changes (e.g. `UpperTriangular{T,<:StrictTriangle}`). Rules that need to write into the
tangent in-place must account for whether the wrapper supports `setindex!`; if it does not
(e.g. `Symmetric`), a dedicated helper should extract the backing store (see
`_accum_sym_logdet!`).

For a forward slot `x::Lifted`, `arrayify(x)` returns the primal and the `N`-tuple of its
lanes, each as `tangent_view(x, k)` gives it.

`matrixify(x_dx)` and `viewify` are thin wrappers built on top of `arrayify` and share the
same convention.
"""
function arrayify(
    x::CoDual{A}
) where {
    A<:Union{AbstractArray{<:Union{BlasFloat,HalfFloat}},Ptr{<:Union{IEEEFloat,BlasFloat}}}
}
    return arrayify(primal(x), tangent(x))
end
function arrayify(
    x::A, dx::A
) where {
    A<:Union{Array{<:Union{BlasFloat,HalfFloatOrComplex}},Ptr{<:Union{IEEEFloat,BlasFloat}}}
}
    dx isa Ptr && _check_tangent_ptr(dx)
    return x, dx
end
# The wrapper methods accept any element type: the method for the innermost array decides.
function arrayify(x::Diagonal, dx::TangentOrFData)
    _, _dx = arrayify(x.diag, _fields(dx).diag)
    return x, Diagonal(_dx)
end
@inline function arrayify(x::SubArray, dx::TangentOrFData)
    _, _dx = arrayify(x.parent, _fields(dx).parent)
    # Not the `SubArray` constructor: over a lane, which is a view itself, it would nest.
    return x, view(_dx, x.indices...)
end
function arrayify(x::ReshapedArray{P,B,C,D}, dx::TangentOrFData) where {P,B,C,D}
    _, _dx = arrayify(x.parent, _fields(dx).parent)
    return x, ReshapedArray{P,B,typeof(_dx),D}(_dx, x.dims, x.mi)
end
function arrayify(x::Base.ReinterpretArray{T,N,S,A,R}, dx::TangentOrFData) where {T,N,S,A,R}
    _, _dx = arrayify(x.parent, _fields(dx).parent)
    return x, R ? reinterpret(reshape, T, _dx) : reinterpret(T, _dx)
end
struct StrictTriangle{T,A<:AbstractMatrix{T},U} <: AbstractMatrix{T}
    data::A
end
function StrictTriangle(a::AbstractMatrix{T}, ::Val{U}) where {T,U}
    StrictTriangle{T,typeof(a),U}(a)
end
Base.size(a::StrictTriangle) = size(a.data)
Base.dataids(a::StrictTriangle) = Base.dataids(a.data)
Base.parent(a::StrictTriangle) = a.data
function Base.unaliascopy(a::StrictTriangle{T,A,U}) where {T,A,U}
    return StrictTriangle(Base.unaliascopy(a.data), Val(U))
end
Base.@propagate_inbounds function Base.getindex(
    a::StrictTriangle{T,A,U}, i::Int, j::Int
) where {T,A,U}
    @boundscheck checkbounds(a, i, j)
    return (U ? i < j : i > j) ? a.data[i, j] : zero(T)
end
# Keep the throw out of line: inlined into `setindex!`, it boxes callers' temporary views.
@noinline function _strict_triangle_write_error()
    throw(ArgumentError("cannot write a nonzero direction outside the strict triangle"))
end
Base.@propagate_inbounds function Base.setindex!(
    a::StrictTriangle{T,A,U}, v, i::Int, j::Int
) where {T,A,U}
    @boundscheck checkbounds(a, i, j)
    if U ? i < j : i > j
        a.data[i, j] = v
    else
        iszero(v) || _strict_triangle_write_error()
    end
    return a
end

function arrayify(x::Tx, dx::TangentOrFData) where {Tx<:LinearAlgebra.AbstractTriangular}
    _, _dx = arrayify(x.data, _fields(dx).data)
    x isa UnitUpperTriangular && return x, StrictTriangle(_dx, Val(true))
    x isa UnitLowerTriangular && return x, StrictTriangle(_dx, Val(false))
    # Not `Tx(_dx)`: a unit-triangular `x.data` has a `StrictTriangle` tangent.
    return x, Base.typename(Tx).wrapper(_dx)
end
function arrayify(x::Symmetric, dx::TangentOrFData)
    _, _dx = arrayify(x.data, _fields(dx).data)
    return x, Symmetric(_dx, Symbol(x.uplo))
end
function arrayify(x::Hermitian{T}, dx::TangentOrFData) where {T}
    # Pullbacks fold a cotangent into the stored triangle without the conjugation that a
    # complex `T` needs.
    T <: Real || dx isa LeafMap || return invoke(arrayify, Tuple{Any,Any}, x, dx)
    _, _dx = arrayify(x.data, _fields(dx).data)
    return x, Hermitian(_dx, Symbol(x.uplo))
end
function arrayify(x::Adjoint, dx::TangentOrFData)
    _, _dx = arrayify(x.parent, _fields(dx).parent)
    return x, adjoint(_dx)
end
function arrayify(x::Transpose, dx::TangentOrFData)
    _, _dx = arrayify(x.parent, _fields(dx).parent)
    return x, transpose(_dx)
end

@static if VERSION >= v"1.11-rc4"
    arrayify(x::A, dx::A) where {A<:Memory{<:Union{IEEEFloat,BlasFloat}}} = (x, dx)
end

function arrayify(x::A, dx::DA) where {A,DA}
    msg =
        "Encountered unexpected array type in `Mooncake.arrayify`. This error is likely " *
        "due to a call to a BLAS or LAPACK function with an array type that " *
        "Mooncake has not been told about. A new method of `Mooncake.arrayify` is needed." *
        " Please open an issue at " *
        "https://github.com/chalk-lab/Mooncake.jl/issues . " *
        "It should contain this error message and the associated stack trace.\n\n" *
        "Array type: $A\n\nTangent/FData type: $DA."
    return error(msg)
end

@inline function arrayify(x::Lifted{<:AbstractArray,N}) where {N}
    return primal(x), ntuple(k -> tangent_view(x, k), Val(N))
end
# Without the inlining here, on `_fields` and on `SubArray`, a `dot` of views is 15% slower.
@inline function arrayify(x::DenseArray, dx::LeafMap{N}) where {N}
    return x, @inline dx.f(Lifted{typeof(x),N}(x, dx.rep))
end

@inline _map_leaf(f, x::Lifted) = f(x)
@inline function _map_leaf(f, x::Lifted{P,N,<:ImmutableDual}) where {P,N}
    return last(@inline arrayify(primal(x), LeafMap{N}(f, tangent(x))))
end

"""
    tangent_view(x::Lifted, k::Integer)

Return a writable view of lane `k` of the array slot `x`, in the wrappers of `primal(x)`.

Above width 1 a CPU lane has `N` times the primal's stride, which BLAS and LAPACK refuse
for a matrix: use `lane_buffer` there. An array with a non-concrete element type gives a
read-only copy.
"""
@inline function Nfwd.tangent_view(x::Lifted{P,N,<:ImmutableDual}, k::Integer) where {P,N}
    return _map_leaf(l -> tangent_view(l, k), x)
end
# A `Ptr` has a lane pointer at width 1 only.
@inline function Nfwd.tangent_view(
    x::Lifted{Ptr{T},N,PointerDual{N}}, k::Integer
) where {T,N}
    N == 1 || IntrinsicsWrappers._throw_unsupported_ptr(tangent(x), T)
    return IntrinsicsWrappers._lane_ptrs(T, primal(x), tangent(x))[k]
end
# A V of per-element lane tuples, as for BFloat16.
@inline function Nfwd.tangent_view(
    x::Lifted{P,N,<:DenseArray{NTuple{N,E}}}, k::Integer
) where {E,N,P<:DenseArray{E}}
    block = reshape(reinterpret(E, vec(tangent(x))), N, size(primal(x))...)
    return selectdim(block, 1, k)
end
# With a non-concrete element type, such as `Union{Float32,Float64}`, V is an array of
# `NDual`s, whose lanes have no storage to view. `Const` makes a store into the copy throw.
@inline function Nfwd.tangent_view(
    x::Lifted{Array{E,D},N,Array{Any,D}}, k::Integer
) where {E<:IEEEFloat,D,N}
    return Base.Experimental.Const(E[v.partials[k] for v in tangent(x)])
end

# BLAS needs unit stride, which only width-1 lanes have, so wider lanes go through one dense
# copy of the innermost array: `lane_gather!` fills it and wraps it as the primal is wrapped,
# and `lane_scatter!` writes it back. An `incx` walk can leave a view, hence the whole array.
# At width 1 the buffer is `nothing` and `lane_gather!` gives `tangent_view(x, 1)`.
@inline function lane_buffer(x::Lifted{P,N}) where {P,N}
    return N == 1 ? nothing : similar(_leaf(primal(x)))
end
@inline lane_buffer(x::Lifted{<:Ptr}) = (tangent_view(x, 1); nothing)
@inline lane_gather!(::Nothing, x::Lifted, k::Integer) = tangent_view(x, k)
@inline function lane_gather!(s, x::Lifted, k::Integer)
    return _map_leaf(l -> copyto!(s, tangent_view(l, k)), x)
end
@inline lane_scatter!(::Lifted, ::Nothing, ::Integer) = nothing
@inline function lane_scatter!(x::Lifted, s, k::Integer)
    _map_leaf(l -> copyto!(tangent_view(l, k), s), x)
    return nothing
end
_leaf(x::DenseArray) = x
_leaf(x) = parent(x) === x ? arrayify(x, NoTangent()) : _leaf(parent(x))

"""
    lane_gather(x::Lifted, t='N')
    lane_gather(f!, x::Lifted, t='N')

Copy the derivative lanes of `x` into one dense `(rows, N, cols)` array, with lane `k` at
`[:, k, :]`, so that one BLAS call can act on all of them. `t` transposes (`'T'`) or
adjoints (`'C'`) each lane; `f!` then modifies each copy. See also [`lane_scatter!`](@ref).
"""
lane_gather(x::Lifted, t::Char='N') = lane_gather(identity, x, t)
function lane_gather(f!, x::Lifted{<:AbstractVecOrMat{T},N}, t::Char='N') where {T,N}
    p = primal(x)
    r, c = t == 'N' ? (size(p, 1), size(p, 2)) : (size(p, 2), size(p, 1))
    S = Array{T,3}(undef, r, N, c)
    for k in 1:N
        l, Sk = tangent_view(x, k), view(S,:,k,:)
        if t == 'N'
            copyto!(Sk, l)
        elseif t == 'T'
            transpose!(Sk, l)
        else
            adjoint!(Sk, l)
        end
        f!(Sk)
    end
    return S
end

"""
    lane_scatter!(x::Lifted, S)

Copy the lanes in `S`, laid out as by [`lane_gather`](@ref), back into the derivative of
`x`. Return `x`.
"""
function lane_scatter!(x::Lifted{<:AbstractArray,N}, S) where {N}
    for k in 1:N
        copyto!(tangent_view(x, k), view(S,:,k,:))
    end
    return x
end

"""
    matrixify(S, side)

View the lane array `S` as one matrix, without copying, so that one call applies a factor
common to all lanes: from the left for `side == 'L'`, from the right for `'R'`. Unlike the
methods for a primal and its tangent, this returns one matrix.
"""
function matrixify(S::Array{<:Any,3}, side::Char)
    # Not `reshape(S, r, :)`: with `r == 0`, `:` resolves to 0 rather than `N * c`.
    r, N, c = size(S)
    return side == 'L' ? reshape(S, r, N * c) : reshape(S, r * N, c)
end

"""
    _add_product!(S, side, s, dA, Y)

Add `s * dA * Y` to every lane of `S`, or `s * Y * dA` for `side == 'R'`, in a single matrix
product. `dA` is a lane array like `S`; `Y`, a vector or matrix, is common to all lanes.
"""
function _add_product!(S, side::Char, s, dA, Y)
    M = first(matrixify(Y, Y)) # `mul!` into a matrix takes no vector
    if side == 'L'
        mul!(matrixify(S, 'R'), matrixify(dA, 'R'), M, s, true)
    else
        mul!(matrixify(S, 'L'), M, matrixify(dA, 'L'), s, true)
    end
    return S
end

"""
    _add_triangular_product!(S, side, uplo, t, diag, s, dA::Lifted, Y)

Add `s * op(dA) * Y` to every lane of `S`, or `s * Y * op(dA)` for `side == 'R'`, one lane
at a time. `uplo`, `t` and `diag` describe `dA` as in `BLAS.trmm!`, except that a unit
diagonal contributes nothing.
"""
function _add_triangular_product!(
    S, side::Char, uplo::Char, t::Char, diag::Char, s, dA::Lifted, Y
)
    D, W = lane_buffer(dA), similar(Y)
    for k in axes(S, 2)
        dAk = lane_gather!(D, dA, k)
        W .= s .* Y
        if Y isa AbstractVector
            # `trmm!` can multiply zeros outside the triangle by an infinite `Y`.
            BLAS.trmv!(uplo, t, diag, dAk, W)
        else
            BLAS.trmm!(side, uplo, t, diag, one(eltype(W)), dAk, W)
        end
        diag == 'U' && (W .-= s .* Y)
        view(S,:,k,:) .+= W
    end
    return S
end

"""
    _add_multiples!(S, c::Lifted, g)

Add a different multiple of the matrix `g()` to each lane of `S`: `dc * g()`, where `dc` is
that lane's derivative of the scalar `c`. `g()` is computed once, or not at all if every
`dc` is zero.
"""
function _add_multiples!(S, c::Lifted{<:Any,N}, g) where {N}
    dcs = ntuple(k -> tangent(c, k), Val(N))
    all(iszero, dcs) && return S
    X = g()
    for k in 1:N
        iszero(dcs[k]) || (view(S,:,k,:) .+= dcs[k] .* X)
    end
    return S
end

"""
    densify_tangent(dx)

Return structurally unrestricted storage in which to increment the tangent `dx`.

[`arrayify`](@ref) returns structurally wrapped tangents, whose off-structure entries are
not parameters: the primal reads a constant there whatever the storage holds. A rule whose
adjoint is a dense expression must therefore accumulate here and hand the result to
[`increment_densified_tangent!!`](@ref), which adds back only the part `dx` can represent. A
tangent backed by strided storage is structurally unrestricted, even if indexing makes the
view itself non-strided, so the common case costs nothing.
"""
densify_tangent(dx::StridedArray) = dx
densify_tangent(dx::SubArray{T,N,A}) where {T,N,A<:StridedArray{T}} = dx
function densify_tangent(
    dx::Union{
        UpperTriangular,
        LowerTriangular,
        StrictTriangle,
        Diagonal,
        Symmetric,
        Hermitian,
        Adjoint,
        Transpose,
        SubArray,
        ReshapedArray,
    },
)
    return zeros(eltype(dx), size(dx))
end

"""
    increment_densified_tangent!!(dx, dense)

Increment `dx` by the part of `dense` that it can represent. If [`densify_tangent`](@ref)
returned `dx` itself, the increment is already complete. The projection may overwrite `dense`.
"""
function increment_densified_tangent!!(dx::StridedArray, dense)
    (dx === dense || (dx .+= dense); nothing)
end
function increment_densified_tangent!!(
    dx::SubArray{T,N,A}, dense
) where {T,N,A<:StridedArray{T}}
    dx === dense || (dx .+= dense)
    return nothing
end
function increment_densified_tangent!!(dx::UpperTriangular, dense)
    increment_densified_tangent!!(parent(dx), triu!(dense, 0))
    return nothing
end
function increment_densified_tangent!!(dx::LowerTriangular, dense)
    increment_densified_tangent!!(parent(dx), tril!(dense, 0))
    return nothing
end
function increment_densified_tangent!!(dx::Diagonal, dense)
    increment_densified_tangent!!(dx.diag, view(dense, diagind(dense)))
    return nothing
end

function increment_densified_tangent!!(dx::StrictTriangle{T,A,U}, dense) where {T,A,U}
    increment_densified_tangent!!(dx.data, U ? triu!(dense, 1) : tril!(dense, -1))
    return nothing
end
function increment_densified_tangent!!(dx::Adjoint, dense)
    increment_densified_tangent!!(parent(dx), adjoint(dense))
    return nothing
end
function increment_densified_tangent!!(dx::Transpose, dense)
    increment_densified_tangent!!(parent(dx), transpose(dense))
    return nothing
end
function increment_densified_tangent!!(dx::ReshapedArray, dense)
    increment_densified_tangent!!(parent(dx), reshape(dense, size(parent(dx))))
    return nothing
end
function increment_densified_tangent!!(dx::SubArray, dense)
    p = densify_tangent(parent(dx))
    v = view(p, parentindices(dx)...)
    for i in eachindex(v, dense)
        v[i] += dense[i]
    end
    increment_densified_tangent!!(parent(dx), p)
    return nothing
end

# Real symmetric wrappers read each off-diagonal entry twice; the pullback must fold
# both contributions into the stored triangle.
function increment_densified_tangent!!(dx::Union{Symmetric,Hermitian{<:Real}}, dense)
    folded = dense .+ transpose(dense)
    folded[diagind(folded)] .= view(dense, diagind(dense))
    parent(dx) .+= dx.uplo == 'U' ? UpperTriangular(folded) : LowerTriangular(folded)
    return nothing
end

"""
    matrixify(x_dx::CoDual{<:AbstractVecOrMat{<:BlasFloat}})
    matrixify(x, dx)

Normalize a vector or matrix primal–tangent pair into a BLAS-compatible matrix form.

If the primal value is a vector, it is reshaped into a column matrix of size `(length(x), 1)`,
and the associated tangent is reshaped in the same way. If the primal value is already a
matrix, both the primal and tangent are returned unchanged.
"""
function matrixify(x_dx::CoDual{<:AbstractVecOrMat{<:Union{Float16,BlasFloat}}})
    return matrixify(arrayify(x_dx)...)
end
function matrixify(x::AbstractVector, dx::AbstractVector)
    # Not `reshape` for a `Vector`: on Julia 1.10 that leaves it unable to grow.
    return map((x, dx)) do z
        z isa Vector ? ReshapedArray(z, (length(z), 1), ()) : reshape(z, :, 1)
    end
end
matrixify(x::AbstractMatrix, dx::AbstractMatrix) = (x, dx)

function viewify(
    n::BLAS.BlasInt,
    x_dx::CoDual{<:Union{Ptr{<:BlasFloat},AbstractArray{<:BlasFloat}}},
    incx::BLAS.BlasInt,
)
    return viewify(n, arrayify(x_dx)..., incx)
end
function viewify(n::BLAS.BlasInt, x::Ptr{P}, dx::Ptr{P}, incx::BLAS.BlasInt) where {P}
    xinds = 1:incx:(incx * n)
    return (
        view(unsafe_wrap(Vector{P}, x, n * incx), xinds),
        view(unsafe_wrap(Vector{P}, dx, n * incx), xinds),
    )
end
function viewify(
    n::BLAS.BlasInt, x::AbstractArray{<:BlasFloat}, dx::AbstractArray, incx::BLAS.BlasInt
)
    s = if x isa AbstractVector
        stride(x, 1)
    elseif all(d -> size(x, d) == 1 || stride(x, d) == prod(size(x)[1:(d - 1)]), 1:ndims(x))
        1
    else
        throw(
            ArgumentError(
                "BLAS rule does not support non-contiguous multidimensional array operands",
            ),
        )
    end
    s > 0 && incx > 0 && incx % s == 0 || throw(
        ArgumentError(
            "BLAS increment $incx must be positive and a multiple of the array stride ($s)",
        ),
    )
    step = incx ÷ s
    inds = 1:step:(1 + (n - 1) * step)
    return view(x, inds), view(dx, inds)
end

#
# Utility
#

@zero_derivative MinimalCtx Tuple{typeof(BLAS.get_num_threads)}
@zero_derivative MinimalCtx Tuple{typeof(BLAS.lbt_get_num_threads)}
@zero_derivative MinimalCtx Tuple{typeof(BLAS.set_num_threads),Union{Integer,Nothing}}
@zero_derivative MinimalCtx Tuple{typeof(BLAS.lbt_set_num_threads),Any}

# The zero branch must retain coefficient directions under forward-over-reverse.
_guarded_mul(x::T, coef::T) where {T<:BlasFloat} = ifelse(iszero(coef), zero(T), x * coef)
@is_primitive MinimalCtx ForwardMode Tuple{typeof(_guarded_mul),T,T} where {T<:BlasFloat}
function frule!!(
    ::Lifted{typeof(_guarded_mul),N}, x::Lifted{T,N}, coef::Lifted{T,N}
) where {T<:BlasFloat,N}
    a, b = primal(x), primal(coef)
    dys = ntuple(
        k -> _guarded_mul(a, tangent(coef, k)) + _guarded_mul(tangent(x, k), b), Val(N)
    )
    return lift_lanes(_guarded_mul(a, b), dys)
end

#
# LEVEL 1
#

# Rules on arrays keep the arrays. Those on pointers give a wrong gradient if a vector grows
# later: on Julia 1.10, undoing the growth does not move its data back.

@inline function _rvs_dot!(f, X, dX, Y, dY, dz)
    c, dz_x = f === BLAS.dotu ? (conj, dz) : (identity, dz')
    dX .+= c.(Y) .* dz_x
    dY .+= c.(X) .* dz
    return nothing
end
for (f, T) in ((:dot, BlasRealFloat), (:dotc, BlasComplexFloat), (:dotu, BlasComplexFloat))
    @eval @is_primitive(
        MinimalCtx,
        ReverseMode,
        Tuple{typeof(BLAS.$f),_CPUStridedArray{P},_CPUStridedArray{P}} where {P<:$T},
    )
    @eval function rrule!!(::CoDual{typeof(BLAS.$f)}, x::CoDual, y::CoDual)
        # The operands may differ in shape.
        (X, dX), (Y, dY) = map(vec, arrayify(x)), map(vec, arrayify(y))
        dot_pb!!(dz) = (_rvs_dot!(BLAS.$f, X, dX, Y, dY, dz); tuple_fill(NoRData(), Val(3)))
        return zero_fcodual(BLAS.$f(X, Y)), dot_pb!!
    end
end

for (fname, jlfname, elty) in (
    (:cblas_ddot, :dot, :Float64),
    (:cblas_sdot, :dot, :Float32),
    (:cblas_zdotc_sub, :dotc, :ComplexF64),
    (:cblas_cdotc_sub, :dotc, :ComplexF32),
    (:cblas_zdotu_sub, :dotu, :ComplexF64),
    (:cblas_cdotu_sub, :dotu, :ComplexF32),
)
    isreal = jlfname == :dot

    @eval @inline function rrule!!(
        ::CoDual{typeof(_foreigncall_)},
        ::CoDual{Val{$(blas_name(fname))}},
        ::CoDual, # return type
        ::CoDual, # argument types
        ::CoDual, # nreq
        ::CoDual, # calling convention
        _n::CoDual{BLAS.BlasInt},
        _DX::CoDual{Ptr{$elty}},
        _incx::CoDual{BLAS.BlasInt},
        _DY::CoDual{Ptr{$elty}},
        _incy::CoDual{BLAS.BlasInt},
        $((isreal ? () : (:(_presult::CoDual{Ptr{$elty}}),))...),
        args::Vararg{Any,N},
    ) where {N}
        GC.@preserve args begin
            # Load in values from pointers.
            n, incx, incy = map(primal, (_n, _incx, _incy))
            DX, _dDX = viewify(n, _DX, incx)
            DY, _dDY = viewify(n, _DY, incy)

            # Run primal computation.
            result = BLAS.$jlfname(DX, DY)

            # For complex numbers the primal result must be stored in the pointer, and the dual must be zeroed
            $(isreal ? :() : quote
                presult, _dpresult = arrayify(_presult)
                Base.unsafe_store!(presult, result)
                Base.unsafe_store!(_dpresult, zero($elty))

                result = nothing
            end)
        end

        function dot_pb!!(dv)
            GC.@preserve args begin
                dz = $(isreal ? :dv : :(Base.unsafe_load(_dpresult)))
                _rvs_dot!(BLAS.$jlfname, DX, _dDX, DY, _dDY, dz)
            end
            return tuple_fill(NoRData(), Val(N + $(isreal ? 11 : 12)))
        end

        return CoDual(result, NoFData()), dot_pb!!
    end
end

# Forward `dot` is differentiated at array level: the pointers it lowers to have no dense
# lanes above width 1.
for (f, T) in ((:dot, BlasRealFloat), (:dotc, BlasComplexFloat), (:dotu, BlasComplexFloat))
    @eval @is_primitive(
        MinimalCtx,
        ForwardMode,
        Tuple{typeof(BLAS.$f),AbstractArray{P},AbstractArray{P}} where {P<:$T},
    )
    @eval function frule!!(
        ::Lifted{typeof(BLAS.$f),N},
        x::Lifted{<:AbstractArray{P}},
        y::Lifted{<:AbstractArray{P}},
    ) where {P<:$T,N}
        X, Y = primal(x), primal(y)
        sx, sy = lane_buffer(x), lane_buffer(y)
        dzs = ntuple(Val(N)) do k
            BLAS.$f(lane_gather!(sx, x, k), Y) + BLAS.$f(X, lane_gather!(sy, y, k))
        end
        return lift_lanes(BLAS.$f(X, Y), dzs)
    end

    @eval @is_primitive(
        MinimalCtx,
        ForwardMode,
        Tuple{
            typeof(BLAS.$f),Integer,X,Integer,Y,Integer
        } where {P<:$T,X<:Union{Ptr{P},AbstractArray{P}},Y<:Union{Ptr{P},AbstractArray{P}}},
    )
    @eval function frule!!(
        ::Lifted{typeof(BLAS.$f),N},
        _n::Lifted{<:Integer},
        x::Lifted{<:Union{Ptr{P},AbstractArray{P}}},
        _incx::Lifted{<:Integer},
        y::Lifted{<:Union{Ptr{P},AbstractArray{P}}},
        _incy::Lifted{<:Integer},
    ) where {P<:$T,N}
        n, incx, incy = primal(_n), primal(_incx), primal(_incy)
        X, Y = primal(x), primal(y)
        sx, sy = lane_buffer(x), lane_buffer(y)
        dzs = ntuple(Val(N)) do k
            BLAS.$f(n, lane_gather!(sx, x, k), incx, Y, incy) +
            BLAS.$f(n, X, incx, lane_gather!(sy, y, k), incy)
        end
        return lift_lanes(BLAS.$f(n, X, incx, Y, incy), dzs)
    end
end

@is_primitive(
    MinimalCtx,
    Tuple{
        typeof(BLAS.nrm2),Int,X,Int
    } where {T<:BlasFloat,X<:Union{Ptr{T},AbstractArray{T}}},
)
function frule!!(
    ::Lifted{typeof(BLAS.nrm2),N},
    n::Lifted{<:Integer},
    X_dX::Lifted{<:Union{Ptr{T},AbstractArray{T}}},
    incx::Lifted{<:Integer},
) where {T<:BlasFloat,N}
    _n, _incx, X = primal(n), primal(incx), primal(X_dX)
    y = BLAS.nrm2(_n, X, _incx)
    dys = ntuple(
        k -> _nrm2_lane(y, viewify(_n, X, tangent_view(X_dX, k), _incx)...), Val(N)
    )
    return lift_lanes(y, dys)
end
function _nrm2_lane(y, X, dX)
    # X[i]*dX[i] overflows once norm(X)*norm(dX) leaves T's range, though the JVP it
    # divides down to is representable. Scaling X by the power of two nearest y is exact,
    # so in-range results are unchanged; a subnormal y has no representable reciprocal,
    # and with every X[i] subnormal too it needs none.
    r = isfinite(y) && !iszero(y) ? ldexp(one(y), -exponent(y)) : one(y)
    isfinite(r) || (r = one(y))
    dy = zero(y)
    @inbounds for i in eachindex(X)
        xi = X[i] * r
        dy += real(xi' * dX[i])
    end
    return iszero(y) ? zero(y) : dy / (y * r)
end
function _rvs_nrm2(X, dX)
    y = BLAS.nrm2(X)
    # Choose the zero subgradient at the zero vector.
    return y, dy -> (iszero(y) || (dX .+= X .* (dy / y)); nothing)
end
function rrule!!(
    ::CoDual{typeof(BLAS.nrm2)},
    n::CoDual{<:Integer},
    X_dX::CoDual{<:Union{Ptr{T},AbstractArray{T}} where {T<:BlasFloat}},
    incx::CoDual{<:Integer},
)
    y, pb = _rvs_nrm2(viewify(primal(n), X_dX, primal(incx))...)
    return zero_fcodual(y), dy -> (pb(dy); tuple_fill(NoRData(), Val(4)))
end
@is_primitive MinimalCtx ReverseMode Tuple{typeof(BLAS.nrm2),_CPUStridedArray{<:BlasFloat}}
function rrule!!(::CoDual{typeof(BLAS.nrm2)}, x::CoDual)
    y, pb = _rvs_nrm2(arrayify(x)...)
    return zero_fcodual(y), dy -> (pb(dy); tuple_fill(NoRData(), Val(2)))
end

# `nrm2(x)` lowers to raw pointers, which have no dense lanes above width 1.
@is_primitive MinimalCtx ForwardMode Tuple{typeof(BLAS.nrm2),AbstractArray{<:BlasFloat}}
function frule!!(
    ::Lifted{typeof(BLAS.nrm2),N}, X_dX::Lifted{<:AbstractArray{<:BlasFloat}}
) where {N}
    X, dXs = arrayify(X_dX)
    y = BLAS.nrm2(X)
    return lift_lanes(y, ntuple(k -> _nrm2_lane(y, X, dXs[k]), Val(N)))
end

@is_primitive(
    MinimalCtx,
    Tuple{
        typeof(BLAS.scal!),Integer,P,X,Integer
    } where {P<:BlasFloat,X<:Union{Ptr{P},AbstractArray{P}}}
)
function frule!!(
    ::Lifted{typeof(BLAS.scal!),N},
    _n::Lifted{<:Integer},
    a_da::Lifted{P},
    X_dX::Lifted{<:Union{Ptr{P},AbstractArray{P}}},
    _incx::Lifted{<:Integer},
) where {P<:BlasFloat,N}

    # Extract params.
    n = primal(_n)
    incx = primal(_incx)
    a = primal(a_da)
    X = primal(X_dX)
    sX = lane_buffer(X_dX)

    # Compute Fréchet derivative.
    for k in 1:N
        dX = lane_gather!(sX, X_dX, k)
        BLAS.scal!(n, a, dX, incx)
        BLAS.axpy!(n, tangent(a_da, k), X, incx, dX, incx)
        lane_scatter!(X_dX, sX, k)
    end

    # Perform primal computation.
    BLAS.scal!(n, a, X, incx)
    return X_dX
end
function _rvs_scal!(a, X, dX)
    X_copy = copy(X)
    BLAS.scal!(a, X)
    function scal_adjoint()
        X .= X_copy
        ∇a = dot(X, dX)
        BLAS.scal!(a', dX)
        return ∇a
    end
    return scal_adjoint
end
function rrule!!(
    ::CoDual{typeof(BLAS.scal!)},
    n::CoDual{<:Integer},
    a::CoDual{P},
    X_dX::CoDual{<:Union{Ptr{P},AbstractArray{P}}},
    incx::CoDual{<:Integer},
) where {P<:BlasFloat}
    pb = _rvs_scal!(primal(a), viewify(primal(n), X_dX, primal(incx))...)
    return X_dX, (::NoRData) -> (NoRData(), NoRData(), pb(), NoRData(), NoRData())
end
@is_primitive(
    MinimalCtx,
    ReverseMode,
    Tuple{typeof(BLAS.scal!),P,_CPUStridedArray{P}} where {P<:BlasFloat},
)
function rrule!!(::CoDual{typeof(BLAS.scal!)}, a::CoDual, x::CoDual)
    pb = _rvs_scal!(primal(a), arrayify(x)...)
    return x, (::NoRData) -> (NoRData(), pb(), NoRData())
end

# `BLAS.axpy!` ends at a BLAS foreign call with no Mooncake derivative rule in either mode;
# this wrapper supplies both, since forward-over-reverse HVP paths invoke `axpy!` directly
# (e.g. GaussAdjoint's HVP forward-differentiating its own reverse pass, SciMLSensitivity.jl#1648).
@is_primitive(
    MinimalCtx,
    Tuple{
        typeof(BLAS.axpy!),Integer,P,X,Integer,Y,Integer
    } where {
        P<:BlasFloat,X<:Union{Ptr{P},AbstractArray{P}},Y<:Union{Ptr{P},AbstractArray{P}}
    }
)
function frule!!(
    ::Lifted{typeof(BLAS.axpy!),N},
    _n::Lifted{<:Integer},
    a_da::Lifted{P},
    X_dX::Lifted{<:Union{Ptr{P},AbstractArray{P}}},
    _incx::Lifted{<:Integer},
    Y_dY::Lifted{<:Union{Ptr{P},AbstractArray{P}}},
    _incy::Lifted{<:Integer},
) where {P<:BlasFloat,N}

    # Extract params.
    n = primal(_n)
    incx = primal(_incx)
    incy = primal(_incy)
    a = primal(a_da)
    X = primal(X_dX)
    Y = primal(Y_dY)
    sX, sY = lane_buffer(X_dX), lane_buffer(Y_dY)

    for k in 1:N
        dX = lane_gather!(sX, X_dX, k)
        dY = lane_gather!(sY, Y_dY, k)

        # The first call below overwrites `dY`: if `dX` is `dY`, copy the elements `axpy!`
        # reads, in its order, so that pointers and negative increments work.
        dX_source, inc = if dX === dY
            BLAS.blascopy!(n, dX, incx, Vector{P}(undef, max(n, 0)), 1), 1
        else
            dX, incx
        end

        # Fréchet derivative of Y_new = a*X + Y: dY_new = da*X + a*dX + dY.
        BLAS.axpy!(n, tangent(a_da, k), X, incx, dY, incy)
        BLAS.axpy!(n, a, dX_source, inc, dY, incy)
        lane_scatter!(Y_dY, sY, k)
    end

    # Perform primal computation.
    BLAS.axpy!(n, a, X, incx, Y, incy)
    return Y_dY
end
function _rvs_axpy!(a, X, dX, Y, dY)
    Y_copy = copy(Y)
    BLAS.axpy!(a, X, Y)
    function axpy_adjoint()
        Y .= Y_copy
        # `dY` is already the cotangent of the old `Y`.
        ∇a = dot(X, dY)
        dX .+= a' .* dY
        return ∇a
    end
    return axpy_adjoint
end
function rrule!!(
    ::CoDual{typeof(BLAS.axpy!)},
    n::CoDual{<:Integer},
    a::CoDual{P},
    X_dX::CoDual{<:Union{Ptr{P},AbstractArray{P}}},
    incx::CoDual{<:Integer},
    Y_dY::CoDual{<:Union{Ptr{P},AbstractArray{P}}},
    incy::CoDual{<:Integer},
) where {P<:BlasFloat}
    X, dX = viewify(primal(n), X_dX, primal(incx))
    Y, dY = viewify(primal(n), Y_dY, primal(incy))
    pb = _rvs_axpy!(primal(a), X, dX, Y, dY)
    no = NoRData()
    return Y_dY, (::NoRData) -> (no, no, pb(), no, no, no, no)
end
@is_primitive(
    MinimalCtx,
    ReverseMode,
    Tuple{
        typeof(BLAS.axpy!),
        Union{Integer,IEEEFloat,Complex{<:IEEEFloat}},
        _CPUStridedArray{P},
        _CPUStridedArray{P},
    } where {P<:BlasFloat},
)
function rrule!!(
    ::CoDual{typeof(BLAS.axpy!)}, a::CoDual, x::CoDual{<:AbstractArray{P}}, y::CoDual
) where {P}
    # The operands may differ in shape.
    pb = _rvs_axpy!(P(primal(a)), map(vec, arrayify(x))..., map(vec, arrayify(y))...)
    return y, (::NoRData) -> (NoRData(), _coef_rdata(primal(a), pb()), NoRData(), NoRData())
end

#
# LEVEL 2
#

@is_primitive(
    MinimalCtx,
    Tuple{
        typeof(BLAS.gemv!),Char,P,AbstractVecOrMat{P},AbstractVector{P},P,AbstractVector{P}
    } where {P<:BlasFloat},
)

@inline function frule!!(
    ::Lifted{typeof(BLAS.gemv!),N},
    tA::Lifted{Char},
    alpha::Lifted{P},
    A_dA::Lifted{<:AbstractVecOrMat{P}},
    x_dx::Lifted{<:AbstractVector{P}},
    beta::Lifted{P},
    y_dy::Lifted{<:AbstractVector{P}},
) where {P<:BlasFloat,N}
    A, x, y = primal(A_dA), primal(x_dx), primal(y_dy)
    α, β = primal(alpha), primal(beta)
    sA, sx, sy = lane_buffer(A_dA), lane_buffer(x_dx), lane_buffer(y_dy)

    for k in 1:N
        mA, dA = matrixify(A, lane_gather!(sA, A_dA, k))
        dx, dy = lane_gather!(sx, x_dx, k), lane_gather!(sy, y_dy, k)
        dα, dβ = tangent(alpha, k), tangent(beta, k)
        _gemv!_frule_core!(_blas_flag(tA), α, dα, mA, dA, x, dx, β, dβ, y, dy)
        lane_scatter!(y_dy, sy, k)
    end

    # Primal computation.
    BLAS.gemv!(_blas_flag(tA), α, A, x, β, y)
    return y_dy
end

@inline function _gemv!_frule_core!(
    tA::Char,
    α::P,
    dα::P,
    A::AbstractMatrix{P},
    dA::AbstractMatrix{P},
    x::AbstractVector{P},
    dx::AbstractVector{P},
    β::P,
    dβ::P,
    y::AbstractVector{P},
    dy::AbstractVector{P},
) where {P<:BlasFloat}
    # Derivative computation.
    BLAS.gemv!(tA, dα, A, x, β, dy)
    BLAS.gemv!(tA, α, dA, x, one(P), dy)
    BLAS.gemv!(tA, α, A, dx, one(P), dy)

    # Strong zero is essential here, in case `y` has undefined element values.
    if !iszero(dβ)
        @inbounds for n in eachindex(y)
            dy[n] += dβ * y[n]
        end
    end
    return nothing
end

@inline function rrule!!(
    ::CoDual{typeof(BLAS.gemv!)},
    _tA::CoDual{Char},
    _alpha::CoDual{P},
    _A::CoDual{<:AbstractVecOrMat{P}},
    _x::CoDual{<:AbstractVector{P}},
    _beta::CoDual{P},
    _y::CoDual{<:AbstractVector{P}},
) where {P<:BlasFloat}

    # Pull out primals and tangents (the latter only where necessary).
    trans = _blas_flag(_tA)
    alpha = _alpha.x
    A, dA = matrixify(_A)
    x, dx = arrayify(_x)
    beta = _beta.x
    y, dy = arrayify(_y)

    pb = _gemv!_rrule_core!(trans, alpha, A, dA, x, dx, beta, y, dy)

    return _y, pb
end

@inline function _gemv!_rrule_core!(
    trans::Char,
    alpha::P,
    A::AbstractMatrix{P},
    dA::AbstractMatrix{P},
    x::AbstractVector{P},
    dx::AbstractVector{P},
    beta::P,
    y::AbstractVector{P},
    dy::AbstractVector{P},
) where {P<:BlasFloat}

    # Take copies before adding.
    y_copy = copy(y)

    # Run primal.
    BLAS.gemv!(trans, alpha, A, x, beta, y)

    function gemv!_pb!!(::NoRData)

        # Increment fdata.
        if trans == 'N'
            dalpha = dot(dy, A, x)'
            dA .+= alpha' .* dy .* x'
            BLAS.gemv!('C', alpha', A, dy, one(eltype(A)), dx)
        elseif trans == 'C' || P <: BlasRealFloat
            dalpha = dot(dy, A', x)'
            dA .+= alpha .* x .* dy'
            BLAS.gemv!('N', alpha', A, dy, one(eltype(A)), dx)
        else
            dalpha = dot(dy, transpose(A), x)'
            dA .+= alpha' .* conj.(x) .* transpose(dy)
            # Should be gemv!("conjugate only", alpha', A, dy, one(eltype(A)), dx)
            # but BLAS has no "conjugate only" gemv
            conj!(dx)
            BLAS.gemv!('N', alpha, A, conj.(dy), one(eltype(A)), dx)
            conj!(dx)
        end
        dbeta = dot(y_copy, dy)
        dy .*= beta'

        # Restore primal.
        copyto!(y, y_copy)

        # Return rdata.
        return (NoRData(), NoRData(), dalpha, NoRData(), NoRData(), dbeta, NoRData())
    end

    return gemv!_pb!!
end

# Note that the complex symv are not BLAS but auxiliary functions in LAPACK
for (fname, elty) in ((:(symv!), BlasFloat), (:(hemv!), BlasComplexFloat))
    isherm = fname == :(hemv!)

    @eval @is_primitive(
        MinimalCtx,
        Tuple{
            typeof(BLAS.$fname),
            Char,
            T,
            AbstractMatrix{T},
            AbstractVector{T},
            T,
            AbstractVector{T},
        } where {T<:$elty},
    )

    @eval function frule!!(
        ::Lifted{typeof(BLAS.$fname),N},
        uplo::Lifted{Char},
        alpha::Lifted{T},
        A_dA::Lifted{<:AbstractMatrix{T}},
        x_dx::Lifted{<:AbstractVector{T}},
        beta::Lifted{T},
        y_dy::Lifted{<:AbstractVector{T}},
    ) where {T<:$elty,N}
        # Extract primals.
        ul = primal(uplo)
        α, β = primal(alpha), primal(beta)
        A, x, y = primal(A_dA), primal(x_dx), primal(y_dy)
        sA, sx, sy = lane_buffer(A_dA), lane_buffer(x_dx), lane_buffer(y_dy)

        # Compute Fréchet derivative.
        for k in 1:N
            dA = lane_gather!(sA, A_dA, k)
            dx = lane_gather!(sx, x_dx, k)
            dy = lane_gather!(sy, y_dy, k)
            dα, dβ = tangent(alpha, k), tangent(beta, k)
            BLAS.$fname(ul, dα, A, x, β, dy)
            BLAS.$fname(ul, α, dA, x, one(T), dy)
            BLAS.$fname(ul, α, A, dx, one(T), dy)
            if !iszero(dβ)
                @inbounds for n in eachindex(y)
                    dy[n] += dβ * y[n]
                end
            end
            lane_scatter!(y_dy, sy, k)
        end

        # Run primal computation.
        BLAS.$fname(ul, α, A, x, β, y)

        return y_dy
    end

    @eval function rrule!!(
        ::CoDual{typeof(BLAS.$fname)},
        uplo::CoDual{Char},
        alpha::CoDual{T},
        A_dA::CoDual{<:AbstractMatrix{T}},
        x_dx::CoDual{<:AbstractVector{T}},
        beta::CoDual{T},
        y_dy::CoDual{<:AbstractVector{T}},
    ) where {T<:$elty}

        # Extract primals.
        ul = primal(uplo)
        α = primal(alpha)
        β = primal(beta)
        A, dA = arrayify(A_dA)
        x, dx = arrayify(x_dx)
        y, dy = arrayify(y_dy)

        y_copy = copy(y)

        BLAS.$fname(ul, α, A, x, β, y)

        function symv!_or_hemv!_adjoint(::NoRData)
            # dα = <dy, Ax>'
            if (α == 1 && β == 0)
                # Don't recompute Ax, it's already in y.
                dα = dot(dy, y)'
                BLAS.copyto!(y, y_copy)
            else
                # Reset y.
                BLAS.copyto!(y, y_copy)

                # First compute Ax with {sy,he}mv!: safe to write into memory for copy of y.
                BLAS.$fname(ul, one(T), A, x, zero(T), y_copy)
                dα = dot(dy, y_copy)'
            end

            # gradient w.r.t. A.
            # TODO: could be switched to BLAS.{sy,he}r2! if Julia ever provides it.
            dA_tmp = α' * dy * x'
            if ul == 'L'
                dA .+= LowerTriangular(dA_tmp)
                dA .+= $(isherm ? adjoint : transpose)(UpperTriangular(dA_tmp))
            else
                dA .+= $(isherm ? adjoint : transpose)(LowerTriangular(dA_tmp))
                dA .+= UpperTriangular(dA_tmp)
            end
            @inbounds for n in diagind(dA)
                dA[n] -= $(isherm ? :(real(dA_tmp[n])) : :(dA_tmp[n]))
            end

            # gradient w.r.t. x: dx += α' A' dy
            if T <: BlasRealFloat || $isherm
                # A' = A for real numbers or for hermitian matrices
                BLAS.$fname(ul, α', A, dy, one(T), dx)
            else
                # A is symmetric but complex so A' = conj(A)
                # Instead we compute conj(dx) += α A conj(dy)
                conj!(dx)
                BLAS.$fname(ul, α, A, conj.(dy), one(T), dx)
                conj!(dx)
            end

            # gradient w.r.t. beta.
            dβ = dot(y, dy)
            # Reusing y adds α/β directions to dα in forward-over-reverse; remove them.
            (α == 1 && β == 0) &&
                (dα -= _guarded_mul(dβ, β') + _guarded_mul(dα, α' - one(T)))

            # gradient w.r.t. y.
            BLAS.scal!(β', dy)

            return (NoRData(), NoRData(), dα, NoRData(), NoRData(), dβ, NoRData())
        end
        return y_dy, symv!_or_hemv!_adjoint
    end
end

@is_primitive(
    MinimalCtx,
    Tuple{
        typeof(BLAS.trmv!),Char,Char,Char,AbstractMatrix{T},AbstractVector{T}
    } where {T<:BlasFloat},
)

function frule!!(
    ::Lifted{typeof(BLAS.trmv!),N},
    _uplo::Lifted{Char},
    _trans::Lifted{Char},
    _diag::Lifted{Char},
    A_dA::Lifted{<:AbstractMatrix{T}},
    x_dx::Lifted{<:AbstractVector{T}},
) where {T<:BlasFloat,N}
    # Extract primals.
    uplo = primal(_uplo)
    trans = _blas_flag(_trans)
    diag = _blas_flag(_diag)
    A, x = primal(A_dA), primal(x_dx)
    sA, sx = lane_buffer(A_dA), lane_buffer(x_dx)

    # Fréchet derivative computation.
    for k in 1:N
        dA = lane_gather!(sA, A_dA, k)
        dx = lane_gather!(sx, x_dx, k)
        BLAS.trmv!(uplo, trans, diag, A, dx)
        tmp = copy(x)
        BLAS.trmv!(uplo, trans, diag, dA, tmp)
        dx .+= tmp
        if diag === 'U'
            dx .-= x
        end
        lane_scatter!(x_dx, sx, k)
    end

    # Primal computation.
    BLAS.trmv!(uplo, trans, diag, A, x)

    return x_dx
end

function rrule!!(
    ::CoDual{typeof(BLAS.trmv!)},
    _uplo::CoDual{Char},
    _trans::CoDual{Char},
    _diag::CoDual{Char},
    A_dA::CoDual{<:AbstractMatrix{T}},
    x_dx::CoDual{<:AbstractVector{T}},
) where {T<:BlasFloat}

    # Extract primals.
    uplo = primal(_uplo)
    trans = _blas_flag(_trans)
    diag = _blas_flag(_diag)
    A, dA = arrayify(A_dA)
    x, dx = arrayify(x_dx)
    x_copy = copy(x)

    # Run primal computation.
    BLAS.trmv!(uplo, trans, diag, A, x)

    # Set dx to zero.
    dx .= zero(T)

    function trmv_pb!!(::NoRData)

        # Restore the original value of x.
        x .= x_copy

        # Increment the tangents.
        if trans == 'N'
            inc_tri!(dA, dx, x, uplo, diag)
            BLAS.trmv!(uplo, 'C', diag, A, dx)
        elseif trans == 'C' || T <: BlasRealFloat
            inc_tri!(dA, x, dx, uplo, diag)
            BLAS.trmv!(uplo, 'N', diag, A, dx)
        else
            # Equivalent to these two calls:
            # inc_tri!(dA, conj.(x), conj.(dx), uplo, diag)
            # BLAS.trmv!(uplo, "conjugate only", diag, A, dx)

            conj!(x_copy) # Reuse the memory, we don't need it anymore
            conj!(dx)
            inc_tri!(dA, x_copy, dx, uplo, diag)
            BLAS.trmv!(uplo, 'N', diag, A, dx)
            conj!(dx)
        end

        return tuple_fill(NoRData(), Val(6))
    end
    return x_dx, trmv_pb!!
end

function inc_tri!(A, x, y, uplo, diag)
    if uplo == 'L' && diag == 'U'
        @inbounds for q in 1:size(A, 2), p in (q + 1):size(A, 1)
            A[p, q] += x[p] * y[q]'
        end
    elseif uplo == 'L' && diag == 'N'
        @inbounds for q in 1:size(A, 2), p in q:size(A, 1)
            A[p, q] += x[p] * y[q]'
        end
    elseif uplo == 'U' && diag == 'U'
        @inbounds for q in 1:size(A, 2), p in 1:(q - 1)
            A[p, q] += x[p] * y[q]'
        end
    elseif uplo == 'U' && diag == 'N'
        @inbounds for q in 1:size(A, 2), p in 1:q
            A[p, q] += x[p] * y[q]'
        end
    else
        error("Unexpected uplo $uplo or diag $diag")
    end
end

@is_primitive(
    MinimalCtx,
    Tuple{
        typeof(BLAS.trsv!),Char,Char,Char,AbstractMatrix{T},AbstractVector{T}
    } where {T<:BlasFloat},
)
function frule!!(
    ::Lifted{typeof(BLAS.trsv!),N},
    _uplo::Lifted{Char},
    _trans::Lifted{Char},
    _diag::Lifted{Char},
    A_dA::Lifted{<:AbstractMatrix{T}},
    x_dx::Lifted{<:AbstractVector{T}},
) where {T<:BlasFloat,N}
    uplo = primal(_uplo)
    trans = _blas_flag(_trans)
    diag = _blas_flag(_diag)
    A, x = primal(A_dA), primal(x_dx)
    sA, sx = lane_buffer(A_dA), lane_buffer(x_dx)

    # Primal
    BLAS.trsv!(uplo, trans, diag, A, x)

    for k in 1:N
        dA = lane_gather!(sA, A_dA, k)
        dx = lane_gather!(sx, x_dx, k)
        BLAS.trsv!(uplo, trans, diag, A, dx)
        tmp = BLAS.trmv(uplo, trans, diag, dA, x)
        if diag == 'U'
            tmp .-= x
        end
        BLAS.trsv!(uplo, trans, diag, A, tmp)
        dx .-= tmp
        lane_scatter!(x_dx, sx, k)
    end

    return x_dx
end
function rrule!!(
    ::CoDual{typeof(BLAS.trsv!)},
    _uplo::CoDual{Char},
    _trans::CoDual{Char},
    _diag::CoDual{Char},
    A_dA::CoDual{<:AbstractMatrix{T}},
    x_dx::CoDual{<:AbstractVector{T}},
) where {T<:BlasFloat}
    uplo = primal(_uplo)
    trans = _blas_flag(_trans)
    diag = _blas_flag(_diag)
    A, dA = arrayify(A_dA)
    x, dx = arrayify(x_dx)

    x_copy = copy(x)

    # Primal
    BLAS.trsv!(uplo, trans, diag, A, x)

    function trsv_pb!!(::NoRData)

        # Increment dA
        if trans == 'N'
            temp = BLAS.trsv(uplo, 'C', diag, A, dx)
            temp .*= -1
            inc_tri!(dA, temp, x, uplo, diag)
        elseif trans == 'C'
            temp = BLAS.trsv(uplo, 'N', diag, A, dx)
            temp .*= -1
            inc_tri!(dA, x, temp, uplo, diag)
        else
            temp = BLAS.trsv(uplo, 'N', diag, A, conj(dx))
            temp .*= -1
            inc_tri!(dA, conj!(x), temp, uplo, diag)
        end

        # Restore initial state
        x .= x_copy

        # Compute dx
        if trans == 'T'
            # Equivalent to trsv!(uplo, "conjugate only", diag, A, dx)
            conj!(dx)
            BLAS.trsv!(uplo, 'N', diag, A, dx)
            conj!(dx)
        else
            BLAS.trsv!(uplo, trans == 'N' ? 'C' : 'N', diag, A, dx)
        end

        return tuple_fill(NoRData(), Val(6))
    end

    return x_dx, trsv_pb!!
end

#
# LEVEL 3
#

@is_primitive(
    MinimalCtx,
    Tuple{
        typeof(BLAS.gemm!),
        Char,
        Char,
        T,
        AbstractVecOrMat{T},
        AbstractVecOrMat{T},
        T,
        AbstractVecOrMat{T},
    } where {T<:BlasFloat},
)

@inline function frule!!(
    ::Lifted{typeof(BLAS.gemm!),N},
    transA::Lifted{Char},
    transB::Lifted{Char},
    alpha::Lifted{T},
    A_dA::Lifted{<:AbstractVecOrMat{T}},
    B_dB::Lifted{<:AbstractVecOrMat{T}},
    beta::Lifted{T},
    C_dC::Lifted{<:AbstractMatrix{T}},
) where {T<:BlasFloat,N}
    tA = _blas_flag(transA)
    tB = _blas_flag(transB)
    α, β = primal(alpha), primal(beta)
    A, B, C = primal(A_dA), primal(B_dB), primal(C_dC)

    # Tangents (product rule)
    # d(α*op(A)*op(B) + β*C) = dα*op(A)*op(B) + α*op(dA)*op(B) + α*op(A)*op(dB) + dβ*C + β*dC
    if N == 1
        mA, dA = matrixify(A, tangent_view(A_dA, 1))
        mB, dB = matrixify(B, tangent_view(B_dB, 1))
        dC = tangent_view(C_dC, 1)
        dα, dβ = tangent(alpha, 1), tangent(beta, 1)
        BLAS.gemm!(tA, tB, α, dA, mB, β, dC)      # α*op(dA)*op(B) + β*dC
        BLAS.gemm!(tA, tB, α, mA, dB, one(T), dC) # α*op(A)*op(dB) + 1*dC

        if !iszero(dα)
            BLAS.gemm!(tA, tB, dα, mA, mB, one(T), dC)  # dα*op(A)*op(B) + 1*dC
        end

        if !iszero(dβ)
            @inbounds for n in eachindex(C)
                dC[n] += dβ * C[n]
            end
        end
    else
        dC = lane_gather(C_dC)
        BLAS.gemm!(
            tA, 'N', α, A, matrixify(lane_gather(B_dB, tB), 'L'), β, matrixify(dC, 'L')
        )
        BLAS.gemm!(
            'N', tB, α, matrixify(lane_gather(A_dA, tA), 'R'), B, one(T), matrixify(dC, 'R')
        )
        _add_multiples!(
            dC, alpha, () -> BLAS.gemm!(tA, tB, one(T), A, B, zero(T), similar(C))
        )
        _add_multiples!(dC, beta, () -> C)
        lane_scatter!(C_dC, dC)
    end

    # Primal
    BLAS.gemm!(tA, tB, α, A, B, β, C)

    return C_dC
end

@inline function rrule!!(
    ::CoDual{typeof(BLAS.gemm!)},
    transA::CoDual{Char},
    transB::CoDual{Char},
    alpha::CoDual{T},
    A::CoDual{<:AbstractVecOrMat{T}},
    B::CoDual{<:AbstractVecOrMat{T}},
    beta::CoDual{T},
    C::CoDual{<:AbstractMatrix{T}},
) where {T<:BlasFloat}
    tA = _blas_flag(transA)
    tB = _blas_flag(transB)
    a = primal(alpha)
    b = primal(beta)
    p_A, dA = matrixify(A)
    p_B, dB = matrixify(B)
    p_C, dC = arrayify(C)

    # Save state and run primal
    p_C_copy = copy(p_C)
    tmp_ref = Ref{Matrix{T}}()

    if (a == 1 && b == 0)
        BLAS.gemm!(tA, tB, a, p_A, p_B, b, p_C)
    else
        tmp = BLAS.gemm(tA, tB, one(T), p_A, p_B)
        tmp_ref[] = tmp
        p_C .= a .* tmp .+ _guarded_mul.(p_C, b)
    end

    function gemm!_pb!!(::NoRData)
        # gradient wrt alpha
        da = (a == 1 && b == 0) ? dot(p_C, dC) : dot(tmp_ref[], dC)

        # Restore state
        BLAS.copyto!(p_C, p_C_copy)

        # gradient wrt beta
        db = dot(p_C, dC)
        # Reusing p_C adds a/b directions to da in forward-over-reverse; remove them.
        (a == 1 && b == 0) && (da -= _guarded_mul(db, b') + _guarded_mul(da, a' - one(T)))

        # gradients wrt A and B (depends on transpose flags tA and tB)
        # C = a * op(A) * op(B) + b * C
        if tA == 'N'
            # A not transposed: C = a*A*op(B) + b*C
            # dA += a' * dC * op(B)'
            Bherm = tB == 'T' ? conj(p_B) : p_B
            BLAS.gemm!('N', tB == 'N' ? 'C' : 'N', a', dC, Bherm, one(T), dA)
        elseif tA == 'C'
            # A conjugate transposed: C = a*A'*op(B) + b*C
            # dA += a * op(B) * dC'
            BLAS.gemm!(tB, 'C', a, p_B, dC, one(T), dA)
        else  # tA == 'T'
            # A transposed (complex): C = a*A^T*op(B) + b*C
            # dA += conj(a) * conj(op(B)) * transpose(dC)
            if tB == 'N'
                BLAS.gemm!('N', 'T', a', conj(p_B), dC, one(T), dA)
            else
                BLAS.gemm!(tB == 'T' ? 'C' : 'T', 'T', a', p_B, dC, one(T), dA)
            end
        end

        if tB == 'N'
            # B not transposed: C = a*op(A)*B + b*C
            # dB += a' * op(A)' * dC
            Aherm = tA == 'T' ? conj(p_A) : p_A
            BLAS.gemm!(tA == 'N' ? 'C' : 'N', 'N', a', Aherm, dC, one(T), dB)
        elseif tB == 'C'
            # B conjugate transposed: C = a*op(A)*B' + b*C
            # dB += a * dC' * op(A)
            BLAS.gemm!('C', tA, a, dC, p_A, one(T), dB)
        else  # tB == 'T'
            # B transposed (complex): C = a*op(A)*B^T + b*C
            # dB += conj(a) * transpose(dC) * conj(op(A))
            if tA == 'N'
                BLAS.gemm!('T', 'N', a', dC, conj(p_A), one(T), dB)
            else
                BLAS.gemm!('T', tA == 'T' ? 'C' : 'T', a', dC, p_A, one(T), dB)
            end
        end

        # Propagate gradient through beta
        dC .*= b'

        return (NoRData(), NoRData(), NoRData(), da, NoRData(), NoRData(), db, NoRData())
    end

    return C, gemm!_pb!!
end

for (fname, elty) in ((:(symm!), BlasFloat), (:(hemm!), BlasComplexFloat))
    isherm = fname == :(hemm!)

    @eval @is_primitive(
        MinimalCtx,
        Tuple{
            typeof(BLAS.$fname),
            Char,
            Char,
            T,
            AbstractMatrix{T},
            AbstractMatrix{T},
            T,
            AbstractMatrix{T},
        } where {T<:$elty},
    )
    @eval function frule!!(
        ::Lifted{typeof(BLAS.$fname),N},
        side::Lifted{Char},
        uplo::Lifted{Char},
        alpha::Lifted{T},
        A_dA::Lifted{<:AbstractMatrix{T}},
        B_dB::Lifted{<:AbstractMatrix{T}},
        beta::Lifted{T},
        C_dC::Lifted{<:AbstractMatrix{T}},
    ) where {T<:$elty,N}

        # Extract primals.
        s = _blas_flag(side)
        ul = primal(uplo)
        α, β = primal(alpha), primal(beta)
        A, B, C = primal(A_dA), primal(B_dB), primal(C_dC)

        # Compute Fréchet derivative.
        if N == 1
            dA = tangent_view(A_dA, 1)
            dB = tangent_view(B_dB, 1)
            dC = tangent_view(C_dC, 1)
            dα, dβ = tangent(alpha, 1), tangent(beta, 1)
            BLAS.$fname(s, ul, α, A, dB, β, dC)
            BLAS.$fname(s, ul, α, dA, B, one(T), dC)
            if !iszero(dα)
                BLAS.$fname(s, ul, dα, A, B, one(T), dC)
            end
            if !iszero(dβ)
                @inbounds for n in eachindex(C)
                    dC[n] += dβ * C[n]
                end
            end
        else
            dC = lane_gather(C_dC)
            BLAS.$fname(s, ul, α, A, matrixify(lane_gather(B_dB), s), β, matrixify(dC, s))
            if !iszero(α)
                dA = lane_gather(A_dA) do S
                    LinearAlgebra.copytri!(S, ul, $isherm)
                    $(isherm ? :(real_diag!(S)) : nothing)
                end
                _add_product!(dC, s, α, dA, B)
            end
            _add_multiples!(
                dC, alpha, () -> BLAS.$fname(s, ul, one(T), A, B, zero(T), similar(C))
            )
            _add_multiples!(dC, beta, () -> C)
            lane_scatter!(C_dC, dC)
        end

        # Run primal computation.
        BLAS.$fname(s, ul, α, A, B, β, C)
        return C_dC
    end
    @eval function rrule!!(
        ::CoDual{typeof(BLAS.$fname)},
        side::CoDual{Char},
        uplo::CoDual{Char},
        alpha::CoDual{T},
        A_dA::CoDual{<:AbstractMatrix{T}},
        B_dB::CoDual{<:AbstractMatrix{T}},
        beta::CoDual{T},
        C_dC::CoDual{<:AbstractMatrix{T}},
    ) where {T<:$elty}

        # Extract primals.
        s = _blas_flag(side)
        ul = primal(uplo)
        α = primal(alpha)
        β = primal(beta)
        A, dA = arrayify(A_dA)
        B, dB = arrayify(B_dB)
        C, dC = arrayify(C_dC)

        # In this rule we optimise carefully for the special case a == 1 && b == 0, which
        # corresponds to simply multiplying symm(A) and B together, and writing the result to C.
        # This is an extremely common edge case, so it's important to do well for it.
        C_copy = copy(C)
        tmp_ref = Ref{Matrix{T}}()
        if (α == 1 && β == 0)
            BLAS.$fname(s, ul, α, A, B, β, C)
        else
            tmp = $(isherm ? BLAS.hemm : BLAS.symm)(s, ul, one(T), A, B)
            tmp_ref[] = tmp
            C .= _guarded_mul.(tmp, α) .+ _guarded_mul.(C, β)
        end

        function symm!_or_hemm!_adjoint(::NoRData)
            dα = (α == 1 && β == 0) ? dot(C, dC) : dot(tmp_ref[], dC)

            BLAS.copyto!(C, C_copy)

            # gradient w.r.t. A.
            # TODO: could be switched to BLAS.{sy,he}r2k! if Julia ever provides it.
            dA_tmp =
                s == 'L' ? BLAS.gemm('N', 'C', α', dC, B) : BLAS.gemm('C', 'N', α', B, dC)
            if ul == 'L'
                dA .+= LowerTriangular(dA_tmp)
                dA .+= $(isherm ? adjoint : transpose)(UpperTriangular(dA_tmp))
            else
                dA .+= $(isherm ? adjoint : transpose)(LowerTriangular(dA_tmp))
                dA .+= UpperTriangular(dA_tmp)
            end
            @inbounds for n in diagind(dA)
                dA[n] -= $(isherm ? :(real(dA_tmp[n])) : :(dA_tmp[n]))
            end

            # gradient w.r.t. B: dB += α' A' dC  (or α' dC A' if right)
            # if A is hermitian or real then A' = A, else A' = conj(A)
            BLAS.$fname(s, ul, α', $(isherm ? :A : :(conj(A))), dC, one(T), dB)

            # gradient w.r.t. beta.
            dβ = dot(C, dC)
            # Reusing C adds α/β directions to dα in forward-over-reverse; remove them.
            (α == 1 && β == 0) &&
                (dα -= _guarded_mul(dβ, β') + _guarded_mul(dα, α' - one(T)))

            # gradient w.r.t. C.
            dC .*= β'

            return (
                NoRData(), NoRData(), NoRData(), dα, NoRData(), NoRData(), dβ, NoRData()
            )
        end
        return C_dC, symm!_or_hemm!_adjoint
    end
end

for (fname, elty, relty) in (
    (:(syrk!), Float32, Float32),
    (:(syrk!), Float64, Float64),
    (:(syrk!), ComplexF32, ComplexF32),
    (:(syrk!), ComplexF64, ComplexF64),
    # note that α and β are real for herk
    (:(herk!), ComplexF32, Float32),
    (:(herk!), ComplexF64, Float64),
)
    isherm = fname == :(herk!)

    @eval @is_primitive(
        MinimalCtx,
        Tuple{
            typeof(BLAS.$fname),
            Char,
            Char,
            $relty,
            AbstractVecOrMat{$elty},
            $relty,
            AbstractMatrix{$elty},
        }
    )
    @eval function frule!!(
        ::Lifted{typeof(BLAS.$fname),N},
        _uplo::Lifted{Char},
        _t::Lifted{Char},
        α_dα::Lifted{$relty},
        A_dA::Lifted{<:AbstractVecOrMat{$elty}},
        β_dβ::Lifted{$relty},
        C_dC::Lifted{<:AbstractMatrix{$elty}},
    ) where {N}

        # Extract values from pairs.
        uplo = primal(_uplo)
        t = _blas_flag(_t)
        α, β = primal(α_dα), primal(β_dβ)
        A, C = primal(A_dA), primal(C_dC)

        # Compute Fréchet derivative.
        if N == 1
            mA, dA = matrixify(A, tangent_view(A_dA, 1))
            dC = tangent_view(C_dC, 1)
            dα, dβ = tangent(α_dα, 1), tangent(β_dβ, 1)
            BLAS.$(isherm ? :her2k! : :syr2k!)(uplo, t, $elty(α), mA, dA, β, dC)
            iszero(dα) || BLAS.$fname(uplo, t, dα, mA, one($relty), dC)
            if !iszero(dβ)
                dC .+= dβ .* (uplo == 'U' ? triu(C) : tril(C))
            end
            # BLAS will zero out the imaginary parts on the diagonal of C,
            # do the same on the tangent
            $(isherm ? :(real_diag!(dC)) : :())
        else
            # On the `uplo` triangle, dC = G + Gᴴ + β dC + dβ C + dα X with
            # G = α op(dA) op(A)ᴴ, X = op(A) op(A)ᴴ (ᵀ for syrk).
            dC = lane_gather(C_dC)
            G = similar(dC)
            tA = t == 'N' ? $(isherm ? 'C' : 'T') : 'N'
            BLAS.gemm!(
                'N',
                tA,
                $elty(α),
                matrixify(lane_gather(A_dA, t), 'R'),
                A,
                zero($elty),
                matrixify(G, 'R'),
            )
            iszero(α) && fill!(G, zero($elty))
            X, n = similar(C), size(C, 1)
            all(k -> iszero(tangent(α_dα, k)), 1:N) ||
                BLAS.$fname(uplo, t, one($relty), A, zero($relty), X)
            @inbounds for j in 1:n, k in 1:N, i in (uplo == 'U' ? (1:j) : (j:n))
                v = G[i, k, j] + $(isherm ? :(conj(G[j, k, i])) : :(G[j, k, i]))
                iszero(β) || (v += β * dC[i, k, j])
                dα, dβ = tangent(α_dα, k), tangent(β_dβ, k)
                iszero(dα) || (v += dα * X[i, j])
                iszero(dβ) || (v += dβ * C[i, j])
                dC[i, k, j] = $(isherm ? :(i == j ? real(v) : v) : :v)
            end
            lane_scatter!(C_dC, dC)
        end

        # Run primal computation.
        BLAS.$fname(uplo, t, α, A, β, C)

        return C_dC
    end
    @eval function rrule!!(
        ::CoDual{typeof(BLAS.$fname)},
        _uplo::CoDual{Char},
        _t::CoDual{Char},
        α_dα::CoDual{$relty},
        A_dA::CoDual{<:AbstractVecOrMat{$elty}},
        β_dβ::CoDual{$relty},
        C_dC::CoDual{<:AbstractMatrix{$elty}},
    )

        # Extract values from pairs.
        uplo = primal(_uplo)
        trans = _blas_flag(_t)
        α = primal(α_dα)
        A, dA = matrixify(A_dA)
        β = primal(β_dβ)
        C, dC = arrayify(C_dC)

        # Run forwards pass, and remember previous value of `C` for the reverse-pass.
        C_copy = collect(C)
        BLAS.$fname(uplo, trans, α, A, β, C)

        function syrk!_or_herk!_adjoint(::NoRData)
            # Restore previous state.
            C .= C_copy

            # Increment gradients.
            $(isherm ? :(real_diag!(dC)) : :())

            B = uplo == 'U' ? triu(dC) : tril(dC)
            ∇β = dot(C, B)
            $(isherm ? :(∇β = real(∇β)) : :())
            ∇α = dot(
                if trans == 'N'
                    A * $(isherm ? adjoint : transpose)(A)
                else
                    $(isherm ? adjoint : transpose)(A) * A
                end,
                B,
            )
            $(isherm ? :(∇α = real(∇α)) : :())

            M1 = B + $(isherm ? adjoint : transpose)(B)
            M2 = $(isherm ? :A : :(conj(A)))
            dA .+= α' .* (trans == 'N' ? M1 * M2 : M2 * M1)
            dC .= (uplo == 'U' ? tril!(dC, -1) : triu!(dC, 1)) .+ β' .* B

            return (NoRData(), NoRData(), NoRData(), ∇α, NoRData(), ∇β, NoRData())
        end

        return C_dC, syrk!_or_herk!_adjoint
    end
end

function real_diag!(dA::AbstractMatrix{<:Complex{<:BlasFloat}})
    @inbounds for n in diagind(dA)
        dA[n] = real(dA[n])
    end
end

@is_primitive(
    MinimalCtx,
    Tuple{
        typeof(BLAS.trmm!),Char,Char,Char,Char,P,AbstractMatrix{P},AbstractMatrix{P}
    } where {P<:BlasFloat}
)
function frule!!(
    ::Lifted{typeof(BLAS.trmm!),N},
    _side::Lifted{Char},
    _uplo::Lifted{Char},
    _ta::Lifted{Char},
    _diag::Lifted{Char},
    α_dα::Lifted{P},
    A_dA::Lifted{<:AbstractMatrix{P}},
    B_dB::Lifted{<:AbstractMatrix{P}},
) where {P<:BlasFloat,N}

    # Extract data.
    side = _blas_flag(_side)
    uplo = primal(_uplo)
    ta = _blas_flag(_ta)
    diag = _blas_flag(_diag)
    α = primal(α_dα)
    A, B = primal(A_dA), primal(B_dB)

    # For side 'L', dB := op(A) (α dB + dα B) + α op(dA) B.
    dB = lane_gather(B_dB)
    iszero(α) ? fill!(dB, zero(P)) : isone(α) || (dB .*= α)
    _add_multiples!(dB, α_dα, () -> B)
    BLAS.trmm!(side, uplo, ta, diag, one(P), A, matrixify(dB, side))
    iszero(α) || _add_triangular_product!(dB, side, uplo, ta, diag, α, A_dA, B)
    for k in 1:N
        # As with a zero scale in BLAS, a non-finite `A` does not reach these lanes.
        iszero(α) && iszero(tangent(α_dα, k)) && fill!(view(dB,:,k,:), zero(P))
    end
    lane_scatter!(B_dB, dB)

    # Compute primal.
    BLAS.trmm!(side, uplo, ta, diag, α, A, B)
    return B_dB
end
function rrule!!(
    ::CoDual{typeof(BLAS.trmm!)},
    _side::CoDual{Char},
    _uplo::CoDual{Char},
    _ta::CoDual{Char},
    _diag::CoDual{Char},
    α_dα::CoDual{P},
    A_dA::CoDual{<:AbstractMatrix{P}},
    B_dB::CoDual{<:AbstractMatrix{P}},
) where {P<:BlasFloat}

    # Extract values.
    side = _blas_flag(_side)
    uplo = primal(_uplo)
    tA = _blas_flag(_ta)
    diag = _blas_flag(_diag)
    α = primal(α_dα)
    A, dA = arrayify(A_dA)
    B, dB = arrayify(B_dB)
    B_copy = copy(B)

    # Run primal.
    BLAS.trmm!(side, uplo, tA, diag, α, A, B)

    function trmm_adjoint(::NoRData)

        # Compute α gradient.
        ∇α = dot(B, dB) / α'

        # Restore initial state.
        B .= B_copy

        # Increment gradients.
        if side == 'L'
            if tA == 'T' && P <: BlasComplexFloat
                dA .+= α' .* tri!(conj(B) * transpose(dB), uplo, diag)
            elseif tA == 'N'
                dA .+= α' .* tri!(dB * B', uplo, diag)
            else
                dA .+= α .* tri!(B * dB', uplo, diag)
            end
        else
            if tA == 'T' && P <: BlasComplexFloat
                dA .+= α' .* tri!(transpose(dB) * conj(B), uplo, diag)
            elseif tA == 'N'
                dA .+= α' .* tri!(B' * dB, uplo, diag)
            else
                dA .+= α .* tri!(dB' * B, uplo, diag)
            end
        end

        # Compute dB tangent.
        if tA == 'T' && P <: BlasComplexFloat
            # conjugate-only of A
            BLAS.trmm!(side, uplo, 'N', diag, α', conj(A), dB)
        else
            BLAS.trmm!(side, uplo, tA == 'N' ? 'C' : 'N', diag, α', A, dB)
        end

        return tuple_fill(NoRData(), Val(5))..., ∇α, NoRData(), NoRData()
    end

    return B_dB, trmm_adjoint
end

@is_primitive(
    MinimalCtx,
    Tuple{
        typeof(BLAS.trsm!),Char,Char,Char,Char,P,AbstractMatrix{P},AbstractMatrix{P}
    } where {P<:BlasFloat},
)

function frule!!(
    ::Lifted{typeof(BLAS.trsm!),N},
    _side::Lifted{Char},
    _uplo::Lifted{Char},
    _t::Lifted{Char},
    _diag::Lifted{Char},
    α_dα::Lifted{P},
    A_dA::Lifted{<:AbstractMatrix{P}},
    B_dB::Lifted{<:AbstractMatrix{P}},
) where {P<:BlasFloat,N}

    # Extract parameters.
    side = _blas_flag(_side)
    uplo = primal(_uplo)
    trans = _blas_flag(_t)
    diag = _blas_flag(_diag)
    α = primal(α_dα)
    A, B = primal(A_dA), primal(B_dB)

    # With Y = op(A) \ B (side 'L'), dB := dα Y + op(A) \ (α dB - α op(dA) Y).
    dB = lane_gather(B_dB)
    iszero(α) ? fill!(dB, zero(P)) : isone(α) || (dB .*= α)
    Y = BLAS.trsm(side, uplo, trans, diag, one(P), A, B)
    iszero(α) || _add_triangular_product!(dB, side, uplo, trans, diag, -α, A_dA, Y)
    BLAS.trsm!(side, uplo, trans, diag, one(P), A, matrixify(dB, side))
    _add_multiples!(dB, α_dα, () -> Y)
    lane_scatter!(B_dB, dB)

    # Run primal computation.
    BLAS.trsm!(side, uplo, trans, diag, α, A, B)
    return B_dB
end

function rrule!!(
    ::CoDual{typeof(BLAS.trsm!)},
    _side::CoDual{Char},
    _uplo::CoDual{Char},
    _t::CoDual{Char},
    _diag::CoDual{Char},
    α_dα::CoDual{P},
    A_dA::CoDual{<:AbstractMatrix{P}},
    B_dB::CoDual{<:AbstractMatrix{P}},
) where {P<:BlasFloat}

    # Extract parameters.
    side = _blas_flag(_side)
    uplo = primal(_uplo)
    trans = _blas_flag(_t)
    diag = _blas_flag(_diag)
    α = primal(α_dα)
    A, dA = arrayify(A_dA)
    B, dB = arrayify(B_dB)

    # Copy memory which will be overwritten by primal computation.
    B_copy = copy(B)

    # Run primal computation.
    trsm!(side, uplo, trans, diag, α, A, B)

    function trsm_adjoint(::NoRData)
        # Compute α gradient.
        ∇α = dot(B, dB) / α'

        # Increment cotangents.
        if side == 'L'
            if trans == 'N'
                tmp = trsm!('L', uplo, 'C', diag, -one(P), A, dB * B')
            elseif trans == 'C'
                tmp = trsm!('R', uplo, 'C', diag, -one(P), A, B * dB')
            else
                tmp = trsm!('R', uplo, 'C', diag, -one(P), A, conj(B * dB'))
            end
            dA .+= tri!(tmp, uplo, diag)
        else
            if trans == 'N'
                tmp = trsm!('R', uplo, 'C', diag, -one(P), A, B'dB)
            elseif trans == 'C'
                tmp = trsm!('L', uplo, 'C', diag, -one(P), A, dB'B)
            else
                tmp = trsm!('L', uplo, 'C', diag, -one(P), A, conj(dB'B))
            end
            dA .+= tri!(tmp, uplo, diag)
        end

        # Restore initial state.
        B .= B_copy

        # Compute dB tangent.
        if trans == 'T'
            # conjugate-only of A
            BLAS.trsm!(side, uplo, 'N', diag, α', conj(A), dB)
        else
            BLAS.trsm!(side, uplo, trans == 'N' ? 'C' : 'N', diag, α', A, dB)
        end
        return tuple_fill(NoRData(), Val(5))..., ∇α, NoRData(), NoRData()
    end

    return B_dB, trsm_adjoint
end

function blas_matrices(rng::AbstractRNG, P::Type{<:BlasFloat}, p::Int, q::Int)
    # blas_matrices must return `Xs` with the same length as blas_vectors.
    Xs = Any[
        randn(rng, P, p, q),
        view(randn(rng, P, p + 5, 2q), 3:(p + 2), 1:2:(2q)),
        view(randn(rng, P, 3p, 3, 2q), (p + 1):(2p), 2, 1:2:(2q)),
        reshape(view(randn(rng, P, p * q + 5), 1:(p * q)), p, q),
    ]
    @static if VERSION >= v"1.11"
        # To match Memory in blas_vectors
        push!(Xs, randn(rng, P, p, q))
    end
    @assert all(X -> size(X) == (p, q), Xs)
    @assert all(Base.Fix2(isa, AbstractMatrix{P}), Xs)
    return Xs
end

function special_matrices(rng::AbstractRNG, P::Type{<:BlasFloat}, p::Int, q::Int)
    Xs = map(Diagonal, blas_vectors(rng, P, p))
    @assert all(X -> size(X) == (isa(X, Diagonal) ? (p, p) : (p, q)), Xs)
    @assert all(Base.Fix2(isa, AbstractMatrix{P}), Xs)
    return Xs
end

function invertible_blas_matrices(rng::AbstractRNG, P::Type{<:BlasFloat}, p::Int)
    return map(blas_matrices(rng, P, p, p)) do A
        U, _, V = svd(0.1 * A + I)
        λs = p > 1 ? collect(range(1.0, 2.0; length=p)) : [1.0]
        A .= collect(U * Diagonal(λs) * V')
        return A
    end
end

function positive_definite_blas_matrices(rng::AbstractRNG, P::Type{<:BlasFloat}, p::Int)
    return map(blas_matrices(rng, P, p, p)) do A
        A .= A'A + I
        return A
    end
end

function blas_vectors(rng::AbstractRNG, P::Type{<:BlasFloat}, p::Int; only_contiguous=false)
    xs = Any[
        randn(rng, P, p),
        view(randn(rng, P, p + 5), 3:(p + 2)),
        (only_contiguous ? collect : identity)(view(randn(rng, P, 3p, 3), 1:2:(2p), 2)),
        reshape(view(randn(rng, P, 1, p + 5), 1:1, 1:p), p),
    ]
    @static if VERSION >= v"1.11"
        push!(xs, Memory{P}(randn(rng, P, p)))
    end
    @assert all(x -> length(x) == p, xs)
    @assert all(Base.Fix2(isa, AbstractVector{P}), xs)
    return xs
end

# With an upper triangular `A`, an infinite `B[1, 1]` cannot reach the last row of a lane.
function _check_last_row_finite(mode, f, x...)
    s = map(z -> TestUtils._seed_lifted(Val(8), Xoshiro(1), z), (f, x...))
    frule!!(s...)
    return all(k -> all(isfinite, tangent(s[end], k)[end, :]), 1:8)
end

# BLAS tests are split by element type so that arrays for each precision can be GC'd
# before the next precision's arrays are allocated.
function hand_written_rule_test_cases(rng_ctor, ::Val{:blas}, P::Type{<:BlasFloat})
    t_flags = ['N', 'T', 'C']
    αs = [1.0, -0.25, 0.46 + 0.32im]
    βs = [0.0, 0.33, 0.39 + 0.27im]
    uplos = ['L', 'U']
    dAs = ['N', 'U']
    rng = rng_ctor(123456)

    regressions = if P in (Float64, ComplexF64)
        Any[
            (false, :none, nothing, BLAS.nrm2, 2, view(P[3, 9, 4], 1:2:3), 2),
            (false, :none, nothing, BLAS.scal!, 2, P(2), view(P[3, 9, 4], 1:2:3), 2),
            (
                false,
                :none,
                nothing,
                BLAS.axpy!,
                2,
                P(2),
                view(P[3, 9, 4], 1:2:3),
                2,
                ones(P, 2),
                1,
            ),
            (
                false,
                :none,
                (lb=1e-3, ub=50.0, is_primitive=false, mode=ReverseMode),
                norm,
                zeros(P, 32),
            ),
            (
                false,
                :none,
                (lb=1e-3, ub=50.0, is_primitive=false, mode=ForwardMode),
                BLAS.nrm2,
                zeros(P, 1),
            ),
        ]
    else
        Any[]
    end
    if P === Float64
        push!(
            regressions,
            (
                false,
                :none,
                (lb=1e-3, ub=50.0, unsafe_perturb=true),
                BLAS.nrm2,
                2,
                view(reinterpret(real(P), Complex{real(P)}[3 + 9im, 4 + 9im]), 1:2:4),
                2,
            ),
        )
        # `A * B` overflows unless `α` or `dα` scales it first.
        opts = (mode=ForwardMode, correctness_check=_check_last_row_finite)
        α, A, B = 1e-200, fill(1e10, 3, 3), [Inf; 1e300; 1e300;;]
        args = ('L', 'U', 'N', 'N', CoDual(α, α), CoDual(A, A), B)
        push!(regressions, (false, :none, opts, BLAS.trmm!, args...))
    end
    test_cases = vcat(
        regressions,

        #
        # BLAS LEVEL 1
        #

        # nrm2(n, x, incx)
        map_prod([5, 3], [1, 2]) do (n, incx)
            return map([randn(rng, P, 105)]) do x
                (false, :stability, nothing, BLAS.nrm2, n, x, incx)
            end
        end...,
        map_prod([1, 3, 11], [1, 2, 11]) do (n, incx)
            flags = (false, :stability, nothing)
            return (flags..., BLAS.scal!, n, randn(rng, P), randn(rng, P, n * incx), incx)
        end,

        # axpy!(n, a, x, incx, y, incy)
        map_prod([1, 3, 11], [1, 2], [1, 2]) do (n, incx, incy)
            flags = (false, :stability, nothing)
            return (
                flags...,
                BLAS.axpy!,
                n,
                randn(rng, P),
                randn(rng, P, n * incx),
                incx,
                randn(rng, P, n * incy),
                incy,
            )
        end,

        # axpy!(n, a, x, 1, y, 1) with mismatched X/Y wrapper types (Vector, SubArray,
        # ReshapedArray, ...) -- the sweep above always pairs same-type Vectors, which
        # would miss a primitive registration that wrongly ties X and Y to one concrete
        # type. `circshift` forces the mismatch: `blas_vectors` returns the same sequence
        # of types every call, so zipping two calls by index would just pair each type with
        # itself. `only_contiguous=true` since incx=incy=1 below isn't valid for
        # `blas_vectors`' one non-contiguous entry.
        let xs = blas_vectors(rng, P, 5; only_contiguous=true)
            map(xs, circshift(xs, 1)) do x, y
                (false, :stability, nothing, BLAS.axpy!, 5, randn(rng, P), x, 1, y, 1)
            end
        end...,

        # axpy!(n, a, x, incx, x, incx): X and Y are the same array.
        map_prod([1, 3, 11], [1, 2]) do (n, incx)
            flags = (false, :stability, nothing)
            x = randn(rng, P, n * incx)
            return (flags..., BLAS.axpy!, n, randn(rng, P), x, incx, x, incx)
        end,

        #
        # BLAS LEVEL 2
        #

        # gemv!
        map_prod(t_flags, [1, 3], [1, 2], αs, βs) do (tA, M, N, α, β)
            P <: BlasRealFloat && (imag(α) != 0 || imag(β) != 0) && return []

            As = [
                blas_matrices(rng, P, tA == 'N' ? M : N, tA == 'N' ? N : M)
                blas_vectors(rng, P, M; only_contiguous=true)
            ]
            xs = [blas_vectors(rng, P, N); blas_vectors(rng, P, tA == 'N' ? 1 : M)]
            ys = [blas_vectors(rng, P, M); blas_vectors(rng, P, tA == 'N' ? M : 1)]
            flags = (false, :stability, (lb=1e-3, ub=30.0))
            return map(As, xs, ys) do A, x, y
                (flags..., BLAS.gemv!, tA, P(α), A, x, P(β), y)
            end
        end...,

        # symv!, hemv!
        map_prod([BLAS.symv!, BLAS.hemv!], ['L', 'U'], αs, βs) do (f, uplo, α, β)
            P <: BlasRealFloat && f == BLAS.hemv! && return []
            P <: BlasRealFloat && (imag(α) != 0 || imag(β) != 0) && return []

            As = blas_matrices(rng, P, 5, 5)
            ys = blas_vectors(rng, P, 5)
            xs = blas_vectors(rng, P, 5)
            return map(As, xs, ys) do A, x, y
                (false, :stability, nothing, f, uplo, P(α), A, x, P(β), y)
            end
        end...,

        # trmv!
        map_prod(uplos, t_flags, dAs, [1, 3]) do (ul, tA, dA, N)
            As = blas_matrices(rng, P, N, N)
            bs = blas_vectors(rng, P, N)
            return map(As, bs) do A, b
                (false, :stability, nothing, BLAS.trmv!, ul, tA, dA, A, b)
            end
        end...,

        # trsv!
        let
            # This test is sensitive to the random seed
            rng = rng_ctor(123457)
            map_prod(uplos, t_flags, dAs, [1, 3]) do (ul, tA, dA, N)
                As = blas_matrices(rng, P, N, N)
                bs = blas_vectors(rng, P, N)
                return map(As, bs) do A, b
                    (false, :stability, nothing, BLAS.trsv!, ul, tA, dA, A, b)
                end
            end
        end...,
    )

    #
    # BLAS LEVEL 3
    #

    dαs = [0.0, 0.44, -0.20 + 0.38im]
    dβs = [0.0, -0.11, 0.86 + 0.44im]

    # 1.10 fails to infer part of a matmat product in the pullback
    perf_flag = VERSION < v"1.11-" ? :none : :stability

    # The tests are quite sensitive to the random inputs,
    # so each tested gemm! dispatch gets its own rng.

    # gemm! - matrix × matrix
    test_cases = append!(
        test_cases,
        let
            rng = rng_ctor(123456)
            map_prod(t_flags, t_flags, αs, βs, dαs, dβs) do (tA, tB, α, β, dα, dβ)
                P <: BlasRealFloat && (imag(α) != 0 || imag(β) != 0) && return []
                P <: BlasRealFloat && (imag(dα) != 0 || imag(dβ) != 0) && return []

                As = blas_matrices(rng, P, tA == 'N' ? 3 : 4, tA == 'N' ? 4 : 3)
                Bs = blas_matrices(rng, P, tB == 'N' ? 4 : 5, tB == 'N' ? 5 : 4)
                Cs = blas_matrices(rng, P, 3, 5)

                return map(As, Bs, Cs) do A, B, C
                    a_da = CoDual(P(α), P(dα))
                    b_db = CoDual(P(β), P(dβ))
                    (false, perf_flag, nothing, BLAS.gemm!, tA, tB, a_da, A, B, b_db, C)
                end
            end
        end...,
    )

    # gemm! - matrix × vector
    test_cases = append!(
        test_cases,
        let
            rng = rng_ctor(123457)
            map_prod(t_flags, αs, βs, dαs, dβs) do (tA, α, β, dα, dβ)
                P <: BlasRealFloat && (imag(α) != 0 || imag(β) != 0) && return []
                P <: BlasRealFloat && (imag(dα) != 0 || imag(dβ) != 0) && return []
                P <: BlasRealFloat && tA == 'C' && return []

                As = blas_matrices(rng, P, tA == 'N' ? 3 : 4, tA == 'N' ? 4 : 3)
                Bs = blas_vectors(rng, P, 4; only_contiguous=true)
                Cs = blas_matrices(rng, P, 3, 1)

                return map(As, Bs, Cs) do A, B, C
                    a_da = CoDual(P(α), P(dα))
                    b_db = CoDual(P(β), P(dβ))
                    (
                        false, perf_flag, nothing, BLAS.gemm!, tA, 'N', a_da, A, B, b_db, C
                    )
                end
            end
        end...,
    )

    # gemm! - vector × matrix
    test_cases = append!(
        test_cases,
        let
            rng = rng_ctor(123458)
            map_prod(['T', 'C'], t_flags, αs, βs, dαs, dβs) do (tA, tB, α, β, dα, dβ)
                P <: BlasRealFloat && (imag(α) != 0 || imag(β) != 0) && return []
                P <: BlasRealFloat && (imag(dα) != 0 || imag(dβ) != 0) && return []
                P <: BlasRealFloat && (tA == 'C' || tB == 'C') && return []

                As = blas_vectors(rng, P, 3; only_contiguous=true)
                Bs = blas_matrices(rng, P, tB == 'N' ? 3 : 5, tB == 'N' ? 5 : 3)
                Cs = blas_matrices(rng, P, 1, 5)

                return map(As, Bs, Cs) do A, B, C
                    a_da = CoDual(P(α), P(dα))
                    b_db = CoDual(P(β), P(dβ))
                    (false, perf_flag, nothing, BLAS.gemm!, tA, tB, a_da, A, B, b_db, C)
                end
            end
        end...,
    )

    # gemm! - vector × vector
    test_cases = append!(
        test_cases,
        let
            rng = rng_ctor(123459)
            map_prod(['T', 'C'], αs, βs, dαs, dβs) do (tA, α, β, dα, dβ)
                P <: BlasRealFloat && (imag(α) != 0 || imag(β) != 0) && return []
                P <: BlasRealFloat && (imag(dα) != 0 || imag(dβ) != 0) && return []
                P <: BlasRealFloat && tA == 'C' && return []

                As = blas_vectors(rng, P, 3; only_contiguous=true)
                Bs = blas_vectors(rng, P, 3; only_contiguous=true)
                Cs = blas_matrices(rng, P, 1, 1)

                return map(As, Bs, Cs) do A, B, C
                    a_da = CoDual(P(α), P(dα))
                    b_db = CoDual(P(β), P(dβ))
                    (
                        false, perf_flag, nothing, BLAS.gemm!, tA, 'N', a_da, A, B, b_db, C
                    )
                end
            end
        end...,
    )

    # symm! / hemm!
    test_cases = append!(
        test_cases,
        let
            rng = rng_ctor(123462)
            fs = P <: BlasRealFloat ? [BLAS.symm!] : [BLAS.symm!, BLAS.hemm!]
            map_prod(fs, ['L', 'R'], uplos) do (f, side, ul)
                R = side == 'L' ? 3 : 2
                As, Bs = blas_matrices(rng, P, R, R), blas_matrices(rng, P, 3, 2)
                return map(As, Bs, blas_matrices(rng, P, 3, 2)) do A, B, C
                    α, β = randn(rng, P, 2)
                    (false, perf_flag, nothing, f, side, ul, α, A, B, β, C)
                end
            end
        end...,
    )

    # syrk! / herk! — matrix input
    # syrk! accepts trans ∈ {'N','T'}; herk! (complex) accepts trans ∈ {'N','C'}
    syrk_herk_trans = P <: BlasComplexFloat ? ['N', 'C'] : ['N', 'T']
    test_cases = append!(
        test_cases,
        let
            rng = rng_ctor(123460)
            map_prod(uplos, syrk_herk_trans, αs, βs, dαs, dβs) do (ul, t, α, β, dα, dβ)
                P <: BlasRealFloat && (imag(α) != 0 || imag(β) != 0) && return []
                P <: BlasRealFloat && (imag(dα) != 0 || imag(dβ) != 0) && return []
                f = P <: BlasComplexFloat ? BLAS.herk! : BLAS.syrk!
                # herk! requires real-valued α, β (relty = real(P) for complex P)
                ra = P <: BlasComplexFloat ? real(P)(real(α)) : P(α)
                rb = P <: BlasComplexFloat ? real(P)(real(β)) : P(β)
                rda = P <: BlasComplexFloat ? real(P)(real(dα)) : P(dα)
                rdb = P <: BlasComplexFloat ? real(P)(real(dβ)) : P(dβ)
                nA, kA = t == 'N' ? (3, 2) : (2, 3)
                As = blas_matrices(rng, P, nA, kA)
                Cs = blas_matrices(rng, P, 3, 3)
                return map(As, Cs) do A, C
                    a_da = CoDual(ra, rda)
                    b_db = CoDual(rb, rdb)
                    (false, perf_flag, nothing, f, ul, t, a_da, A, b_db, C)
                end
            end
        end...,
    )

    # syrk! / herk! — vector input (fixes issue #786: mul!(C, v, v') via BLAS.syrk!)
    test_cases = append!(
        test_cases,
        let
            rng = rng_ctor(123461)
            map_prod(uplos, αs, βs, dαs, dβs) do (ul, α, β, dα, dβ)
                P <: BlasRealFloat && (imag(α) != 0 || imag(β) != 0) && return []
                P <: BlasRealFloat && (imag(dα) != 0 || imag(dβ) != 0) && return []
                f = P <: BlasComplexFloat ? BLAS.herk! : BLAS.syrk!
                ra = P <: BlasComplexFloat ? real(P)(real(α)) : P(α)
                rb = P <: BlasComplexFloat ? real(P)(real(β)) : P(β)
                rda = P <: BlasComplexFloat ? real(P)(real(dα)) : P(dα)
                rdb = P <: BlasComplexFloat ? real(P)(real(dβ)) : P(dβ)
                vs = blas_vectors(rng, P, 3; only_contiguous=true)
                Cs = blas_matrices(rng, P, 3, 3)
                return map(vs, Cs) do v, C
                    a_da = CoDual(ra, rda)
                    b_db = CoDual(rb, rdb)
                    (false, perf_flag, nothing, f, ul, 'N', a_da, v, b_db, C)
                end
            end
        end...,
    )

    # trmm!
    test_cases = append!(
        test_cases,
        let
            rng = rng_ctor(123456)
            map_prod(
                ['L', 'R'], uplos, t_flags, dAs, [1, 3], [1, 2], dαs
            ) do (side, ul, tA, dA, M, N, dα)
                P <: BlasRealFloat && imag(dα) != 0 && return []

                t = tA == 'N'
                R = side == 'L' ? M : N
                As = blas_matrices(rng, P, R, R)
                Bs = blas_matrices(rng, P, M, N)
                return map(As, Bs) do A, B
                    α_dα = CoDual(randn(rng, P), P(dα))
                    # 1.10 fails to infer part of a matmat product in the pullback
                    perf_flag = VERSION < v"1.11-" ? :none : :stability
                    (
                        false, perf_flag, nothing, BLAS.trmm!, side, ul, tA, dA, α_dα, A, B
                    )
                end
            end
        end...,
    )

    # trsm!
    test_cases = append!(
        test_cases,
        let
            rng = rng_ctor(123456)
            map_prod(
                ['L', 'R'], uplos, t_flags, dAs, [1, 3], [1, 2]
            ) do (side, ul, tA, dA, M, N)
                t = tA == 'N'
                R = side == 'L' ? M : N
                a = randn(rng, P)
                As = map(blas_matrices(rng, P, R, R)) do A
                    A[diagind(A)] .+= 1
                    return A
                end
                Bs = blas_matrices(rng, P, M, N)
                return map(As, Bs) do A, B
                    # 1.10 fails to infer part of a matmat product in the pullback
                    perf_flag = VERSION < v"1.11-" ? :none : :stability
                    (false, perf_flag, nothing, BLAS.trsm!, side, ul, tA, dA, a, A, B)
                end
            end
        end...,
    )

    memory = Any[]
    return test_cases, memory
end

function derived_rule_test_cases(rng_ctor, ::Val{:blas}, P::Type{<:BlasFloat})
    t_flags = ['N', 'T', 'C']
    rng = rng_ctor(123)
    test_cases = Any[]

    #
    # BLAS LEVEL 1
    #

    # dot (real types only)
    if P <: BlasRealFloat
        flags = (false, :none, nothing)
        append!(
            test_cases,
            [
                (flags..., BLAS.dot, 3, randn(rng, P, 5), 1, randn(rng, P, 4), 1),
                (flags..., BLAS.dot, 3, randn(rng, P, 6), 2, randn(rng, P, 4), 1),
                (flags..., BLAS.dot, 3, randn(rng, P, 6), 1, randn(rng, P, 9), 3),
                (flags..., BLAS.dot, 3, randn(rng, P, 12), 3, randn(rng, P, 9), 2),
            ],
        )
    end

    # dotc, dotu (complex types only)
    if !(P <: BlasRealFloat)
        flags = (false, :none, nothing)
        for f in [BLAS.dotc, BLAS.dotu]
            append!(
                test_cases,
                [
                    (flags..., f, 3, randn(rng, P, 5), 1, randn(rng, P, 4), 1),
                    (flags..., f, 3, randn(rng, P, 6), 2, randn(rng, P, 4), 1),
                    (flags..., f, 3, randn(rng, P, 6), 1, randn(rng, P, 9), 3),
                    (flags..., f, 3, randn(rng, P, 12), 3, randn(rng, P, 9), 2),
                ],
            )
        end
    end

    # nrm2
    push!(test_cases, (false, :none, nothing, BLAS.nrm2, randn(rng, P, 105)))
    push!(
        test_cases,
        (
            false,
            :none,
            (chunk_size=1,),
            x -> (GC.@preserve x BLAS.nrm2(length(x), pointer(x), 1)),
            randn(rng, P, 8),
        ),
    )

    # Hessians reach `axpy!` with `x === y` as pointers. OpenBLAS returns a wrong complex
    # result for it on x86_64.
    if P <: BlasRealFloat
        self_axpy!(a, x) = (y=view(x, 2:-1:1); BLAS.axpy!(a, y, y); x)
        opts = (mode=ForwardMode, chunk_size=1)
        push!(test_cases, (false, :none, opts, self_axpy!, P(2), P[3, 4]))
    end

    # A vector may grow between a level-1 call and its pullback. The operands of `dot` may
    # differ in shape, and the coefficient of `axpy!` may be of another type.
    grow_after(f, x) = (b=2 .* x; y=f(b); append!(b, x); (y, b))
    dot1, dot2 = P <: BlasRealFloat ? (BLAS.dot, BLAS.dot) : (BLAS.dotc, BLAS.dotu)
    M(b) = [b[1] b[3]; b[2] b[4]]
    for f in (
        b -> dot1(b, M(b)) * dot2(view(b, 1:2), view(M(b), 1, :)),
        b -> BLAS.nrm2(b) * BLAS.nrm2(view(b, 3:-2:1)),
        function (b)
            BLAS.scal!(b[1], b)
            BLAS.axpy!(real(b[2]), view(b, 1:1), view(b, 3:3))
            BLAS.axpy!(2, view(b, 1:1), view(b, 4:4))
            return nothing
        end,
    )
        push!(test_cases, (false, :none, (mode=ReverseMode,), grow_after, f, P[3, 4, 5, 6]))
    end

    #
    # BLAS LEVEL 3
    #

    # aliased gemm! — uses a fresh rng to avoid depending on the state left by the
    # level-1/2 tests above.
    aliased_gemm! = (tA, tB, a, b, A, C) -> BLAS.gemm!(tA, tB, a, A, A, b, C)
    rng_gemm = rng_ctor(123)
    append!(
        test_cases,
        map_prod(t_flags, t_flags) do (tA, tB)
            As = blas_matrices(rng_gemm, P, 5, 5)
            Bs = blas_matrices(rng_gemm, P, 5, 5)
            a = randn(rng_gemm, P)
            b = randn(rng_gemm, P)
            return map_prod(As, Bs) do (A, B)
                (false, :none, nothing, aliased_gemm!, tA, tB, a, b, A, B)
            end
        end...,
    )

    memory = Any[]
    return test_cases, memory
end

# Tests that are not specific to any BlasFloat precision.
function hand_written_rule_test_cases(rng_ctor, ::Val{:blas_basic})
    test_cases = Any[
        (
            false,
            :none,
            (
                is_primitive=false,
                correctness_check=(_, f, A) -> f(A) == (U ? [0 1; 0 0] : [0 0; 1 0]),
            ),
            A -> copyto!(A, StrictTriangle(A, Val(U))),
            ones(2, 2),
        ) for U in (true, false)
    ]
    for W in (UnitUpperTriangular, UnitLowerTriangular),
        O in (identity, UpperTriangular, LowerTriangular)

        push!(
            test_cases,
            (
                false,
                :none,
                (
                    mode=ReverseMode,
                    is_primitive=false,
                    correctness_check=(_, f, x) -> iszero(f(x)),
                ),
                x -> fill!(arrayify(x, fdata(zero_tangent(x)))[2], 0),
                O(W(zeros(2, 2))),
            ),
        )
    end
    push!(
        test_cases,
        (
            false,
            :none,
            (throws=(; msg="non-contiguous multidimensional array operands"),),
            BLAS.nrm2,
            2,
            view(ones(2, 2), 1:1, :),
            1,
        ),
    )
    return test_cases, Any[]
end
function derived_rule_test_cases(rng_ctor, ::Val{:blas_basic})
    test_cases = Any[
        (false, :stability, nothing, BLAS.get_num_threads),
        (false, :stability, nothing, BLAS.lbt_get_num_threads),
        (false, :stability, nothing, BLAS.set_num_threads, 1),
        (false, :stability, nothing, BLAS.lbt_set_num_threads, 1),
        (false, :none, nothing, x -> sum(complex(x) * x), rand(rng_ctor(123), 5, 5)),
    ]
    return test_cases, Any[]
end

# One Val per BlasFloat precision; each runs all BLAS tests for that type so GC can
# reclaim one precision's arrays before the next is allocated.
for P in (Float64, Float32, ComplexF64, ComplexF32)
    sym = Symbol(:blas_, P)
    @eval function hand_written_rule_test_cases(rng_ctor, ::Val{$(QuoteNode(sym))})
        return hand_written_rule_test_cases(rng_ctor, Val(:blas), $P)
    end
    @eval function derived_rule_test_cases(rng_ctor, ::Val{$(QuoteNode(sym))})
        return derived_rule_test_cases(rng_ctor, Val(:blas), $P)
    end
end
