# All of the code here purely exists to work around current performance limitations of
# Mooncake.jl. In order to prevent this from getting out of hand, there are several
# conventions to which we adhere when writing these rules:
# 1. for each rule, a comment is added containing a link to the issue or issues that are
#   believed to describe the deficiencies of Mooncake.jl which cause the rule to be needed.
# 2. the number of concrete types for which the signature is valid is finite, and all are
#   tested. For example, `Array{<:IEEEFloat}` is a permissible type. The only exception to
#   this is the dimension of an `Array` argument. For example, it is fine to write rules for
#   `Array{Float64}`, despite the fact that this technically includes `Array{Float64,1}`,
#   `Array{Float64,2}`, `Array{Float64,3}`, etc.
#   `Diagonal{<:IEEEFloat}` is not, on the other hand, permissible. This is because we do
#   not know what the type of its `diag` field is, and it _could_ be any `AbstractVector`.
#   Something more precise like `Diagonal{P, Vector{P}} where {P<:IEEEFloat}` is fine.
#   This convention ensures that we are confident the rules here provide a strict
#   improvement over what we currently have, and helps to prevent the addition of flakey
#   rules which cause robustness or correctness problems.

# Performance issue: https://github.com/chalk-lab/Mooncake.jl/issues/156
@is_primitive(DefaultCtx, Tuple{typeof(sum),Array{<:IEEEFloat}})
function frule!!(::Lifted{typeof(sum)}, x::Lifted{<:Array{P}}) where {P<:IEEEFloat}
    px, dxs = arrayify(x, Val(:read))
    return _lift_from_lanes(sum(px), map(sum, dxs))
end
function rrule!!(::CoDual{typeof(sum)}, x::CoDual{<:Array{P}}) where {P<:IEEEFloat}
    dx = x.dx
    function sum_pb!!(dz::P)
        dx .+= dz
        return NoRData(), NoRData()
    end
    return zero_fcodual(sum(identity, x.x)), sum_pb!!
end

# Performance issue: https://github.com/chalk-lab/Mooncake.jl/issues/156
@is_primitive(DefaultCtx, Tuple{typeof(sum),ContiguousSubVector{<:IEEEFloat}})
function frule!!(
    ::Lifted{typeof(sum)}, x::Lifted{ContiguousSubVector{P}}
) where {P<:IEEEFloat}
    px, dxs = arrayify(x, Val(:read))
    return _lift_from_lanes(sum(px), map(sum, dxs))
end
function rrule!!(
    ::CoDual{typeof(sum)}, x::CoDual{ContiguousSubVector{P}}
) where {P<:IEEEFloat}
    px, dx = arrayify(x)
    function sum_view_pb!!(dz::P)
        dx .+= dz
        return NoRData(), NoRData()
    end
    return zero_fcodual(sum(px)), sum_view_pb!!
end

# Performance issue: https://github.com/chalk-lab/Mooncake.jl/issues/156
@is_primitive(DefaultCtx, Tuple{typeof(sum),typeof(abs2),Array{<:IEEEFloat}})
function frule!!(
    ::Lifted{typeof(sum)}, ::Lifted{typeof(abs2)}, x::Lifted{<:Array{P}}
) where {P<:IEEEFloat}
    px, dxs = arrayify(x, Val(:read))
    return _lift_from_lanes(sum(abs2, px), map(dx -> 2 * dot(px, dx), dxs))
end
function rrule!!(
    ::CoDual{typeof(sum)}, ::CoDual{typeof(abs2)}, x::CoDual{<:Array{P}}
) where {P<:IEEEFloat}
    function sum_abs2_pb!!(dz::P)
        x.dx .+= 2 .* x.x .* dz
        return NoRData(), NoRData(), NoRData()
    end
    return zero_fcodual(sum(abs2, x.x)), sum_abs2_pb!!
end

# Without this, `A * B` differentiates through the in-place `gemm!` rule, which copies the
# output buffer so that the pullback can restore it. `*` allocates that buffer fresh, so
# the copy is pure overhead.
@is_primitive DefaultCtx Tuple{typeof(*),Matrix{P},Matrix{P}} where {P<:BlasRealFloat}
function frule!!(
    ::Lifted{typeof(*)}, A::Lifted{<:Matrix{P},N}, B::Lifted{<:Matrix{P},N}
) where {P<:BlasRealFloat,N}
    pA, pB = primal(A), primal(B)
    C = uninit_lifted(Val(N), pA * pB)
    N == 1 || return _scatter_lanes!(C, _mul_lanes(C, A, B, true, false))
    dA, dB = _blas_lane_partial(A, 1), _blas_lane_partial(B, 1)
    dC = _blas_lane_partial(C, 1)
    mul!(dC, dA, pB)
    mul!(dC, pA, dB, one(P), one(P))
    return C
end
function rrule!!(
    ::CoDual{typeof(*)}, A::CoDual{<:Matrix{P}}, B::CoDual{<:Matrix{P}}
) where {P<:BlasRealFloat}
    pA, dA = arrayify(A)
    pB, dB = arrayify(B)
    C = pA * pB
    dC = zero(C)
    function matmul_pb!!(::NoRData)
        mul!(dA, dC, transpose(pB), one(P), one(P))
        mul!(dB, transpose(pA), dC, one(P), one(P))
        return NoRData(), NoRData(), NoRData()
    end
    return CoDual(C, dC), matmul_pb!!
end

# `StridedArray` admits `AbstractGPUArray <: DenseArray`; the scalar loops and `arrayify`
# need `Array` or `Memory` storage, so other dense arrays fall back to stdlib `mul!`.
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

const _CPUStridedOrAdjTransMatrix{T} = Union{
    _CPUStridedArray{T,2},
    Adjoint{T,<:_CPUStridedArray{T,2}},
    Transpose{T,<:_CPUStridedArray{T,2}},
    Adjoint{T,<:Transpose{T,<:_CPUStridedArray{T,2}}},
    Transpose{T,<:Adjoint{T,<:_CPUStridedArray{T,2}}},
}
@static if VERSION < v"1.11-"
    const _CPUStridedOrAdjTransVecOrMat{T} = Union{
        _CPUStridedArray{T,1},_CPUStridedOrAdjTransMatrix{T}
    }
else
    const _CPUStridedOrAdjTransVecOrMat{T} = Union{
        Memory{T},_CPUStridedArray{T,1},_CPUStridedOrAdjTransMatrix{T}
    }
end

# Finite zero products must retain their derivatives in forward-over-reverse AD.
@inline function _mul_guarded_scale(d, x)
    return iszero(d) && !isfinite(x) ? zero(d*x) : d*x
end

# Lanes of `α (dA B + A dB) + β dC` for matrix `B`, one `mul!` per factor for all lanes.
function _mul_lanes(c::Lifted{<:Any,N}, a::Lifted, b::Lifted, α, β) where {N}
    C = primal(c)
    dC = iszero(β) ? Array{eltype(C),3}(undef, size(C, 1), N, size(C, 2)) : _lanes(c)
    mul!(_flat(dC, 'L'), primal(a), _flat(_lanes(b), 'L'), α, β)
    mul!(_flat(dC, 'R'), _flat(_lanes(a), 'R'), primal(b), α, true)
    return dC
end

@inline function _mul_add!(dX::Adjoint, left, right, alpha)
    return _mul_add!(parent(dX), adjoint(right), adjoint(left), conj(alpha))
end
@inline function _mul_add!(dX::Transpose, left, right, alpha)
    return _mul_add!(parent(dX), transpose(right), transpose(left), alpha)
end
@inline function _mul_add!(dX, left, right, alpha)
    return mul!(dX, left, right, alpha, one(eltype(dX)))
end

# Performance issue: https://github.com/chalk-lab/Mooncake.jl/issues/1396
# Stdlib `mul!` skips A·B when α = 0; its generic kernels skip α at one and C at β = 0.
# Exception to convention 2: strided coefficient correctness requires an open signature;
# every named element type and wrapper kind is tested.
# Strided rules and the overlay require `C` to overlap neither `A` nor `B`, as stdlib does.
const _CPUStridedMulSig{T} = Tuple{
    typeof(mul!),
    _CPUStridedOrAdjTransVecOrMat{T},
    _CPUStridedOrAdjTransMatrix{T},
    _CPUStridedOrAdjTransVecOrMat{T},
    Union{Bool,IEEEFloat,T},
    Union{Bool,IEEEFloat,T},
}

@is_primitive MinimalCtx _CPUStridedMulSig{<:Union{BlasFloat,HalfFloat}}

function may_match_primitive(
    ::Type{<:Union{MinimalCtx,DefaultCtx}},
    ::Type{<:Mode},
    @nospecialize(S::Type{<:Tuple{typeof(mul!),Any,Any,Any,Any,Any}}),
)
    typeintersect(S, _CPUStridedMulSig) === Union{} && return false
    # `_CPUStridedMulSig` leaves `T` unbounded; re-impose the `@is_primitive` bound on
    # exactly pinned array eltypes and concrete coefficients.
    for i in 2:4
        A = fieldtype(S, i)
        T = eltype(A)
        A <: AbstractArray{T} &&
            !(T <: Union{BlasFloat,HalfFloat} || _is_ieee_or_bfloat(T)) &&
            return false
    end
    for i in 5:6
        T = fieldtype(S, i)
        isconcretetype(T) &&
            !(T <: Union{Bool,IEEEFloat,BlasFloat,HalfFloat} || _is_ieee_or_bfloat(T)) &&
            return false
    end
    return true
end

@inline function frule!!(
    ::Lifted{typeof(mul!)},
    c::Lifted{<:_CPUStridedOrAdjTransVecOrMat{T}},
    a::Lifted{<:_CPUStridedOrAdjTransMatrix{T}},
    b::Lifted{<:_CPUStridedOrAdjTransVecOrMat{T}},
    alpha::Lifted{<:Union{Bool,IEEEFloat,T}},
    beta::Lifted{<:Union{Bool,IEEEFloat,T}},
) where {T<:Union{BlasFloat,HalfFloat}}
    return _mul_frule!!(c, a, b, alpha, beta)
end

@inline function _mul_frule!!(
    c::Lifted{<:_CPUStridedOrAdjTransVecOrMat{T},N},
    a::Lifted{<:_CPUStridedOrAdjTransMatrix{T},N},
    b::Lifted{<:_CPUStridedOrAdjTransVecOrMat{T},N},
    alpha::Lifted{<:Union{Bool,IEEEFloat,T},N},
    beta::Lifted{<:Union{Bool,IEEEFloat,T},N},
) where {T,N}
    C, A, B = primal(c), primal(a), primal(b)
    pa, pb = primal(alpha), primal(beta)
    if N == 1 || B isa AbstractVector
        sC, sA, sB = lane_scratch(c), lane_scratch(a), lane_scratch(b)
        for k in 1:N
            dCk = lane_gather!(sC, c, k)
            dC = B isa AbstractVector && dCk isa AbstractMatrix ? view(dCk, :, 1) : dCk
            da = pa isa Bool ? zero(T) : tangent(alpha, k)
            db = pb isa Bool ? zero(T) : tangent(beta, k)
            mul!(dC, lane_gather!(sA, a, k), B, pa, pb)
            mul!(dC, A, lane_gather!(sB, b, k), pa, one(T))
            iszero(da) || mul!(dC, A, B, da, one(T))
            if !iszero(db)
                @inbounds @simd for i in eachindex(IndexLinear(), C, dC)
                    dC[i] += db * C[i]
                end
            end
            lane_scatter!(sC, c, k)
        end
    else
        dC = _mul_lanes(c, a, b, pa, pb)
        pa isa Bool || _axpy_lanes!(dC, alpha, () -> A * B)
        pb isa Bool || _axpy_lanes!(dC, beta, () -> C)
        _scatter_lanes!(c, dC)
    end
    mul!(C, A, B, pa, pb)
    return c
end

@inline function rrule!!(
    ::CoDual{typeof(mul!)},
    c::CoDual{<:_CPUStridedOrAdjTransVecOrMat{T}},
    a::CoDual{<:_CPUStridedOrAdjTransMatrix{T}},
    b::CoDual{<:_CPUStridedOrAdjTransVecOrMat{T}},
    alpha::CoDual{S},
    beta::CoDual{U},
) where {
    T<:Union{BlasFloat,HalfFloat},S<:Union{Bool,IEEEFloat,T},U<:Union{Bool,IEEEFloat,T}
}
    return _mul_rrule!!(c, a, b, alpha, beta)
end

@inline function _mul_rrule!!(
    c::CoDual{<:_CPUStridedOrAdjTransVecOrMat{T}},
    a::CoDual{<:_CPUStridedOrAdjTransMatrix{T}},
    b::CoDual{<:_CPUStridedOrAdjTransVecOrMat{T}},
    alpha::CoDual{S},
    beta::CoDual{U},
) where {T,S<:Union{Bool,IEEEFloat,T},U<:Union{Bool,IEEEFloat,T}}
    C, dC = arrayify(c)
    A, dA = arrayify(a)
    B, dB = arrayify(b)
    # Small outputs must not allocate a separate restoration buffer.
    # Some avoids a union-typed NamedTuple field, whose tangent type is Any.
    old = (
        small=ntuple(i -> i <= length(C) && length(C) <= 16 ? C[i] : zero(T), Val(16)),
        large=Some{Union{Nothing,Array{T,ndims(C)}}}(length(C) <= 16 ? nothing : copy(C)),
    )
    pa, pb = primal(alpha), primal(beta)
    mul!(C, A, B, pa, pb)
    function pullback(::NoRData)
        # Wider coefficients must not round through an input cotangent product.
        da = pa isa Bool ? NoRData() : zero(promote_type(T, Float32)) + zero(pa)
        from_output = !(pa isa Bool) && isone(pa) && iszero(pb)
        reuse_A = !from_output && da isa T && !iszero(pa) && size(C) == size(A)
        reuse_B = !from_output && da isa T && !iszero(pa) && !reuse_A && size(C) == size(B)
        if !(pa isa Bool) && !(reuse_A || reuse_B)
            dest = B isa AbstractVector && C isa AbstractMatrix ? view(C, :, 1) : C
            from_output || mul!(dest, A, B, one(T), zero(T))
            @inbounds @simd for i in eachindex(C)
                da += _mul_guarded_scale(oftype(da, dC[i]), conj(oftype(da, C[i])))
            end
        end
        # The transposed left factor avoids Julia 1.10's tiled outer-product buffers.
        left, right = if VERSION < v"1.11-" && T <: Float16 && B isa AbstractVector
            transpose(Base.ReshapedArray(dC, (1, length(dC)), ())),
            Base.ReshapedArray(B, (1, length(B)), ())
        else
            dC, adjoint(B)
        end
        # Keep zero coefficients in mul! calls so nested AD retains their directions.
        if reuse_A
            mul!(C, left, right, one(T), zero(T))
            @inbounds @simd for i in eachindex(C)
                v = C[i]
                dA[i] += conj(pa) * v
                da += _mul_guarded_scale(v, conj(A[i]))
            end
        else
            _mul_add!(dA, left, right, conj(pa))
        end
        if reuse_B
            mul!(C, adjoint(A), dC, one(T), zero(T))
            @inbounds @simd for i in eachindex(C)
                v = C[i]
                dB[i] += conj(pa) * v
                da += _mul_guarded_scale(v, conj(B[i]))
            end
        elseif B isa AbstractVector && dC isa AbstractMatrix
            mul!(dB, adjoint(A), view(dC, :, 1), conj(pa), one(T))
        else
            _mul_add!(dB, adjoint(A), dC, conj(pa))
        end
        large = something(old.large)
        db = zero(promote_type(T, Float32)) + zero(pb)
        @inbounds @simd for i in 1:length(C)
            v = (large === nothing ? old.small : large)[i]
            if !(pb isa Bool)
                # Zero dC[i] masks NaN C here; the BLAS rules' dot-based dβ stays NaN.
                db += _mul_guarded_scale(oftype(db, dC[i]), conj(oftype(db, v)))
            end
            dC[i] = if !isfinite(pb) && iszero(dC[i])
                zero(dC[i])
            else
                _mul_guarded_scale(conj(pb), dC[i])
            end
            C[i] = v
        end
        db = pb isa Bool ? NoRData() : db
        # Keep α and β in the correction so nested AD sees the unscaled product.
        if from_output
            da =
                (da - (pb isa Bool ? zero(da) : _mul_guarded_scale(conj(pb), db))) /
                conj(pa)
        end
        da = pa isa Bool ? da : S(S <: Real ? real(da) : da)
        db = pb isa Bool ? db : U(U <: Real ? real(db) : db)
        return NoRData(), NoRData(), NoRData(), NoRData(), da, db
    end
    return c, pullback
end

# `x ∈ {0, 1}` as a constant at every order of AD, signed zeros included.
_mul_constant(x::Real) = isone(x) ? one(x) : (signbit(x) ? -zero(x) : zero(x))
_mul_constant(x::Complex) = complex(_mul_constant(real(x)), _mul_constant(imag(x)))

const _MulCoef = Union{IEEEFloat,Complex{<:IEEEFloat}}
const _MulDest = let
    wrap(X) = Union{
        X,
        map(
            W -> W{<:Any,<:X},
            (Adjoint, Transpose, Diagonal, Bidiagonal, Tridiagonal, UpperTriangular),
        )...,
        LowerTriangular{<:Any,<:X},
        map(W -> W{<:Any,<:Any,<:X}, (SubArray, Base.ReshapedArray))...,
    }
    wrap(wrap(wrap(Union{_CPUDenseArray,_CPUStridedArray})))
end

# Stdlib coefficient shortcuts discard derivatives; zero-valued add-backs restore them.
for (Tα, Tβ) in ((_MulCoef, Number), (Number, _MulCoef), (_MulCoef, _MulCoef))
    @eval @mooncake_overlay function mul!(C::_MulDest, A, B, α::$Tα, β::$Tβ)
        fa = (α isa _MulCoef) && (iszero(α) || isone(α))
        fb = (β isa _MulCoef) && (iszero(β) || isone(β))
        a, b = fa ? _mul_constant(α) : α, fb ? _mul_constant(β) : β
        T = promote_type(eltype(C), eltype(A), eltype(B))
        P = fa ? mul!(similar(C, T, size(C)), A, B, true, false) : C
        X = fb ? copy(C) : C
        invoke(mul!, Tuple{typeof(C),typeof(A),typeof(B),Number,Number}, C, A, B, a, b)
        fa && _add_scaled!(C, P, α - a)
        fb && _add_scaled!(C, X, β - b)
        return C
    end
end

# `C + δ X`, leaving `C` untouched at δ == 0, so signed zeros and non-finite values survive.
# Array rules for this primitive avoid slower AD through inline broadcast.
_add_scaled!(C, X, δ) = (C .= _add_scaled.(C, X, δ))
_add_scaled(c, x, δ) = iszero(δ) ? c : c + δ * x
@is_primitive MinimalCtx Tuple{typeof(_add_scaled),Number,Number,Number}
_coef_tangent(x::Lifted, k) = tangent(x, k) isa NoTangent ? false : tangent(x, k)
function _coef_rdata(x, v)
    tangent_type(typeof(x)) == NoTangent && return NoRData()
    return oftype(x, x isa Real ? real(v) : v)
end
# Array rules require zero δ and matching concrete element types accepted by `arrayify`.
for P in Base.uniontypes(Union{BlasFloat,HalfFloat})
    @eval @is_primitive MinimalCtx Tuple{
        typeof(_add_scaled!),_CPUStridedArray{$P},_CPUStridedArray{$P},Number
    }
end
function frule!!(
    ::Lifted{typeof(_add_scaled!)}, C::Lifted{<:Any,N}, X::Lifted, δ::Lifted
) where {N}
    dCs, pX = last(arrayify(C)), primal(X)
    iszero(primal(δ)) || throw(ArgumentError("`_add_scaled!` rules require δ == 0"))
    for k in 1:N
        dδ = _coef_tangent(δ, k)
        iszero(dδ) || (dCs[k] .+= _mul_guarded_scale.(dδ, pX))
    end
    return C
end
function rrule!!(::CoDual{typeof(_add_scaled!)}, C::CoDual, X::CoDual, δ::CoDual)
    (pC, dC), (pX, dX) = arrayify(C), arrayify(X)
    d = primal(δ)
    iszero(d) || throw(ArgumentError("`_add_scaled!` rules require δ == 0"))
    # Forward-over-reverse AD must see δ X.
    pC .= _add_scaled.(pC, pX, d)
    function add_scaled_pb!!(::NoRData)
        dd = zero(promote_type(eltype(dC), eltype(pX)))
        @inbounds for i in eachindex(dC, pX)
            dd += _mul_guarded_scale(dC[i], conj(pX[i]))
        end
        dX .+= _mul_guarded_scale.(conj(d), dC)
        return NoRData(), NoRData(), NoRData(), _coef_rdata(d, dd)
    end
    return C, add_scaled_pb!!
end

function frule!!(
    ::Lifted{typeof(_add_scaled)}, c::Lifted{<:Any,N}, x::Lifted, δ::Lifted
) where {N}
    g, y = _mul_guarded_scale, _add_scaled(primal(c), primal(x), primal(δ))
    tangent_type(typeof(y)) == NoTangent && return zero_lifted(Val(N), y)
    dys = ntuple(Val(N)) do k
        dy =
            _coef_tangent(c, k) +
            g(_coef_tangent(δ, k), primal(x)) +
            g(primal(δ), _coef_tangent(x, k))
        _coef_rdata(y, dy)
    end
    return _lift_from_lanes(y, dys)
end
function rrule!!(::CoDual{typeof(_add_scaled)}, c::CoDual, x::CoDual, δ::CoDual)
    pc, px, d = primal(c), primal(x), primal(δ)
    function add_scaled_pb!!(dy)
        dy = dy isa NoRData ? false : dy
        g = _mul_guarded_scale
        dc, dx = _coef_rdata(pc, dy), _coef_rdata(px, g(conj(d), dy))
        return NoRData(), dc, dx, _coef_rdata(d, g(dy, conj(px)))
    end
    return zero_fcodual(_add_scaled(pc, px, d)), add_scaled_pb!!
end

# Differentiating the generic implementation element by element costs more than the rules
# either side of it; `Distances.pairwise(...; dims=1)` reaches it on every call.
@is_primitive DefaultCtx Tuple{typeof(permutedims),Matrix{P}} where {P<:IEEEFloat}
function frule!!(::Lifted{typeof(permutedims)}, x::Lifted{<:Matrix{P}}) where {P<:IEEEFloat}
    px, dxs = arrayify(x)
    return _lift_from_lanes(permutedims(px), map(permutedims, dxs))
end
function rrule!!(::CoDual{typeof(permutedims)}, x::CoDual{<:Matrix{P}}) where {P<:IEEEFloat}
    px, dx = arrayify(x)
    y = permutedims(px)
    dy = zero(y)
    function permutedims_pb!!(::NoRData)
        dx .+= transpose(dy)
        return NoRData(), NoRData()
    end
    return CoDual(y, dy), permutedims_pb!!
end

# Matrices only: `kron(::Vector, ::Vector)` returns a `Vector`, which these rules would
# widen to a `Matrix` by matrixifying their factors.
const KronFactor{T} = Union{
    _CPUStridedArray{T,2},
    UpperTriangular{T,<:_CPUStridedArray{T,2}},
    LowerTriangular{T,<:_CPUStridedArray{T,2}},
}

# Both `kron` pullbacks contract `dy` against one factor to accumulate into the other. The
# contraction is dense, so it goes through `densify_tangent` /
# `increment_densified_tangent!!`. Read as `P x M x Q x N`, both contractions read the same
# element of `dy`, so a single pass in memory order serves both. A `gemv` per `(q, n)` block
# is slower at every shape measured: the blocks are small enough that BLAS call overhead
# dominates.
function _kron_pb!(dx1, dx2, dy, px1, px2)
    T = eltype(px1)
    M, N = size(px1)
    P, Q = size(px2)
    W = reshape(dy, P, M, Q, N)
    t1 = densify_tangent(dx1)
    t2 = densify_tangent(dx2)
    @inbounds for n in 1:N, q in 1:Q, i in 1:M
        acc = zero(T)
        x1 = px1[i, n]
        @simd for k in 1:P
            w = W[k, i, q, n]
            acc += w * px2[k, q]
            t2[k, q] += w * x1
        end
        t1[i, n] += acc
    end
    increment_densified_tangent!!(dx1, t1)
    increment_densified_tangent!!(dx2, t2)
    return nothing
end

# https://github.com/chalk-lab/Mooncake.jl/issues/526
@is_primitive DefaultCtx Tuple{
    typeof(LinearAlgebra._kron!),_CPUStridedArray{T,2},KronFactor{T},KronFactor{T}
} where {T<:IEEEFloat}
function Mooncake.frule!!(
    ::Lifted{typeof(LinearAlgebra._kron!),N},
    out::Lifted{<:_CPUStridedArray{<:T,2}},
    x1::Lifted{<:KronFactor{<:T}},
    x2::Lifted{<:KronFactor{<:T}},
) where {T<:Base.IEEEFloat,N}
    pout, douts = arrayify(out)
    px1, dx1s = arrayify(x1)
    px2, dx2s = arrayify(x2)
    LinearAlgebra._kron!(pout, px1, px2)
    # manually compute dout .= kron(dx1, px2) .+ kron(px1, dx2), otherwise performance
    # suffers
    for (dout, dx1, dx2) in zip(douts, dx1s, dx2s)
        m = firstindex(dout)
        for j in axes(px1, 2), l in axes(px2, 2), i in axes(px1, 1)
            x1ij = px1[i, j]
            dx1ij = dx1[i, j]
            for k in axes(px2, 1)
                dout[m] = (x1ij * dx2[k, l]) + (dx1ij * px2[k, l])
                m += 1
            end
        end
    end
    return out
end
function Mooncake.rrule!!(
    ::CoDual{typeof(LinearAlgebra._kron!)},
    out::CoDual{<:_CPUStridedArray{<:T,2}},
    x1::CoDual{<:KronFactor{<:T}},
    x2::CoDual{<:KronFactor{<:T}},
) where {T<:Base.IEEEFloat}
    pout, dout = arrayify(out)
    px1, dx1 = arrayify(x1)
    px2, dx2 = arrayify(x2)
    old_pout = copy(pout)
    LinearAlgebra._kron!(pout, px1, px2)
    function _kron!_pb!!(::NoRData)
        _kron_pb!(dx1, dx2, dout, px1, px2)
        copyto!(pout, old_pout)
        fill!(dout, zero(T))
        return NoRData(), NoRData(), NoRData(), NoRData()
    end
    return out, _kron!_pb!!
end

# Using the rule for `_kron!` above makes performance on `kron` better, but still not as
# good as it _could_ be. To maximise performance we need a rule specifically for `kron`
# itself. See https://github.com/chalk-lab/Mooncake.jl/pull/886
@is_primitive DefaultCtx ReverseMode Tuple{
    typeof(kron),KronFactor{T},KronFactor{T}
} where {T<:IEEEFloat}
function Mooncake.rrule!!(
    ::CoDual{typeof(kron)}, x1::CoDual{<:KronFactor{<:T}}, x2::CoDual{<:KronFactor{<:T}}
) where {T<:Base.IEEEFloat}
    px1, dx1 = arrayify(x1)
    px2, dx2 = arrayify(x2)
    y = kron(px1, px2)
    dy = zero(y)
    function kron_pb!!(::NoRData)
        _kron_pb!(dx1, dx2, dy, px1, px2)
        return NoRData(), NoRData(), NoRData()
    end
    return CoDual(y, dy), kron_pb!!
end

function hand_written_rule_test_cases(rng_ctor, ::Val{:performance_patches})
    rng = rng_ctor(123)
    sum_sizes = [(11,), (11, 3)]
    precisions = [Float64, Float32, Float16]
    test_cases = vcat(
        Any[],
        # sum(x)
        map_prod(sum_sizes, precisions) do (sz, P)
            flags = (P == Float16 ? true : false, :stability_and_allocs, nothing)
            return (flags..., sum, randn(rng, P, sz...))
        end,

        # sum(view(x, a:b))
        map(precisions) do P
            flags = (P == Float16 ? true : false, :stability_and_allocs, nothing)
            return (flags..., sum, view(randn(rng, P, 11), 2:9))
        end,

        # sum(abs2, x)
        map_prod(sum_sizes, precisions) do (sz, P)
            flags = (P == Float16 ? true : false, :stability_and_allocs, nothing)
            return (flags..., sum, abs2, randn(rng, P, sz...))
        end,

        # _kron!(x, y)
        map(precisions) do (P)
            return (
                true,
                :none,
                nothing,
                LinearAlgebra._kron!,
                zeros(P, 50, 50),
                randn(rng, P, 5, 5),
                randn(rng, P, 10, 10),
            )
        end,

        # permutedims(x)
        map([Float64, Float32]) do P
            return (false, :stability, nothing, permutedims, randn(rng, P, 7, 11))
        end,

        # x * y
        map([Float64, Float32]) do P
            return (
                false, :stability, nothing, *, randn(rng, P, 7, 11), randn(rng, P, 11, 5)
            )
        end,
    )
    push!(
        test_cases,
        (false, :stability, nothing, _add_scaled, -0.0, 2.0, 0.0),
        (false, :stability, nothing, _add_scaled, 1.0+0.0im, 2.0+1.0im, 0.0),
        (false, :none, nothing, _add_scaled!, view(randn(rng, 3), 1:2), ones(2), 0.0),
    )
    P = Float16
    push!(
        test_cases,
        (
            false,
            :none,
            nothing,
            mul!,
            ones(P, 2, 2),
            zeros(P, 2, 2),
            zeros(P, 2, 2),
            true,
            zero(P),
        ),
    )
    A = P[0.2 0.3; 0.4 0.5]
    B = P[0.3 0.4; 0.5 0.6]
    append!(
        test_cases,
        [
            (true, :none, nothing, mul!, zeros(P, 2, 2), A, A, true, false),
            (true, :none, nothing, mul!, ones(P, 2, 2), A, B, false, true),
            (
                true,
                :none,
                nothing,
                mul!,
                zeros(P, 2, 2),
                transpose(A),
                adjoint(B),
                true,
                false,
            ),
            (true, :none, nothing, mul!, ones(P, 2, 2), A, B, P(0.5), zero(P)),
            (true, :none, nothing, mul!, zeros(P, 2, 2), A, B, P(0.5), zero(P)),
            (true, :none, nothing, mul!, ones(P, 2, 2), A, B, true, P(0.25)),
            (true, :none, nothing, mul!, ones(P, 2, 2), A, B, P(0.5), true),
        ],
    )
    for (wrap_a, wrap_b) in
        ((identity, transpose), (transpose, adjoint), (adjoint, identity))
        X = wrap_a(view(reshape(copy(A), 2, 2, 1),:,:,1))
        Y = wrap_b(view(reshape(copy(B), 2, 2, 1),:,:,1))
        C = view(fill(P(0.1), 2, 2, 1),:,:,1)
        push!(test_cases, (true, :none, nothing, mul!, C, X, Y, P(0.5), P(0.25)))
    end
    memory = Any[]
    return test_cases, memory
end

_square_matmul(x) = x * x

function derived_rule_test_cases(rng_ctor, ::Val{:performance_patches})
    rng = rng_ctor(123)
    precisions = [Float64, Float32]
    test_cases = vcat(
        Any[],
        map(precisions) do (P)
            return (
                false,
                :none,
                nothing,
                LinearAlgebra.kron,
                randn(rng, P, 5, 5),
                UpperTriangular(randn(rng, P, 10, 10)),
            )
        end,
        map(precisions) do (P)
            return (
                false,
                :none,
                nothing,
                LinearAlgebra.kron,
                randn(rng, P, 5, 5),
                LowerTriangular(randn(rng, P, 10, 10)),
            )
        end,
        map(precisions) do (P)
            return (
                false,
                :none,
                nothing,
                LinearAlgebra.kron,
                UpperTriangular(randn(rng, P, 5, 5)),
                LowerTriangular(randn(rng, P, 10, 10)),
            )
        end,
        map(precisions) do (P)
            return (
                false,
                :none,
                nothing,
                LinearAlgebra.kron,
                view(randn(rng, P, 5, 5), 1:5, 1:5),
                LowerTriangular(randn(rng, P, 10, 10)),
            )
        end,
        map(precisions) do (P)
            return (
                false,
                :none,
                nothing,
                LinearAlgebra.kron,
                view(randn(rng, P, 5, 5), 1:5, 1:5),
                UpperTriangular(randn(rng, P, 10, 10)),
            )
        end,
        # `A * A` aliases the rule's arguments, so `dA === dB` and the pullback must
        # accumulate both terms into the one array.
        map(precisions) do (P)
            return (false, :none, nothing, _square_matmul, randn(rng, P, 5, 5))
        end,
    )
    push!(
        test_cases,
        (false, :none, nothing, _mul_guarded_scale, 0.0, 2.0),
        (false, :none, nothing, _mul_guarded_scale, 0.0+0.0im, 2.0+1.0im),
    )
    for T in (Float64, ComplexF64),
        (a, b) in ((one(T), zero(T)), (zero(T), zero(T)), (true, zero(T)))

        n = iszero(a) ? 1 : 2
        A, B = fill(T(0.25), n, n), fill(T(0.5), n, n)
        T <: Complex && (A .+= T(0.2im); B .-= T(0.3im))
        push!(test_cases, (false, :none, nothing, mul!, ones(T, n, n), A, B, a, b))
    end
    let A = Float32[0.25 0.75; 0.5 1.0], B = reverse(A; dims=1)
        push!(
            test_cases, (false, :none, nothing, mul!, ones(Float32, 2, 2), A, B, 1.0, 0.0)
        )
    end
    for (wrap, n, a, b) in (
        (adjoint, 1, 1.0+0.0im, 0.0+0.0im),
        (transpose, 1, 1.0+0.0im, 0.0+0.0im),
        (adjoint, 17, 0.7+0.2im, -0.2+0.3im),
    )
        T = ComplexF64
        push!(
            test_cases,
            (
                false,
                :none,
                nothing,
                mul!,
                wrap(randn(rng, T, 1, n)),
                randn(rng, T, n, 2),
                randn(rng, T, 2, 1),
                a,
                b,
            ),
        )
    end
    let T = ComplexF64
        for (wrap, A, B) in (
            (adjoint ∘ transpose, fill(T(0.2+0.3im), 1, 1), fill(T(0.4-0.1im), 1, 1)),
            (transpose ∘ adjoint, fill(T(0.2+0.3im), 1, 1), fill(T(0.4-0.1im), 1, 1)),
            (adjoint, randn(rng, T, 1, 2), randn(rng, T, 2)),
            (transpose, randn(rng, T, 1, 2), randn(rng, T, 2)),
        )
            C = wrap(ones(T, 1, 1))
            push!(test_cases, (false, :none, nothing, mul!, C, A, B, one(T), zero(T)))
        end
    end
    # The pullback must retain α's direction in wrapped cotangent updates.
    f =
        a -> begin
            T = ComplexF64
            c, x, y = map(
                zero_fcodual,
                (
                    zeros(T, 1, 1),
                    adjoint(fill(T(0.4+0.2im), 1, 1)),
                    transpose(fill(T(1+im), 1, 1)),
                ),
            )
            _, pb = rrule!!(zero_fcodual(mul!), c, x, y, zero_fcodual(a), zero_fcodual(0.0))
            fill!(c.dx, one(T))
            pb(NoRData())
            sum(real, last(arrayify(x))) + sum(real, last(arrayify(y)))
        end
    push!(test_cases, (false, :none, nothing, f, 1.0))
    for shape in ((1,), (2,), (1, 1))
        T, a = ComplexF64, 0.7+0.1im
        m, k = first(shape), length(shape) == 1 ? 1 : 2
        A = fill(T(0.5+0.2im), m, k)
        B = fill(T(1-0.3im), k)
        push!(test_cases, (false, :none, nothing, mul!, ones(T, shape), A, B, a, zero(T)))
    end
    let T = ComplexF64
        push!(
            test_cases,
            (
                false,
                :none,
                nothing,
                mul!,
                view(ones(T, 3, 1), 1:2:3, :),
                view(fill(T(0.5+0.2im), 3, 1), 2:3, :),
                fill(T(1-0.3im), 1, 1),
                0.7+0.2im,
                -0.2+0.3im,
            ),
        )
    end
    for wrap in (transpose, adjoint), (a, b) in ((1.0, 0.0), (0.7+0.2im, -0.2+0.3im))
        n = a isa Real ? 2 : 1
        A, B = fill(0.5+0.2im, n, n), fill(1-0.3im, n, n)
        C = ones(ComplexF64, n, n)
        push!(test_cases, (false, :none, nothing, mul!, C, wrap(A), wrap(B), a, b))
    end
    push!(
        test_cases,
        (false, :none, nothing, mul!, ones(1, 1), zeros(1, 0), zeros(0, 1), 0.0, 0.0),
    )
    f = a -> sum(a * ones(2, 2) * ones(2, 2))
    push!(test_cases, (false, :none, nothing, f, 1.0))
    f =
        a -> real(
            sum(
                mul!(
                    fill(oftype(a, NaN), 3, 3),
                    ones(typeof(a), 3, 3),
                    ones(typeof(a), 3, 3),
                    a,
                    zero(a),
                ),
            ),
        )
    for T in (Float64, ComplexF64)
        push!(test_cases, (false, :none, nothing, f, one(T)))
    end
    # Scale β so the smallest finite-difference step survives conversion to Float16.
    for (r, c, wrap, a, k) in (
        (only, (1,), identity, (1, 0), (0,)),
        (only, (1,), identity, (1, 1), (1,)),
        (only, (1,), transpose, (1, 1), (1,)),
        (only, (1,), adjoint, (1, 1), (1,)),
        (sum, (2, 1), A -> view(A, 1:2:3, :), (3, 1), (1, 1)),
        (only, (1, 1), identity, (1, 1), (1,)),
    )
        f =
            b -> r(
                mul!(
                    ones(Float16, c),
                    wrap(zeros(Float16, a)),
                    ones(Float16, k),
                    true,
                    Float16(8b),
                ),
            )
        push!(test_cases, (false, :none, nothing, f, 0.0))
    end
    f = a -> begin
        T = Base.inferencebarrier(Float64)::DataType
        sum(mul!(ones(T, 2, 2), ones(T, 2, 2), ones(T, 2, 2), a, zero(T)))
    end
    push!(test_cases, (false, :none, nothing, f, 0.0))
    f =
        a -> only(
            mul!(
                zeros(Float16, 1),
                reshape(view(ones(Float16, 1), 1:1), 1, 1),
                ones(Float16, 1),
                Float16(8a),
                false,
            ),
        )
    push!(test_cases, (false, :none, nothing, f, 0.0))
    f = z -> mul!(zeros(2, 1), reinterpret(reshape, Float64, z), ones(1, 1), 1.0, false)
    push!(test_cases, (false, :none, nothing, f, ComplexF64[1 + 2im]))
    f =
        z -> only(
            mul!(
                zeros(Float16, 1),
                ones(Float16, 1, 2),
                reinterpret(Float16, z),
                true,
                false,
            ),
        )
    push!(test_cases, (false, :none, nothing, f, zeros(ComplexF16, 1)))

    # A non-concrete eltype gives an element-wise forward value, not an `NDualArray`.
    union_vec = x -> Union{Float32,Float64}[x[1], x[2], x[3]]
    for g in (sum, x -> sum(view(x, 1:2)))
        push!(test_cases, (false, :none, nothing, g ∘ union_vec, randn(rng, 3)))
    end
    memory = Any[]
    return test_cases, memory
end
