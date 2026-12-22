# Validators shared by the libraries: each returns the value converted, or throws an ArgumentError that names it.

"""
    check_count(v, name, lo = 1) -> Int

`v` as an `Int` when it is an integer of at least `lo`, else an `ArgumentError` naming `name`.
"""
function check_count(v, name, lo::Integer = 1)
    (v isa Integer && !(v isa Bool) && v >= lo) ||
        throw(ArgumentError("$name must be an integer of at least $lo, got $(repr(v))"))
    return Int(v)
end

"""
    check_positive(v, name) -> Float64

`v` as a `Float64` when it is a finite positive number, else an `ArgumentError` naming `name`.
"""
function check_positive(v, name)
    (v isa Real && !(v isa Bool) && isfinite(v) && v > 0) ||
        throw(ArgumentError("$name must be a positive number, got $(repr(v))"))
    return Float64(v)
end

"""
    check_distances(h; what = "stations", colocated = true) -> Matrix{Float64}

`h` as a `Matrix{Float64}` when it is a square, finite, symmetric and nonnegative matrix with a zero diagonal, else an
`ArgumentError`; with `colocated = false`, two distinct `what` at distance 0 are refused too.
"""
function check_distances(h; what::AbstractString = "stations", colocated::Bool = true)
    (h isa AbstractMatrix{<:Real} && size(h, 1) == size(h, 2) && size(h, 1) >= 1) || throw(ArgumentError(
        "distances must be a square matrix of the distances between the $what, got " *
        "$(h isa AbstractMatrix ? size(h) : typeof(h))"))
    all(isfinite, h) || throw(ArgumentError("distances must be finite"))
    all(iszero(h[i, i]) for i in axes(h, 1)) || throw(ArgumentError("distances must have a zero diagonal"))
    isapprox(h, h'; rtol = 1e-12, atol = 0) || throw(ArgumentError("distances must be symmetric"))
    all(>=(0), h) || throw(ArgumentError("distances must be nonnegative"))
    if !colocated
        for j in axes(h, 2), i in 1:j-1
            iszero(h[i, j]) && throw(ArgumentError(
                "the $what $i and $j are at distance 0: the field of two $what at one place is singular"))
        end
    end
    return Matrix{Float64}(h)
end
