"""
    onefy(x[, eps])

The indicator of a nonzero value: `0` if `x == 0` (or `abs(x) <= eps`), `1` otherwise; `missing` stays `missing`.
"""
onefy(x::Number) = x == 0 ? 0 : 1
onefy(x::Missing) = missing
onefy(x::Number, eps) = abs(x) <= eps ? 0 : 1
onefy(x::Missing, eps) = missing
"""
    zerofy(x[, eps = 1])

`0.0` if `abs(x) < eps`, and `x` otherwise.
"""
zerofy(x) = abs(x) < 1 ? 0.0 : x
zerofy(x, eps) = abs(x) < eps ? 0.0 : x
zerofy!(y, vmin) = map!(x -> abs(x) < vmin ? zero(x) : x, y)

"""
    vec_triu(A)

The elements of the matrix `A` strictly below the diagonal, as a vector in column-major order.
"""
vec_triu(A) = A[tril(trues(size(A)), -1)] # return striclty upper diagonal element of matrix A

# * Date * #

"""
    whole_year(y)

The days of the year `y`, from 1 January to 31 December.
"""
whole_year(y) = Dates.Date(y):Day(1):(Dates.Date(y + 1)-Day(1))

"""
    dayofyear_Leap(d)

The day of the year of the date (or dates) `d` in `1:366`, where 60 is 29 February: from March on, the days of a non-leap year are shifted by one.
"""
dayofyear_Leap(d) = @. dayofyear(d) + ((!isleapyear(d)) & (month(d) > 2))

# * Plots * #

"""
    my_color(k, K)
Convenience for plot colors pattern and hidden states to blue for k=1 (∼wetter) and orange for k=K (∼driest)
"""
function my_color(k, K)# 
    if k == 1
        return 1
    elseif k > 1 && k < K
        return k + 1
    elseif k == K
        return 2
    end
end
