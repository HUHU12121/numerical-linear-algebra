#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace qr {

using Matrix = std::vector<std::vector<double>>;

struct Factors {
    Matrix Q, R;
};

// The reflector acts only on entries k, ..., m-1 of each column.
inline void apply(Matrix& A, const std::vector<double>& v, size_t k, size_t first) {
    for (size_t j = first; j < A[0].size(); ++j) {
        double dot = 0;
        for (size_t i = k; i < A.size(); ++i) dot += v[i-k] * A[i][j];
        for (size_t i = k; i < A.size(); ++i) A[i][j] -= 2 * v[i-k] * dot;
    }
}

inline Factors householder(Matrix A) {
    if (A.empty() || A[0].empty() || A.size() < A[0].size())
        throw std::invalid_argument("expected m >= n > 0");
    const size_t m = A.size(), n = A[0].size();
    for (const auto& row : A) {
        if (row.size() != n) throw std::invalid_argument("ragged matrix");
        for (double x : row)
            if (!std::isfinite(x)) throw std::invalid_argument("non-finite entry");
    }
    double scale = 0;
    for (size_t j = 0; j < n; ++j) {
        double norm = 0;
        for (const auto& row : A) norm = std::hypot(norm, row[j]);
        scale = std::max(scale, norm);
    }

    std::vector<std::vector<double>> reflectors(n);
    for (size_t k = 0; k < n; ++k) {
        double norm = 0;
        for (size_t i = k; i < m; ++i) norm = std::hypot(norm, A[i][k]);
        if (norm <= std::numeric_limits<double>::epsilon() * double(m) * scale)
            throw std::domain_error("numerically dependent column");

        // Choose the sign so the leading entries add in magnitude.
        auto& v = reflectors[k];
        for (size_t i = k; i < m; ++i) v.push_back(A[i][k] / norm);
        double sign = std::copysign(1.0, v[0]);
        v[0] += sign;
        double length = std::sqrt(2 * std::abs(v[0]));
        for (double& x : v) x /= length;
        apply(A, v, k, k+1);
        A[k][k] = -sign * norm;
        for (size_t i = k+1; i < m; ++i) A[i][k] = 0;
    }

    Matrix Q(m, std::vector<double>(n, 0.0));
    for (size_t j = 0; j < n; ++j) Q[j][j] = 1;
    for (size_t k = n; k-- > 0;) apply(Q, reflectors[k], k, k);
    A.resize(n);
    return {Q, A};
}

} // namespace qr
