#include "householder.hpp"
#include <iomanip>
#include <iostream>

void print_matrix(const qr::Matrix& A) {
    for (const auto& row : A) {
        for (double value : row) std::cout << value << ' ';
        std::cout << '\n';
    }
}

int main() {
    int m, n;
    if (!(std::cin >> m >> n) || n < 1 || m < n) return 1;
    try {
        qr::Matrix A(m, std::vector<double>(n));
        for (auto& row : A)
            for (double& x : row)
                if (!(std::cin >> x)) throw std::invalid_argument("missing matrix entry");
        auto result = qr::householder(A);
        std::cout << std::setprecision(17);
        print_matrix(result.Q);
        print_matrix(result.R);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
