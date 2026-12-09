// RUN: %clang++ -std=c++17 -fno-exceptions -O1 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang++ -std=c++17 -fno-exceptions -O2 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang++ -std=c++17 -fno-exceptions -O3 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -

// The reverse of a log-determinant through Eigen's LLT (lower Cholesky
// factor), with Eigen's vectorized code: its packet abs is an integer `and`
// with the sign mask, the unblocked factorization rebuilds column block
// objects in every iteration of its loop (one field of which is only ever
// written with zero), and the blocked one (n >= 32) is split into calls whose
// reverse reads those blocks back.

#include "../test_utils.h"

#include <eigen3/Eigen/Dense>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

template <class R, class... A> R __enzyme_autodiff(void *, A...);

// log det(A) / 2, with A read from its lower triangle.
__attribute__((noinline)) static double half_logdet(const double *a,
                                                     int64_t n) {
  Eigen::Map<const Eigen::MatrixXd> A(a, n, n);
  Eigen::LLT<Eigen::MatrixXd> llt(A);
  double s = 0;
  for (int64_t i = 0; i < n; ++i)
    s += std::log(llt.matrixLLT()(i, i));
  return s;
}

int main() {
  for (int64_t n : {3, 8, 40}) {
    // A symmetric positive definite matrix: B B^T + n I.
    Eigen::MatrixXd B(n, n);
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i)
        B(i, j) = std::sin(1.0 + i + 3.0 * j);
    Eigen::MatrixXd M =
        B * B.transpose() + double(n) * Eigen::MatrixXd::Identity(n, n);
    std::vector<double> a(M.data(), M.data() + n * n), da(n * n, 0.0);
    __enzyme_autodiff<double>((void *)half_logdet, enzyme_dup, a.data(),
                              da.data(), enzyme_const, n);
    // d/dA (log det A)/2 = inv(A)/2, read from the lower triangle only: the
    // off-diagonal entries collect both of their symmetric halves.
    Eigen::MatrixXd ref = M.inverse() / 2;
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i) {
        double expected = i < j ? 0 : i == j ? ref(i, j) : 2 * ref(i, j);
        APPROX_EQ(da[i + n * j], expected, 1e-10);
      }
    printf("n=%lld ok\n", (long long)n);
  }
  return 0;
}
