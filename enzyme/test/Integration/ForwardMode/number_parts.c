// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -enzyme-inline=1 -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -enzyme-inline=1 -S | %lli -
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -enzyme-inline=1 -S | %lli -

#include "../number_parts.h"

void __enzyme_fwddiff(void *, ...);

#define CHECK(f, D1, D2)                                                       \
  do {                                                                         \
    double x[2] = {5, 3}, d1[2] = {1, 0}, d2[2] = {0, 1};                      \
    double y = 0, dy1 = 0, dy2 = 0;                                            \
    __enzyme_fwddiff((void *)f, enzyme_dup, x, d1, enzyme_dup, &y, &dy1);      \
    __enzyme_fwddiff((void *)f, enzyme_dup, x, d2, enzyme_dup, &y, &dy2);      \
    printf("%s: %f %f %f\n", #f, y, dy1, dy2);                                 \
    APPROX_EQ(y, 15, 1e-10);                                                   \
    APPROX_EQ(dy1, (D1), 1e-10);                                               \
    APPROX_EQ(dy2, (D2), 1e-10);                                               \
  } while (0)

int main() {
  CHECK(bytes, 3, 5);
  CHECK(halves, 3, 5);
  CHECK(words, 3, 5);
  CHECK(joined, 3, 5);
  CHECK(floats, 3, 5);
  CHECK(one_factor, 3, 5);
  CHECK(in_a_branch, 3, 5);
  CHECK(shifted, 3, 5);
  CHECK(result_in_bytes, 3, 5);
  CHECK(hash_of_result, 3, 5);
  CHECK(sign_bit, 3, 5);
  return 0;
}
