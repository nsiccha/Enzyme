// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="enzyme" -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="enzyme" -S | %lli -
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="enzyme" -S | %lli -

// The same program as in the test for reverse mode.
#define FORWARD
#include "../ReverseMode/function_pointer_copied_constant.c"
