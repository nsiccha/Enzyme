// RUN: if [ %llvmver -ge 16 ]; then %clang -std=c11 -O0 %s -S -emit-llvm -o - %newLoadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 16 ]; then %clang -std=c11 -O1 %s -S -emit-llvm -o - %newLoadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 16 ]; then %clang -std=c11 -O2 %s -S -emit-llvm -o - %newLoadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 16 ]; then %clang -std=c11 -O3 %s -S -emit-llvm -o - %newLoadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 16 ]; then %clang -std=c11 -O2 %s -S -emit-llvm -o - %newLoadClangEnzyme -mllvm -enzyme-inline=1 -S | %lli - ; fi

// A caller-owned workspace with a free list per size class, registered with
// __enzyme_allocation_like. The program gives each block back as soon as it
// is done with it, so the next iteration can take the same block again. The
// deallocator takes the workspace first and the block second ("0,-1"); Enzyme
// treats its calls as frees, gives each shadow block back to the workspace,
// and the gradient leaves no block outstanding: a second gradient takes every
// block it needs from the lists.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "../test_utils.h"

double __enzyme_autodiff(void *, ...);
extern int enzyme_const, enzyme_dup;

struct ws {
  void *head[32];
  long taken, fresh, given;
};

// Word 0 of a block holds its size class while the block is in use and the
// list link while it waits on the list.
__attribute__((noinline)) void *ws_take(struct ws *w, size_t bytes) {
  long c = 4;
  while (((size_t)1 << c) < bytes + 16)
    ++c;
  void *b = w->head[c];
  if (b) {
    w->head[c] = *(void **)b;
  } else {
    b = malloc((size_t)1 << c);
    w->fresh++;
  }
  *(long *)b = c;
  w->taken++;
  return (char *)b + 16;
}

__attribute__((noinline)) void ws_give(struct ws *w, void *p) {
  void *b = (char *)p - 16;
  long c = *(long *)b;
  *(void **)b = w->head[c];
  w->head[c] = b;
  w->given++;
}

void *__enzyme_allocation_like[4] = {(void *)ws_take, (void *)1,
                                     (void *)"0,-1", (void *)ws_give};

// s = sum_k sum_i sin(x[i] * c[i]^(k+1))
double model(struct ws *w, const double *x, const double *c, long n,
             long iters) {
  double *acc = (double *)ws_take(w, n * sizeof(double));
  for (long i = 0; i < n; ++i)
    acc[i] = x[i];
  double s = 0;
  for (long k = 0; k < iters; ++k) {
    double *t = (double *)ws_take(w, n * sizeof(double));
    for (long i = 0; i < n; ++i)
      t[i] = acc[i] * c[i];
    for (long i = 0; i < n; ++i) {
      s += sin(t[i]);
      acc[i] = t[i];
    }
    ws_give(w, t);
  }
  ws_give(w, acc);
  return s;
}

static void check(struct ws *w, const double *x, const double *c, long n,
                  long iters) {
  double dx[3] = {0, 0, 0};
  __enzyme_autodiff((void *)model, enzyme_const, w, enzyme_dup, x, dx,
                    enzyme_const, c, enzyme_const, n, enzyme_const, iters);
  for (long i = 0; i < n; ++i) {
    double expected = 0, ck = 1;
    for (long k = 0; k < iters; ++k) {
      ck *= c[i];
      expected += cos(x[i] * ck) * ck;
    }
    APPROX_EQ(dx[i], expected, 1e-10);
  }
}

int main() {
  struct ws w = {{0}, 0, 0, 0};
  double x[3] = {0.3, -0.7, 1.1};
  double c[3] = {0.9, 1.2, -0.5};
  long n = 3, iters = 4;

  check(&w, x, c, n, iters);
  printf("first gradient: taken %ld, fresh %ld, given %ld\n", w.taken,
         w.fresh, w.given);
  // Every block taken, the shadows' included, was given back. A block whose
  // values the reverse pass reads is given back there, as a freed malloc
  // block would be, so how many the first gradient reuses depends on the
  // optimization level.
  if (w.given != w.taken)
    abort();

  long fresh = w.fresh;
  check(&w, x, c, n, iters);
  printf("second gradient: taken %ld, fresh %ld, given %ld\n", w.taken,
         w.fresh, w.given);
  if (w.given != w.taken)
    abort();
  // The second gradient found every block it needed on the lists.
  if (w.fresh != fresh)
    abort();
  return 0;
}
