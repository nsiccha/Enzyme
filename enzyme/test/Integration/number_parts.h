#ifndef NUMBER_PARTS_H
#define NUMBER_PARTS_H

// Programs that copy floating-point numbers in parts, as byte-wise memcpy
// replacements and readers of files and messages do. Each computes
// y = x[0] * x[1].

#include "test_utils.h"

#include <stdint.h>
#include <string.h>

#define FUNCTION(name)                                                         \
  __attribute__((noinline)) static void name(const double *restrict x,         \
                                             double *restrict y)

#define COPY(name, T)                                                          \
  static void name(void *to, const void *from, unsigned long n) {              \
    T *t = to;                                                                 \
    const T *f = from;                                                         \
    for (n /= sizeof(T); n--;)                                                 \
      *t++ = *f++;                                                             \
  }
COPY(copy_bytes, char)
COPY(copy_halves, short)
COPY(copy_words, int)

FUNCTION(bytes) {
  double t[2];
  copy_bytes(t, x, sizeof t);
  *y = t[0] * t[1];
}

FUNCTION(halves) {
  double t[2];
  copy_halves(t, x, sizeof t);
  *y = t[0] * t[1];
}

FUNCTION(words) {
  double t[2];
  copy_words(t, x, sizeof t);
  *y = t[0] * t[1];
}

// Two halves of a number put together with a shift
FUNCTION(joined) {
  uint32_t w[2];
  memcpy(w, x, 8);
  uint64_t b = (uint64_t)w[1] << 32 | w[0];
  double t;
  memcpy(&t, &b, 8);
  *y = t * x[1];
}

FUNCTION(floats) {
  float a[2] = {(float)x[0], (float)x[1]}, t[2];
  copy_bytes(t, a, sizeof t);
  *y = t[0] * t[1];
}

// Only one of the factors is copied, so half of the derivative was lost.
FUNCTION(one_factor) {
  double t;
  copy_bytes(&t, x, 8);
  *y = t * x[1];
}

FUNCTION(in_a_branch) {
  double t[2];
  if (x[0] > 0)
    copy_bytes(t, x, 16);
  else
    t[0] = t[1] = 1;
  *y = t[0] * t[1];
}

// Reads a number byte by byte, starting with the most significant one.
FUNCTION(shifted) {
  const unsigned char *c = (const unsigned char *)x;
  uint64_t b = (uint64_t)c[7] << 56 | (uint64_t)c[6] << 48 |
               (uint64_t)c[5] << 40 | (uint64_t)c[4] << 32 |
               (uint64_t)c[3] << 24 | (uint64_t)c[2] << 16 |
               (uint64_t)c[1] << 8 | c[0];
  double t;
  memcpy(&t, &b, 8);
  *y = t * x[1];
}

FUNCTION(result_in_bytes) {
  double t = x[0] * x[1];
  copy_bytes(y, &t, 8);
}

// The bytes of a number are only looked at, which has no derivative.
static unsigned seen;
FUNCTION(hash_of_result) {
  double t = x[0] * x[1];
  uint64_t b;
  memcpy(&b, &t, 8);
  seen = seen * 31 + (unsigned)(b >> 32);
  *y = t;
}

FUNCTION(sign_bit) {
  double t = x[0] * x[1];
  uint64_t b;
  memcpy(&b, &t, 8);
  *y = (b >> 63) ? -t : t;
}

#endif
