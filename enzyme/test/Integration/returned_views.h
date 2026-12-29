// Functions that return an address beside a number, like std::span, and are
// called through a pointer or a virtual method. The called function does not
// know what its result is used for.

#include "test_utils.h"

#define NOINLINE __attribute__((noinline))

struct Arrays {
  double *a, *b;
  long n;
};
struct View {
  double *data;
  long n;
};
struct Swapped {
  long n;
  double *data;
};
struct Range {
  double *data, *end;
};
struct Weighted {
  double *data;
  double n;
};
static volatile int chosen = 0;

template <typename V> static double product(const V &v) {
  double r = 1;
  for (long i = 0; i < (long)v.n; i++)
    r *= v.data[i];
  return r;
}
static double product(const Range &v) {
  double r = 1;
  for (double *x = v.data; x != v.end; x++)
    r *= *x;
  return r;
}

// The length is a constant, comes from memory, is computed, or is chosen.
NOINLINE static View constant(Arrays *p, int) { return {p->a, 2}; }
NOINLINE static View loaded(Arrays *p, int) { return {p->a, p->n}; }
NOINLINE static View computed(Arrays *p, int) { return {p->a, p->n - chosen}; }
NOINLINE static View either(Arrays *p, int i) {
  if (i) {
    chosen;
    return {p->a, p->n};
  }
  return {p->b, 1};
}
NOINLINE static View handed_on(Arrays *p, int i) {
  View v = loaded(p, i);
  v.n -= chosen;
  return v;
}
NOINLINE static View other(Arrays *p, int) { return {p->b, 2}; }
NOINLINE static Swapped swapped(Arrays *p, int) { return {p->n, p->a}; }
NOINLINE static Swapped other_swapped(Arrays *p, int) { return {2, p->b}; }
NOINLINE static Range range(Arrays *p, int) { return {p->a, p->a + p->n}; }
NOINLINE static Range other_range(Arrays *p, int) { return {p->b, p->b + 2}; }
NOINLINE static Weighted weighted(Arrays *p, int) { return {p->a, 2}; }
NOINLINE static Weighted other_weighted(Arrays *p, int) { return {p->b, 2}; }

// clang-format off
#define CASE(f, g, V)                                                          \
  static V (*const f##_table[])(Arrays *, int) = {f, g};                       \
  static double through_##f(Arrays *p, int i) {                                \
    return product(f##_table[chosen](p, i));                                   \
  }
// clang-format on
CASE(constant, other, View)
CASE(loaded, other, View)
CASE(computed, other, View)
CASE(either, other, View)
CASE(handed_on, other, View)
CASE(swapped, other_swapped, Swapped)
CASE(range, other_range, Range)
CASE(weighted, other_weighted, Weighted)

struct Source {
  virtual View view(Arrays *p, int i) const = 0;
};
struct First : Source {
  NOINLINE View view(Arrays *p, int) const override { return {p->a, p->n}; }
};
struct Second : Source {
  NOINLINE View view(Arrays *p, int) const override { return {p->b, p->n}; }
};
static const First first;
static const Second second;
static const Source *const sources[] = {&first, &second};
static double through_method(Arrays *p, int i) {
  return product(sources[chosen]->view(p, i));
}

#define RETURNED_VIEW_CASES(CHECK)                                             \
  CHECK(constant)                                                              \
  CHECK(loaded)                                                                \
  CHECK(either)                                                                \
  CHECK(swapped)                                                               \
  CHECK(range)                                                                 \
  CHECK(method)
#define COMPUTED_LENGTH_CASES(CHECK)                                           \
  CHECK(computed)                                                              \
  CHECK(handed_on)
