; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -S -o %t && %lli %t; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %t -passes="default<O2>" -S -o %t.opt && %lli %t.opt; fi

; Split Forward mode for functions that clear an array of numbers with memset.
; The second pass clears the shadow there, too, or what the array held before
; would still count. And for a function whose block with the call of free comes
; before the one with the allocation (@order).
; Numbers beside pointers are cleared without the pointers (from @mixed on).
; Made from this C program with clang -O1 -fno-vectorize -fno-slp-vectorize
; -fno-unroll-loops, @order and @main by hand:
;
;   void* malloc(unsigned long); void free(void*); void* memset(void*, int, unsigned long); void* memcpy(void*, const void*, unsigned long); void* memmove(void*, const void*, unsigned long);
;   extern int enzyme_dup, enzyme_const, enzyme_width; void* __enzyme_augmentfwd(void*, ...); void __enzyme_fwdsplit(void*, ...);
;   #define R restrict
;   int n = 4, one = 1, place[4] = {0, 1, 2, 3}; long long_n = 4;
;   /* An array of the caller is filled, read, cleared and read again. */
;   static void given(double* R x, double* R w, double* R o) { double s = 0; for (int i = 0; i < n; i++) w[i] = *x * (i + 1); for (int i = 0; i < n; i++) s += w[i]; memset(w, 0, 8 * n); for (int i = 0; i < n; i++) s += w[i] * *x; *o = s; }
;   /* Memory of the function. */
;   static void own(double* R x, double* R w, double* R o) { double s = 0; double* m = malloc(8 * n); for (int i = 0; i < n; i++) m[i] = *x * (i + 1); for (int i = 0; i < n; i++) s += m[i]; memset(m, 0, 8 * n); for (int i = 0; i < n; i++) s += m[i]; free(m); *o = s; }
;   /* Memory of each round of a loop. */
;   static void rounds(double* R x, double* R w, double* R o) { double s = 0; for (int k = 1; k < n; k++) { double* m = malloc(8 * k); for (int i = 0; i < k; i++) m[i] = *x; for (int i = 0; i < k; i++) s += m[i]; memset(m, 0, 8 * k); for (int i = 0; i < k; i++) s += m[i]; free(m); } *o = s; }
;   /* From the last number to the first. */
;   static void down(double* R x, double* R w, double* R o) { double s = 0; for (long i = 3; i >= 0; i--) w[i] = *x * (i + 1); for (long i = 3; i >= 0; i--) s += w[i]; memset(w, 0, 32); for (long i = 3; i >= 0; i--) s += w[i]; *o = s; }
;   /* Numbers beside pointers. The shadow that the second pass clears already holds the pointers which the program stores after the memset. */
;   struct A { double v; double* p; };
;   struct F { double v[4]; double* p; };
;   struct L { double v[100]; double* p; };
;   static void mixed(double* R x, struct A* R a, double* R o) { double s = 0; memset(a, 0, 16 * n); for (int i = 0; i < n; i++) { a[i].v = *x; a[i].p = x; } for (int i = 0; i < n; i++) s += a[i].v * *a[i].p; *o = s; }
;   static void front(double* R x, struct F* R a, double* R o) { double s = 0; a->p = x; for (int i = 0; i < n; i++) a->v[i] = *x; for (int i = 0; i < n; i++) s += a->v[i]; memset(a->v, 0, 8 * n); for (int i = 0; i < n; i++) s += a->v[i]; *o = s * *a->p; }
;   static void large(double* R x, struct L* R a, double* R o) { double s = 0; for (int i = 0; i < 100; i++) a->v[i] = *x; for (int i = 0; i < 100; i++) s += a->v[i]; memset(a, 0, sizeof *a); a->p = x; for (int i = 0; i < 100; i++) s += a->v[i]; *o = s * *a->p; }
;   /* Not every round of the loop stores a number: the pointer is in the round after the last one that does. */
;   static void skipped(double* R x, struct F* R a, double* R o) { double s = 0; memset(a, 0, sizeof *a); for (int i = 0; i < 100; i++) { if (i < 4) a->v[i] = *x; s += i * *x; } a->p = x; s *= 0; for (int i = 0; i < 4; i++) s += a->v[i]; *o = s * *a->p; }
;   static void skipped_flat(double* R x, struct F* R a, double* R o) { double s = 0; double* q = a->v; memset(a, 0, sizeof *a * one); for (int i = 0; i < 100; i++) { if (i < n) q[i] = *x; s += i; } a[place[0]].p = x; s = 0; for (int i = 0; i < 4; i++) s += a->v[i]; *o = s; }
;   static void left(double* R x, struct F* R a, double* R o) { double s = 0; memset(a, 0, sizeof *a); for (int i = 0;; i++) { s = s * s / 3 + i; s = s * s / 5 - i; if (i == 4) break; a->v[i] = *x; } a->p = x; s = 0; for (int i = 0; i < 4; i++) s += a->v[i]; *o = s * *a->p; }
;   /* The length is only an argument, or does not show where the numbers end. */
;   __attribute__((noinline)) static void clear_bytes(double* R q, long bytes, long m, double* R x) { memset(q, 0, bytes); for (long i = 0; i < m; i++) q[i] = *x; }
;   static void given_length(double* R x, struct L* R a, double* R o) { double s = 0; clear_bytes(a->v, sizeof *a * one, n, x); a->p = x; for (int i = 0; i < 4; i++) s += a->v[i]; *o = s; }
;   __attribute__((noinline)) static void clear_flat(struct F* R a, double* R x) { double* q = a->v; memset(a, 0, sizeof *a * one); for (int i = 0; i < n; i++) q[i] = *x; }
;   static void open_end(double* R x, struct F* R a, double* R o) { double s = 0; clear_flat(a, x); a[place[0]].p = x; for (int i = 0; i < 4; i++) s += a->v[i]; *o = s; }
;   /* A pointer or a number in the same place. */
;   struct O { double v[100]; union { double d; double* p; }; };
;   static void either(double* R x, struct O* R a, double* R o) { double s = 0; memset(a, 0, sizeof *a); if (n < 0) a->d = *x; else a->p = x; for (int i = 0; i < 4; i++) a->v[i] = *x; for (int i = 0; i < 4; i++) s += a->v[i]; *o = s; }
;   /* A pointer in front of numbers that are read from the last to the first. */
;   struct H { double* p; double v[4]; };
;   __attribute__((noinline)) static void clear_front(struct H* R a, double* R x) { double* q = a->v; memset(a, 0, sizeof *a * one); for (long i = n - 1; i >= 0; i--) q[i] = *x; }
;   static void behind(double* R x, struct H* R a, double* R o) { double s = 0; clear_front(a, x); a->p = x; for (int i = 0; i < 4; i++) s += a->v[i]; *o = s * *a->p; }
;   /* The pointers are stored at a place that is not known, */
;   static void gaps(double* R x, struct A* R a, double* R o) { double s = 0; memset(a, 0, 16 * 4); for (int i = 0; i < 4; i++) a[i].v = *x; for (int i = 0; i < n; i++) a[place[i]].p = x; for (int i = 0; i < 4; i++) s += a[i].v; *o = s; }
;   /* or copied there, */
;   static void copied(double* R x, struct A* R a, double* R o) { memset(a, 0, 16 * n); struct A t[2] = {{*x, x}, {*x, x}}; for (int i = 0; i < n; i++) a[place[i]] = t[place[i] & 1]; *o = a->v; }
;   /* or by the function that calls the one with the memset, */
;   __attribute__((noinline)) static void clear(struct A* R a, double* x) { memset(a, 0, 16 * n); a->v = *x; }
;   static void caller(double* R x, struct A* R a, double* R o) { clear(a, x); for (int i = 0; i < n; i++) a[place[i]].p = x; *o = a->v; }
;   __attribute__((noinline)) static void clear_large(struct L* R a, double* x) { memset(a, 0, sizeof *a); a->v[0] = *x; }
;   static void caller_large(double* R x, struct L* R a, double* R o) { double s = 0; clear_large(a, x); a->p = x; for (int i = 0; i < 100; i++) a->v[i] = *x; for (int i = 0; i < 100; i++) s += a->v[i]; *o = s; }
;   /* or through a pointer that a loop moves. */
;   struct W { double v[100]; double* p; double* q[7]; };
;   static void walked(double* R x, struct W* R a, double* R o) { double s = 0; memset(a, 0, sizeof *a); double** q = &a->p; for (int i = 0; i < n; i++) { *q = x; q += 1 + place[i] % 2; } for (int i = 0; i < 100; i++) a->v[i] = *x; for (int i = 0; i < 100; i++) s += a->v[i]; *o = s; }
;   /* Integers beside numbers stay in the shadow, too. */
;   struct J { double v; long m; };
;   static void counts(double* R x, struct J* R a, double* R o) { double s = 0; memset(a, 0, 16 * n); for (int i = 0; i < n; i++) { a[i].v = *x; a[i].m = i + 7; } for (int i = 0; i < n; i++) s += a[i].v * a[i].m; *o = s; }
;   /* Another function stores in fewer rounds than its loop has, and this one stores a pointer behind them. */
;   int last;
;   __attribute__((noinline)) static void fill_some(double* R q, double* R x) { for (int i = 0; i < 100; i++) if (i < n) q[i] = *x; else last++; }
;   static void filled(double* R x, struct F* R a, double* R o) { double s = 0; memset(a, 0, sizeof *a); fill_some(a->v, x); a[place[0]].p = x; for (int i = 0; i < 4; i++) s += a->v[i]; *o = s; }
;   /* The length is a count of numbers and one pointer, which the caller stores. */
;   __attribute__((noinline)) static void clear_end(double* R a, long m, double* R x) { memset(a, 0, 8 * m + 8); for (long i = 0; i < m; i++) a[i] = *x; }
;   static void at_end(double* R x, struct F* R a, double* R o) { double s = 0; clear_end(a->v, n, x); a->p = x; for (int i = 0; i < 4; i++) s += a->v[i]; *o = s; }
;   /* The pointers behind the numbers are copied there. */
;   static void put_behind(double* R x, struct F* R a, double* R o) { double s = 0; double* t[2] = {x, x}; memset(a->v, 0, 8 * (n + one)); for (int i = 0; i < n; i++) a->v[i] = *x; memcpy(a->v + n, t, 8 * one); for (int i = 0; i < 4; i++) s += a->v[i]; *o = s; }
;   /* A number or a pointer, as an integer beside it says. */
;   struct K { long kind; union { double d; double* p; }; };
;   __attribute__((noinline)) static void fill_kind(struct K* R a, double* R x, long kind) { memset(a, 0, sizeof *a); a->kind = kind; if (kind == 0) a->d = *x; }
;   static void tagged(double* R x, struct K* R a, double* R o) { for (int i = 0; i < 2 * one; i++) fill_kind(&a[place[i]], x, 1 - i); a[place[0]].p = x; *o = a[place[1]].d * *a[place[0]].p; }
;   /* Elements of numbers and elements of pointers. */
;   struct Q { union { struct { double v, w; }; struct { double *p, *q; }; }; };
;   __attribute__((noinline)) static void put_two(struct Q* R a, double* R x) { a->p = x; a->q = x; }
;   static void in_turn(double* R x, struct Q* R a, double* R o) { double s = 0; memset(a, 0, 16 * n); for (int i = 0; i < 2 * one; i++) { a[i].v = *x; a[i].w = *x; } put_two(&a[place[3]], x); for (int i = 0; i < 2 * one; i++) s += a[i].v + a[i].w; *o = s; }
;   /* Pointers are copied away from there before the numbers are stored. */
;   struct V { union { double d; double* p; }; };
;   __attribute__((noinline)) static void put_one(struct V* R a, double* x) { a->p = x; }
;   __attribute__((noinline)) static double sum_all(struct V* b, struct V* e) { double s = 0; for (; b != e; b++) s += *b->p; return s; }
;   static void copied_away(double* R x, struct V* R a, double* R o) { double s = 0; struct V* b = malloc(32); memset(a, 0, 8 * n); for (int i = 0; i <= n; i++) put_one(&a[place[i & 3] + (i & 4)], x); memcpy(b, a, 32); for (int i = 0; i < n; i++) a[i].d = *x; for (int i = 0; i < n; i++) s += a[i].d; s += sum_all(&b[place[0]], &b[place[3] + 1]); free(b); *o = s; }
;   /* The memset runs only if the loop will, and in front of it. */
;   static void before_loop(double* R x, struct V* R a, double* R o) { double s = 0; long m = long_n; struct V* b = malloc(32); if (m > 0) { memset(a, 0, 8 * m); put_one(&a[place[0]], x); put_one(&a[place[1]], x); put_one(&a[place[2]], x); put_one(&a[place[3]], x); put_one(&a[place[0] + 4], x); memcpy(b, a, 32); for (long i = 0; i < m; i++) a[i].d = *x; } for (long i = 0; i < m; i++) s += a[i].d; s += sum_all(&b[place[0]], &b[place[3] + 1]); free(b); *o = s; }
;   /* Pointers are stored as if they were numbers. */
;   typedef double __attribute__((may_alias)) any_double;
;   static void as_numbers(double* R x, struct V* R a, double* R o) { double* t[4] = {x, x, x, x}; for (int i = 0; i < n; i++) ((any_double*)a)[i] = ((any_double*)t)[place[i]]; memset(a, 0, 8 * n); put_one(&a[place[0]], x); *o = *x * 2; }
;   __attribute__((noinline)) static int wrong(double got, double want) { double e = got - want; return e > 1e-9 || -e > 1e-9; }
;   #define TRY(f, X, O, D, code) { double x = X, dx = 1, w[4], dw[4] = {0}, o = 0, od = 0; void* t = __enzyme_augmentfwd((void*)f, enzyme_dup, &x, &dx, enzyme_dup, w, dw, enzyme_dup, &o, &od); if (wrong(o, O)) return code; __enzyme_fwdsplit((void*)f, enzyme_dup, &x, &dx, enzyme_dup, w, dw, enzyme_dup, &o, &od, t); if (wrong(od, D)) return code + 1; }
;   #define MIX_AT(at, f, T, N, X, D, code) { static struct T a[N], da[N]; double x = X, dx = 1, o = 0, od = 0; void* t = __enzyme_augmentfwd((void*)f, enzyme_dup, &x, &dx, enzyme_dup, a, da, enzyme_dup, &o, &od); __enzyme_fwdsplit((void*)f, enzyme_dup, &x, &dx, enzyme_dup, a, da, enzyme_dup, &o, &od, t); if (wrong(od, D)) return code; if (da[at].p != &dx) return code + 1; }
;   #define MIX(f, T, N, X, D, code) MIX_AT(0, f, T, N, X, D, code)
;   /* Two directions at once. */
;   #define TWO(f, X, D, code) { double x = X, a = 1, b = 2, w[4], wa[4] = {0}, wb[4] = {0}, o = 0, oa = 0, ob = 0; void* t = __enzyme_augmentfwd((void*)f, enzyme_width, 2, enzyme_dup, &x, &a, &b, enzyme_dup, w, wa, wb, enzyme_dup, &o, &oa, &ob); __enzyme_fwdsplit((void*)f, enzyme_width, 2, enzyme_dup, &x, &a, &b, enzyme_dup, w, wa, wb, enzyme_dup, &o, &oa, &ob, t); if (wrong(oa, D) || wrong(ob, 2 * D)) return code; }
;   int main(void) {
;     TRY(given, 3, 30, 10, 1)
;     TRY(own, 3, 30, 10, 5)
;     TRY(rounds, 3, 18, 6, 7)
;     TWO(given, 3, 10, 11)
;     TWO(own, 3, 10, 12)
;     TWO(rounds, 3, 6, 13)
;     MIX(mixed, A, 4, 3, 24, 14)
;     MIX(front, F, 1, 3, 24, 16)
;     MIX(large, L, 1, 3, 600, 18)
;     TRY(down, 3, 30, 10, 20)
;     MIX(skipped, F, 1, 3, 24, 26)
;     MIX(skipped_flat, F, 1, 3, 4, 46)
;     MIX(left, F, 1, 3, 24, 48)
;     MIX(given_length, L, 1, 3, 4, 50)
;     MIX(open_end, F, 1, 3, 4, 52)
;     MIX(either, O, 1, 3, 4, 54)
;     MIX(filled, F, 1, 3, 4, 56)
;     MIX(at_end, F, 1, 3, 4, 58)
;     MIX(put_behind, F, 1, 3, 4, 60)
;     MIX(tagged, K, 2, 3, 6, 62)
;     MIX_AT(3, in_turn, Q, 4, 3, 4, 66)
;     MIX_AT(4, copied_away, V, 5, 3, 8, 68)
;     MIX_AT(4, before_loop, V, 5, 3, 8, 72)
;     MIX(as_numbers, V, 4, 3, 2, 70)
;     MIX(behind, H, 1, 3, 24, 44)
;     MIX(gaps, A, 4, 3, 4, 28)
;     MIX(copied, A, 4, 3, 1, 30)
;     MIX(caller, A, 4, 3, 1, 32)
;     MIX(caller_large, L, 1, 3, 100, 34)
;     MIX(walked, W, 1, 3, 100, 36)
;     { double x = 3, dx = 1, o = 0, od = 0; struct J a[4], da[4] = {{0}}; void* t = __enzyme_augmentfwd((void*)counts, enzyme_dup, &x, &dx, enzyme_dup, a, da, enzyme_dup, &o, &od); __enzyme_fwdsplit((void*)counts, enzyme_dup, &x, &dx, enzyme_dup, a, da, enzyme_dup, &o, &od, t); if (wrong(od, 34)) return 38; if (da[1].m != 8) return 39; }
;     return 0;
;   }

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

%struct.A = type { double, ptr }
%struct.F = type { [4 x double], ptr }
%struct.L = type { [100 x double], ptr }
%struct.O = type { [100 x double], %union.anon }
%union.anon = type { double }
%struct.K = type { i64, %union.anon.0 }
%union.anon.0 = type { double }
%struct.Q = type { %union.anon.1 }
%union.anon.1 = type { %struct.anon }
%struct.anon = type { double, double }
%struct.V = type { %union.anon.3 }
%union.anon.3 = type { double }
%struct.H = type { ptr, [4 x double] }
%struct.W = type { [100 x double], ptr, [7 x ptr] }
%struct.J = type { double, i64 }
%struct.anon.2 = type { ptr, ptr }

@n = dso_local global i32 4, align 4
@one = dso_local global i32 1, align 4
@place = dso_local global [4 x i32] [i32 0, i32 1, i32 2, i32 3], align 16
@long_n = dso_local global i64 4, align 8
@enzyme_dup = external global i32, align 4
@enzyme_width = external global i32, align 4
@main.a = internal global [4 x %struct.A] zeroinitializer, align 16
@main.da = internal global [4 x %struct.A] zeroinitializer, align 16
@main.a.1 = internal global [1 x %struct.F] zeroinitializer, align 16
@main.da.2 = internal global [1 x %struct.F] zeroinitializer, align 16
@main.a.3 = internal global [1 x %struct.L] zeroinitializer, align 16
@main.da.4 = internal global [1 x %struct.L] zeroinitializer, align 16
@main.a.5 = internal global [1 x %struct.F] zeroinitializer, align 16
@main.da.6 = internal global [1 x %struct.F] zeroinitializer, align 16
@main.a.7 = internal global [1 x %struct.F] zeroinitializer, align 16
@main.da.8 = internal global [1 x %struct.F] zeroinitializer, align 16
@main.a.9 = internal global [1 x %struct.F] zeroinitializer, align 16
@main.da.10 = internal global [1 x %struct.F] zeroinitializer, align 16
@main.a.11 = internal global [1 x %struct.L] zeroinitializer, align 16
@main.da.12 = internal global [1 x %struct.L] zeroinitializer, align 16
@main.a.13 = internal global [1 x %struct.F] zeroinitializer, align 16
@main.da.14 = internal global [1 x %struct.F] zeroinitializer, align 16
@main.a.15 = internal global [1 x %struct.O] zeroinitializer, align 16
@main.da.16 = internal global [1 x %struct.O] zeroinitializer, align 16
@main.a.17 = internal global [1 x %struct.F] zeroinitializer, align 16
@main.da.18 = internal global [1 x %struct.F] zeroinitializer, align 16
@main.a.19 = internal global [1 x %struct.F] zeroinitializer, align 16
@main.da.20 = internal global [1 x %struct.F] zeroinitializer, align 16
@main.a.21 = internal global [1 x %struct.F] zeroinitializer, align 16
@main.da.22 = internal global [1 x %struct.F] zeroinitializer, align 16
@main.a.23 = internal global [2 x %struct.K] zeroinitializer, align 16
@main.da.24 = internal global [2 x %struct.K] zeroinitializer, align 16
@main.a.25 = internal global [4 x %struct.Q] zeroinitializer, align 16
@main.da.26 = internal global [4 x %struct.Q] zeroinitializer, align 16
@main.a.27 = internal global [5 x %struct.V] zeroinitializer, align 16
@main.da.28 = internal global [5 x %struct.V] zeroinitializer, align 16
@main.a.29 = internal global [5 x %struct.V] zeroinitializer, align 16
@main.da.30 = internal global [5 x %struct.V] zeroinitializer, align 16
@main.a.31 = internal global [4 x %struct.V] zeroinitializer, align 16
@main.da.32 = internal global [4 x %struct.V] zeroinitializer, align 16
@main.a.33 = internal global [1 x %struct.H] zeroinitializer, align 16
@main.da.34 = internal global [1 x %struct.H] zeroinitializer, align 16
@main.a.35 = internal global [4 x %struct.A] zeroinitializer, align 16
@main.da.36 = internal global [4 x %struct.A] zeroinitializer, align 16
@main.a.37 = internal global [4 x %struct.A] zeroinitializer, align 16
@main.da.38 = internal global [4 x %struct.A] zeroinitializer, align 16
@main.a.39 = internal global [4 x %struct.A] zeroinitializer, align 16
@main.da.40 = internal global [4 x %struct.A] zeroinitializer, align 16
@main.a.41 = internal global [1 x %struct.L] zeroinitializer, align 16
@main.da.42 = internal global [1 x %struct.L] zeroinitializer, align 16
@main.a.43 = internal global [1 x %struct.W] zeroinitializer, align 16
@main.da.44 = internal global [1 x %struct.W] zeroinitializer, align 16
@last = dso_local global i32 0, align 4

define internal i32 @programs() #0 {
  %1 = alloca double, align 8
  %2 = alloca double, align 8
  %3 = alloca [4 x double], align 16
  %4 = alloca [4 x double], align 16
  %5 = alloca double, align 8
  %6 = alloca double, align 8
  %7 = alloca double, align 8
  %8 = alloca double, align 8
  %9 = alloca [4 x double], align 16
  %10 = alloca [4 x double], align 16
  %11 = alloca double, align 8
  %12 = alloca double, align 8
  %13 = alloca double, align 8
  %14 = alloca double, align 8
  %15 = alloca [4 x double], align 16
  %16 = alloca [4 x double], align 16
  %17 = alloca double, align 8
  %18 = alloca double, align 8
  %19 = alloca double, align 8
  %20 = alloca double, align 8
  %21 = alloca double, align 8
  %22 = alloca [4 x double], align 16
  %23 = alloca [4 x double], align 16
  %24 = alloca [4 x double], align 16
  %25 = alloca double, align 8
  %26 = alloca double, align 8
  %27 = alloca double, align 8
  %28 = alloca double, align 8
  %29 = alloca double, align 8
  %30 = alloca double, align 8
  %31 = alloca [4 x double], align 16
  %32 = alloca [4 x double], align 16
  %33 = alloca [4 x double], align 16
  %34 = alloca double, align 8
  %35 = alloca double, align 8
  %36 = alloca double, align 8
  %37 = alloca double, align 8
  %38 = alloca double, align 8
  %39 = alloca double, align 8
  %40 = alloca [4 x double], align 16
  %41 = alloca [4 x double], align 16
  %42 = alloca [4 x double], align 16
  %43 = alloca double, align 8
  %44 = alloca double, align 8
  %45 = alloca double, align 8
  %46 = alloca double, align 8
  %47 = alloca double, align 8
  %48 = alloca double, align 8
  %49 = alloca double, align 8
  %50 = alloca double, align 8
  %51 = alloca double, align 8
  %52 = alloca double, align 8
  %53 = alloca double, align 8
  %54 = alloca double, align 8
  %55 = alloca double, align 8
  %56 = alloca double, align 8
  %57 = alloca double, align 8
  %58 = alloca double, align 8
  %59 = alloca double, align 8
  %60 = alloca [4 x double], align 16
  %61 = alloca [4 x double], align 16
  %62 = alloca double, align 8
  %63 = alloca double, align 8
  %64 = alloca double, align 8
  %65 = alloca double, align 8
  %66 = alloca double, align 8
  %67 = alloca double, align 8
  %68 = alloca double, align 8
  %69 = alloca double, align 8
  %70 = alloca double, align 8
  %71 = alloca double, align 8
  %72 = alloca double, align 8
  %73 = alloca double, align 8
  %74 = alloca double, align 8
  %75 = alloca double, align 8
  %76 = alloca double, align 8
  %77 = alloca double, align 8
  %78 = alloca double, align 8
  %79 = alloca double, align 8
  %80 = alloca double, align 8
  %81 = alloca double, align 8
  %82 = alloca double, align 8
  %83 = alloca double, align 8
  %84 = alloca double, align 8
  %85 = alloca double, align 8
  %86 = alloca double, align 8
  %87 = alloca double, align 8
  %88 = alloca double, align 8
  %89 = alloca double, align 8
  %90 = alloca double, align 8
  %91 = alloca double, align 8
  %92 = alloca double, align 8
  %93 = alloca double, align 8
  %94 = alloca double, align 8
  %95 = alloca double, align 8
  %96 = alloca double, align 8
  %97 = alloca double, align 8
  %98 = alloca double, align 8
  %99 = alloca double, align 8
  %100 = alloca double, align 8
  %101 = alloca double, align 8
  %102 = alloca double, align 8
  %103 = alloca double, align 8
  %104 = alloca double, align 8
  %105 = alloca double, align 8
  %106 = alloca double, align 8
  %107 = alloca double, align 8
  %108 = alloca double, align 8
  %109 = alloca double, align 8
  %110 = alloca double, align 8
  %111 = alloca double, align 8
  %112 = alloca double, align 8
  %113 = alloca double, align 8
  %114 = alloca double, align 8
  %115 = alloca double, align 8
  %116 = alloca double, align 8
  %117 = alloca double, align 8
  %118 = alloca double, align 8
  %119 = alloca double, align 8
  %120 = alloca double, align 8
  %121 = alloca double, align 8
  %122 = alloca double, align 8
  %123 = alloca double, align 8
  %124 = alloca double, align 8
  %125 = alloca double, align 8
  %126 = alloca double, align 8
  %127 = alloca double, align 8
  %128 = alloca double, align 8
  %129 = alloca double, align 8
  %130 = alloca double, align 8
  %131 = alloca double, align 8
  %132 = alloca double, align 8
  %133 = alloca double, align 8
  %134 = alloca double, align 8
  %135 = alloca double, align 8
  %136 = alloca double, align 8
  %137 = alloca double, align 8
  %138 = alloca double, align 8
  %139 = alloca double, align 8
  %140 = alloca double, align 8
  %141 = alloca double, align 8
  %142 = alloca double, align 8
  %143 = alloca double, align 8
  %144 = alloca double, align 8
  %145 = alloca double, align 8
  %146 = alloca double, align 8
  %147 = alloca double, align 8
  %148 = alloca [4 x %struct.J], align 16
  %149 = alloca [4 x %struct.J], align 16
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %1) #19
  store double 3.000000e+00, ptr %1, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %2) #19
  store double 1.000000e+00, ptr %2, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %3) #19
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %4) #19
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %4, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %5) #19
  store double 0.000000e+00, ptr %5, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %6) #19
  store double 0.000000e+00, ptr %6, align 8, !tbaa !0
  %150 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %151 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @given, i32 noundef %150, ptr noundef nonnull %1, ptr noundef nonnull %2, i32 noundef %150, ptr noundef nonnull %3, ptr noundef nonnull %4, i32 noundef %150, ptr noundef nonnull %5, ptr noundef nonnull %6) #19
  %152 = load double, ptr %5, align 8, !tbaa !0
  %153 = call fastcc i32 @wrong(double noundef %152, double noundef 3.000000e+01)
  %154 = icmp eq i32 %153, 0
  br i1 %154, label %155, label %162

155:                                              ; preds = %0
  %156 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @given, i32 noundef %156, ptr noundef nonnull %1, ptr noundef nonnull %2, i32 noundef %156, ptr noundef nonnull %3, ptr noundef nonnull %4, i32 noundef %156, ptr noundef nonnull %5, ptr noundef nonnull %6, ptr noundef %151) #19
  %157 = load double, ptr %6, align 8, !tbaa !0
  %158 = call fastcc i32 @wrong(double noundef %157, double noundef 1.000000e+01)
  %159 = icmp eq i32 %158, 0
  %160 = xor i1 %159, true
  %161 = select i1 %159, i32 0, i32 2
  br label %162

162:                                              ; preds = %155, %0
  %163 = phi i1 [ true, %0 ], [ %160, %155 ]
  %164 = phi i32 [ 1, %0 ], [ %161, %155 ]
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %6) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %5) #19
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %4) #19
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %3) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %2) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %1) #19
  br i1 %163, label %555, label %165

165:                                              ; preds = %162
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %7) #19
  store double 3.000000e+00, ptr %7, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %8) #19
  store double 1.000000e+00, ptr %8, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %9) #19
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %10) #19
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %10, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %11) #19
  store double 0.000000e+00, ptr %11, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %12) #19
  store double 0.000000e+00, ptr %12, align 8, !tbaa !0
  %166 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %167 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @own, i32 noundef %166, ptr noundef nonnull %7, ptr noundef nonnull %8, i32 noundef %166, ptr noundef nonnull %9, ptr noundef nonnull %10, i32 noundef %166, ptr noundef nonnull %11, ptr noundef nonnull %12) #19
  %168 = load double, ptr %11, align 8, !tbaa !0
  %169 = call fastcc i32 @wrong(double noundef %168, double noundef 3.000000e+01)
  %170 = icmp eq i32 %169, 0
  br i1 %170, label %171, label %178

171:                                              ; preds = %165
  %172 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @own, i32 noundef %172, ptr noundef nonnull %7, ptr noundef nonnull %8, i32 noundef %172, ptr noundef nonnull %9, ptr noundef nonnull %10, i32 noundef %172, ptr noundef nonnull %11, ptr noundef nonnull %12, ptr noundef %167) #19
  %173 = load double, ptr %12, align 8, !tbaa !0
  %174 = call fastcc i32 @wrong(double noundef %173, double noundef 1.000000e+01)
  %175 = icmp eq i32 %174, 0
  %176 = xor i1 %175, true
  %177 = select i1 %175, i32 %164, i32 6
  br label %178

178:                                              ; preds = %171, %165
  %179 = phi i1 [ true, %165 ], [ %176, %171 ]
  %180 = phi i32 [ 5, %165 ], [ %177, %171 ]
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %12) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %11) #19
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %10) #19
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %9) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %8) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %7) #19
  br i1 %179, label %555, label %181

181:                                              ; preds = %178
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %13) #19
  store double 3.000000e+00, ptr %13, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %14) #19
  store double 1.000000e+00, ptr %14, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %15) #19
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %16) #19
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %16, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %17) #19
  store double 0.000000e+00, ptr %17, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %18) #19
  store double 0.000000e+00, ptr %18, align 8, !tbaa !0
  %182 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %183 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @rounds, i32 noundef %182, ptr noundef nonnull %13, ptr noundef nonnull %14, i32 noundef %182, ptr noundef nonnull %15, ptr noundef nonnull %16, i32 noundef %182, ptr noundef nonnull %17, ptr noundef nonnull %18) #19
  %184 = load double, ptr %17, align 8, !tbaa !0
  %185 = call fastcc i32 @wrong(double noundef %184, double noundef 1.800000e+01)
  %186 = icmp eq i32 %185, 0
  br i1 %186, label %187, label %194

187:                                              ; preds = %181
  %188 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @rounds, i32 noundef %188, ptr noundef nonnull %13, ptr noundef nonnull %14, i32 noundef %188, ptr noundef nonnull %15, ptr noundef nonnull %16, i32 noundef %188, ptr noundef nonnull %17, ptr noundef nonnull %18, ptr noundef %183) #19
  %189 = load double, ptr %18, align 8, !tbaa !0
  %190 = call fastcc i32 @wrong(double noundef %189, double noundef 6.000000e+00)
  %191 = icmp eq i32 %190, 0
  %192 = xor i1 %191, true
  %193 = select i1 %191, i32 %180, i32 8
  br label %194

194:                                              ; preds = %187, %181
  %195 = phi i1 [ true, %181 ], [ %192, %187 ]
  %196 = phi i32 [ 7, %181 ], [ %193, %187 ]
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %18) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %17) #19
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %16) #19
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %15) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %14) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %13) #19
  br i1 %195, label %555, label %197

197:                                              ; preds = %194
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %19) #19
  store double 3.000000e+00, ptr %19, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %20) #19
  store double 1.000000e+00, ptr %20, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %21) #19
  store double 2.000000e+00, ptr %21, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %22) #19
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %23) #19
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %23, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %24) #19
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %24, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %25) #19
  store double 0.000000e+00, ptr %25, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %26) #19
  store double 0.000000e+00, ptr %26, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %27) #19
  store double 0.000000e+00, ptr %27, align 8, !tbaa !0
  %198 = load i32, ptr @enzyme_width, align 4, !tbaa !4
  %199 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %200 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @given, i32 noundef %198, i32 noundef 2, i32 noundef %199, ptr noundef nonnull %19, ptr noundef nonnull %20, ptr noundef nonnull %21, i32 noundef %199, ptr noundef nonnull %22, ptr noundef nonnull %23, ptr noundef nonnull %24, i32 noundef %199, ptr noundef nonnull %25, ptr noundef nonnull %26, ptr noundef nonnull %27) #19
  %201 = load i32, ptr @enzyme_width, align 4, !tbaa !4
  %202 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @given, i32 noundef %201, i32 noundef 2, i32 noundef %202, ptr noundef nonnull %19, ptr noundef nonnull %20, ptr noundef nonnull %21, i32 noundef %202, ptr noundef nonnull %22, ptr noundef nonnull %23, ptr noundef nonnull %24, i32 noundef %202, ptr noundef nonnull %25, ptr noundef nonnull %26, ptr noundef nonnull %27, ptr noundef %200) #19
  %203 = load double, ptr %26, align 8, !tbaa !0
  %204 = call fastcc i32 @wrong(double noundef %203, double noundef 1.000000e+01)
  %205 = icmp eq i32 %204, 0
  br i1 %205, label %206, label %212

206:                                              ; preds = %197
  %207 = load double, ptr %27, align 8, !tbaa !0
  %208 = call fastcc i32 @wrong(double noundef %207, double noundef 2.000000e+01)
  %209 = icmp eq i32 %208, 0
  %210 = xor i1 %209, true
  %211 = select i1 %209, i32 %196, i32 11
  br label %212

212:                                              ; preds = %206, %197
  %213 = phi i1 [ true, %197 ], [ %210, %206 ]
  %214 = phi i32 [ 11, %197 ], [ %211, %206 ]
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %27) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %26) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %25) #19
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %24) #19
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %23) #19
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %22) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %21) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %20) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %19) #19
  br i1 %213, label %555, label %215

215:                                              ; preds = %212
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %28) #19
  store double 3.000000e+00, ptr %28, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %29) #19
  store double 1.000000e+00, ptr %29, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %30) #19
  store double 2.000000e+00, ptr %30, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %31) #19
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %32) #19
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %32, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %33) #19
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %33, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %34) #19
  store double 0.000000e+00, ptr %34, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %35) #19
  store double 0.000000e+00, ptr %35, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %36) #19
  store double 0.000000e+00, ptr %36, align 8, !tbaa !0
  %216 = load i32, ptr @enzyme_width, align 4, !tbaa !4
  %217 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %218 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @own, i32 noundef %216, i32 noundef 2, i32 noundef %217, ptr noundef nonnull %28, ptr noundef nonnull %29, ptr noundef nonnull %30, i32 noundef %217, ptr noundef nonnull %31, ptr noundef nonnull %32, ptr noundef nonnull %33, i32 noundef %217, ptr noundef nonnull %34, ptr noundef nonnull %35, ptr noundef nonnull %36) #19
  %219 = load i32, ptr @enzyme_width, align 4, !tbaa !4
  %220 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @own, i32 noundef %219, i32 noundef 2, i32 noundef %220, ptr noundef nonnull %28, ptr noundef nonnull %29, ptr noundef nonnull %30, i32 noundef %220, ptr noundef nonnull %31, ptr noundef nonnull %32, ptr noundef nonnull %33, i32 noundef %220, ptr noundef nonnull %34, ptr noundef nonnull %35, ptr noundef nonnull %36, ptr noundef %218) #19
  %221 = load double, ptr %35, align 8, !tbaa !0
  %222 = call fastcc i32 @wrong(double noundef %221, double noundef 1.000000e+01)
  %223 = icmp eq i32 %222, 0
  br i1 %223, label %224, label %230

224:                                              ; preds = %215
  %225 = load double, ptr %36, align 8, !tbaa !0
  %226 = call fastcc i32 @wrong(double noundef %225, double noundef 2.000000e+01)
  %227 = icmp eq i32 %226, 0
  %228 = xor i1 %227, true
  %229 = select i1 %227, i32 %214, i32 12
  br label %230

230:                                              ; preds = %224, %215
  %231 = phi i1 [ true, %215 ], [ %228, %224 ]
  %232 = phi i32 [ 12, %215 ], [ %229, %224 ]
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %36) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %35) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %34) #19
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %33) #19
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %32) #19
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %31) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %30) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %29) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %28) #19
  br i1 %231, label %555, label %233

233:                                              ; preds = %230
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %37) #19
  store double 3.000000e+00, ptr %37, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %38) #19
  store double 1.000000e+00, ptr %38, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %39) #19
  store double 2.000000e+00, ptr %39, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %40) #19
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %41) #19
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %41, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %42) #19
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %42, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %43) #19
  store double 0.000000e+00, ptr %43, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %44) #19
  store double 0.000000e+00, ptr %44, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %45) #19
  store double 0.000000e+00, ptr %45, align 8, !tbaa !0
  %234 = load i32, ptr @enzyme_width, align 4, !tbaa !4
  %235 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %236 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @rounds, i32 noundef %234, i32 noundef 2, i32 noundef %235, ptr noundef nonnull %37, ptr noundef nonnull %38, ptr noundef nonnull %39, i32 noundef %235, ptr noundef nonnull %40, ptr noundef nonnull %41, ptr noundef nonnull %42, i32 noundef %235, ptr noundef nonnull %43, ptr noundef nonnull %44, ptr noundef nonnull %45) #19
  %237 = load i32, ptr @enzyme_width, align 4, !tbaa !4
  %238 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @rounds, i32 noundef %237, i32 noundef 2, i32 noundef %238, ptr noundef nonnull %37, ptr noundef nonnull %38, ptr noundef nonnull %39, i32 noundef %238, ptr noundef nonnull %40, ptr noundef nonnull %41, ptr noundef nonnull %42, i32 noundef %238, ptr noundef nonnull %43, ptr noundef nonnull %44, ptr noundef nonnull %45, ptr noundef %236) #19
  %239 = load double, ptr %44, align 8, !tbaa !0
  %240 = call fastcc i32 @wrong(double noundef %239, double noundef 6.000000e+00)
  %241 = icmp eq i32 %240, 0
  br i1 %241, label %242, label %248

242:                                              ; preds = %233
  %243 = load double, ptr %45, align 8, !tbaa !0
  %244 = call fastcc i32 @wrong(double noundef %243, double noundef 1.200000e+01)
  %245 = icmp eq i32 %244, 0
  %246 = xor i1 %245, true
  %247 = select i1 %245, i32 %232, i32 13
  br label %248

248:                                              ; preds = %242, %233
  %249 = phi i1 [ true, %233 ], [ %246, %242 ]
  %250 = phi i32 [ 13, %233 ], [ %247, %242 ]
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %45) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %44) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %43) #19
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %42) #19
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %41) #19
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %40) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %39) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %38) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %37) #19
  br i1 %249, label %555, label %251

251:                                              ; preds = %248
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %46) #19
  store double 3.000000e+00, ptr %46, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %47) #19
  store double 1.000000e+00, ptr %47, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %48) #19
  store double 0.000000e+00, ptr %48, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %49) #19
  store double 0.000000e+00, ptr %49, align 8, !tbaa !0
  %252 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %253 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @mixed, i32 noundef %252, ptr noundef nonnull %46, ptr noundef nonnull %47, i32 noundef %252, ptr noundef nonnull @main.a, ptr noundef nonnull @main.da, i32 noundef %252, ptr noundef nonnull %48, ptr noundef nonnull %49) #19
  %254 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @mixed, i32 noundef %254, ptr noundef nonnull %46, ptr noundef nonnull %47, i32 noundef %254, ptr noundef nonnull @main.a, ptr noundef nonnull @main.da, i32 noundef %254, ptr noundef nonnull %48, ptr noundef nonnull %49, ptr noundef %253) #19
  %255 = load double, ptr %49, align 8, !tbaa !0
  %256 = call fastcc i32 @wrong(double noundef %255, double noundef 2.400000e+01)
  %257 = icmp eq i32 %256, 0
  %258 = load ptr, ptr getelementptr inbounds ([4 x %struct.A], ptr @main.da, i64 0, i64 0, i32 1), align 8
  %259 = icmp eq ptr %258, %47
  %260 = select i1 %259, i32 %250, i32 15
  %261 = select i1 %257, i1 %259, i1 false
  %262 = select i1 %257, i32 %260, i32 14
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %49) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %48) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %47) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %46) #19
  br i1 %261, label %263, label %555

263:                                              ; preds = %251
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %50) #19
  store double 3.000000e+00, ptr %50, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %51) #19
  store double 1.000000e+00, ptr %51, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %52) #19
  store double 0.000000e+00, ptr %52, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %53) #19
  store double 0.000000e+00, ptr %53, align 8, !tbaa !0
  %264 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %265 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @front, i32 noundef %264, ptr noundef nonnull %50, ptr noundef nonnull %51, i32 noundef %264, ptr noundef nonnull @main.a.1, ptr noundef nonnull @main.da.2, i32 noundef %264, ptr noundef nonnull %52, ptr noundef nonnull %53) #19
  %266 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @front, i32 noundef %266, ptr noundef nonnull %50, ptr noundef nonnull %51, i32 noundef %266, ptr noundef nonnull @main.a.1, ptr noundef nonnull @main.da.2, i32 noundef %266, ptr noundef nonnull %52, ptr noundef nonnull %53, ptr noundef %265) #19
  %267 = load double, ptr %53, align 8, !tbaa !0
  %268 = call fastcc i32 @wrong(double noundef %267, double noundef 2.400000e+01)
  %269 = icmp eq i32 %268, 0
  %270 = load ptr, ptr getelementptr inbounds ([1 x %struct.F], ptr @main.da.2, i64 0, i64 0, i32 1), align 16
  %271 = icmp eq ptr %270, %51
  %272 = select i1 %271, i32 %262, i32 17
  %273 = select i1 %269, i1 %271, i1 false
  %274 = select i1 %269, i32 %272, i32 16
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %53) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %52) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %51) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %50) #19
  br i1 %273, label %275, label %555

275:                                              ; preds = %263
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %54) #19
  store double 3.000000e+00, ptr %54, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %55) #19
  store double 1.000000e+00, ptr %55, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %56) #19
  store double 0.000000e+00, ptr %56, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %57) #19
  store double 0.000000e+00, ptr %57, align 8, !tbaa !0
  %276 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %277 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @large, i32 noundef %276, ptr noundef nonnull %54, ptr noundef nonnull %55, i32 noundef %276, ptr noundef nonnull @main.a.3, ptr noundef nonnull @main.da.4, i32 noundef %276, ptr noundef nonnull %56, ptr noundef nonnull %57) #19
  %278 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @large, i32 noundef %278, ptr noundef nonnull %54, ptr noundef nonnull %55, i32 noundef %278, ptr noundef nonnull @main.a.3, ptr noundef nonnull @main.da.4, i32 noundef %278, ptr noundef nonnull %56, ptr noundef nonnull %57, ptr noundef %277) #19
  %279 = load double, ptr %57, align 8, !tbaa !0
  %280 = call fastcc i32 @wrong(double noundef %279, double noundef 6.000000e+02)
  %281 = icmp eq i32 %280, 0
  %282 = load ptr, ptr getelementptr inbounds ([1 x %struct.L], ptr @main.da.4, i64 0, i64 0, i32 1), align 16
  %283 = icmp eq ptr %282, %55
  %284 = select i1 %283, i32 %274, i32 19
  %285 = select i1 %281, i1 %283, i1 false
  %286 = select i1 %281, i32 %284, i32 18
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %57) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %56) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %55) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %54) #19
  br i1 %285, label %287, label %555

287:                                              ; preds = %275
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %58) #19
  store double 3.000000e+00, ptr %58, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %59) #19
  store double 1.000000e+00, ptr %59, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %60) #19
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %61) #19
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %61, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %62) #19
  store double 0.000000e+00, ptr %62, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %63) #19
  store double 0.000000e+00, ptr %63, align 8, !tbaa !0
  %288 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %289 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @down, i32 noundef %288, ptr noundef nonnull %58, ptr noundef nonnull %59, i32 noundef %288, ptr noundef nonnull %60, ptr noundef nonnull %61, i32 noundef %288, ptr noundef nonnull %62, ptr noundef nonnull %63) #19
  %290 = load double, ptr %62, align 8, !tbaa !0
  %291 = call fastcc i32 @wrong(double noundef %290, double noundef 3.000000e+01)
  %292 = icmp eq i32 %291, 0
  br i1 %292, label %293, label %300

293:                                              ; preds = %287
  %294 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @down, i32 noundef %294, ptr noundef nonnull %58, ptr noundef nonnull %59, i32 noundef %294, ptr noundef nonnull %60, ptr noundef nonnull %61, i32 noundef %294, ptr noundef nonnull %62, ptr noundef nonnull %63, ptr noundef %289) #19
  %295 = load double, ptr %63, align 8, !tbaa !0
  %296 = call fastcc i32 @wrong(double noundef %295, double noundef 1.000000e+01)
  %297 = icmp eq i32 %296, 0
  %298 = xor i1 %297, true
  %299 = select i1 %297, i32 %286, i32 21
  br label %300

300:                                              ; preds = %293, %287
  %301 = phi i1 [ true, %287 ], [ %298, %293 ]
  %302 = phi i32 [ 20, %287 ], [ %299, %293 ]
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %63) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %62) #19
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %61) #19
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %60) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %59) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %58) #19
  br i1 %301, label %555, label %303

303:                                              ; preds = %300
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %64) #19
  store double 3.000000e+00, ptr %64, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %65) #19
  store double 1.000000e+00, ptr %65, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %66) #19
  store double 0.000000e+00, ptr %66, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %67) #19
  store double 0.000000e+00, ptr %67, align 8, !tbaa !0
  %304 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %305 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @skipped, i32 noundef %304, ptr noundef nonnull %64, ptr noundef nonnull %65, i32 noundef %304, ptr noundef nonnull @main.a.5, ptr noundef nonnull @main.da.6, i32 noundef %304, ptr noundef nonnull %66, ptr noundef nonnull %67) #19
  %306 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @skipped, i32 noundef %306, ptr noundef nonnull %64, ptr noundef nonnull %65, i32 noundef %306, ptr noundef nonnull @main.a.5, ptr noundef nonnull @main.da.6, i32 noundef %306, ptr noundef nonnull %66, ptr noundef nonnull %67, ptr noundef %305) #19
  %307 = load double, ptr %67, align 8, !tbaa !0
  %308 = call fastcc i32 @wrong(double noundef %307, double noundef 2.400000e+01)
  %309 = icmp eq i32 %308, 0
  %310 = load ptr, ptr getelementptr inbounds ([1 x %struct.F], ptr @main.da.6, i64 0, i64 0, i32 1), align 16
  %311 = icmp eq ptr %310, %65
  %312 = select i1 %311, i32 %302, i32 27
  %313 = select i1 %309, i1 %311, i1 false
  %314 = select i1 %309, i32 %312, i32 26
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %67) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %66) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %65) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %64) #19
  br i1 %313, label %315, label %555

315:                                              ; preds = %303
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %68) #19
  store double 3.000000e+00, ptr %68, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %69) #19
  store double 1.000000e+00, ptr %69, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %70) #19
  store double 0.000000e+00, ptr %70, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %71) #19
  store double 0.000000e+00, ptr %71, align 8, !tbaa !0
  %316 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %317 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @skipped_flat, i32 noundef %316, ptr noundef nonnull %68, ptr noundef nonnull %69, i32 noundef %316, ptr noundef nonnull @main.a.7, ptr noundef nonnull @main.da.8, i32 noundef %316, ptr noundef nonnull %70, ptr noundef nonnull %71) #19
  %318 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @skipped_flat, i32 noundef %318, ptr noundef nonnull %68, ptr noundef nonnull %69, i32 noundef %318, ptr noundef nonnull @main.a.7, ptr noundef nonnull @main.da.8, i32 noundef %318, ptr noundef nonnull %70, ptr noundef nonnull %71, ptr noundef %317) #19
  %319 = load double, ptr %71, align 8, !tbaa !0
  %320 = call fastcc i32 @wrong(double noundef %319, double noundef 4.000000e+00)
  %321 = icmp eq i32 %320, 0
  %322 = load ptr, ptr getelementptr inbounds ([1 x %struct.F], ptr @main.da.8, i64 0, i64 0, i32 1), align 16
  %323 = icmp eq ptr %322, %69
  %324 = select i1 %323, i32 %314, i32 47
  %325 = select i1 %321, i1 %323, i1 false
  %326 = select i1 %321, i32 %324, i32 46
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %71) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %70) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %69) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %68) #19
  br i1 %325, label %327, label %555

327:                                              ; preds = %315
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %72) #19
  store double 3.000000e+00, ptr %72, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %73) #19
  store double 1.000000e+00, ptr %73, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %74) #19
  store double 0.000000e+00, ptr %74, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %75) #19
  store double 0.000000e+00, ptr %75, align 8, !tbaa !0
  %328 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %329 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @left, i32 noundef %328, ptr noundef nonnull %72, ptr noundef nonnull %73, i32 noundef %328, ptr noundef nonnull @main.a.9, ptr noundef nonnull @main.da.10, i32 noundef %328, ptr noundef nonnull %74, ptr noundef nonnull %75) #19
  %330 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @left, i32 noundef %330, ptr noundef nonnull %72, ptr noundef nonnull %73, i32 noundef %330, ptr noundef nonnull @main.a.9, ptr noundef nonnull @main.da.10, i32 noundef %330, ptr noundef nonnull %74, ptr noundef nonnull %75, ptr noundef %329) #19
  %331 = load double, ptr %75, align 8, !tbaa !0
  %332 = call fastcc i32 @wrong(double noundef %331, double noundef 2.400000e+01)
  %333 = icmp eq i32 %332, 0
  %334 = load ptr, ptr getelementptr inbounds ([1 x %struct.F], ptr @main.da.10, i64 0, i64 0, i32 1), align 16
  %335 = icmp eq ptr %334, %73
  %336 = select i1 %335, i32 %326, i32 49
  %337 = select i1 %333, i1 %335, i1 false
  %338 = select i1 %333, i32 %336, i32 48
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %75) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %74) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %73) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %72) #19
  br i1 %337, label %339, label %555

339:                                              ; preds = %327
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %76) #19
  store double 3.000000e+00, ptr %76, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %77) #19
  store double 1.000000e+00, ptr %77, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %78) #19
  store double 0.000000e+00, ptr %78, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %79) #19
  store double 0.000000e+00, ptr %79, align 8, !tbaa !0
  %340 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %341 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @given_length, i32 noundef %340, ptr noundef nonnull %76, ptr noundef nonnull %77, i32 noundef %340, ptr noundef nonnull @main.a.11, ptr noundef nonnull @main.da.12, i32 noundef %340, ptr noundef nonnull %78, ptr noundef nonnull %79) #19
  %342 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @given_length, i32 noundef %342, ptr noundef nonnull %76, ptr noundef nonnull %77, i32 noundef %342, ptr noundef nonnull @main.a.11, ptr noundef nonnull @main.da.12, i32 noundef %342, ptr noundef nonnull %78, ptr noundef nonnull %79, ptr noundef %341) #19
  %343 = load double, ptr %79, align 8, !tbaa !0
  %344 = call fastcc i32 @wrong(double noundef %343, double noundef 4.000000e+00)
  %345 = icmp eq i32 %344, 0
  %346 = load ptr, ptr getelementptr inbounds ([1 x %struct.L], ptr @main.da.12, i64 0, i64 0, i32 1), align 16
  %347 = icmp eq ptr %346, %77
  %348 = select i1 %347, i32 %338, i32 51
  %349 = select i1 %345, i1 %347, i1 false
  %350 = select i1 %345, i32 %348, i32 50
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %79) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %78) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %77) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %76) #19
  br i1 %349, label %351, label %555

351:                                              ; preds = %339
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %80) #19
  store double 3.000000e+00, ptr %80, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %81) #19
  store double 1.000000e+00, ptr %81, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %82) #19
  store double 0.000000e+00, ptr %82, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %83) #19
  store double 0.000000e+00, ptr %83, align 8, !tbaa !0
  %352 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %353 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @open_end, i32 noundef %352, ptr noundef nonnull %80, ptr noundef nonnull %81, i32 noundef %352, ptr noundef nonnull @main.a.13, ptr noundef nonnull @main.da.14, i32 noundef %352, ptr noundef nonnull %82, ptr noundef nonnull %83) #19
  %354 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @open_end, i32 noundef %354, ptr noundef nonnull %80, ptr noundef nonnull %81, i32 noundef %354, ptr noundef nonnull @main.a.13, ptr noundef nonnull @main.da.14, i32 noundef %354, ptr noundef nonnull %82, ptr noundef nonnull %83, ptr noundef %353) #19
  %355 = load double, ptr %83, align 8, !tbaa !0
  %356 = call fastcc i32 @wrong(double noundef %355, double noundef 4.000000e+00)
  %357 = icmp eq i32 %356, 0
  %358 = load ptr, ptr getelementptr inbounds ([1 x %struct.F], ptr @main.da.14, i64 0, i64 0, i32 1), align 16
  %359 = icmp eq ptr %358, %81
  %360 = select i1 %359, i32 %350, i32 53
  %361 = select i1 %357, i1 %359, i1 false
  %362 = select i1 %357, i32 %360, i32 52
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %83) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %82) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %81) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %80) #19
  br i1 %361, label %363, label %555

363:                                              ; preds = %351
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %84) #19
  store double 3.000000e+00, ptr %84, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %85) #19
  store double 1.000000e+00, ptr %85, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %86) #19
  store double 0.000000e+00, ptr %86, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %87) #19
  store double 0.000000e+00, ptr %87, align 8, !tbaa !0
  %364 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %365 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @either, i32 noundef %364, ptr noundef nonnull %84, ptr noundef nonnull %85, i32 noundef %364, ptr noundef nonnull @main.a.15, ptr noundef nonnull @main.da.16, i32 noundef %364, ptr noundef nonnull %86, ptr noundef nonnull %87) #19
  %366 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @either, i32 noundef %366, ptr noundef nonnull %84, ptr noundef nonnull %85, i32 noundef %366, ptr noundef nonnull @main.a.15, ptr noundef nonnull @main.da.16, i32 noundef %366, ptr noundef nonnull %86, ptr noundef nonnull %87, ptr noundef %365) #19
  %367 = load double, ptr %87, align 8, !tbaa !0
  %368 = call fastcc i32 @wrong(double noundef %367, double noundef 4.000000e+00)
  %369 = icmp eq i32 %368, 0
  %370 = load ptr, ptr getelementptr inbounds ([1 x %struct.O], ptr @main.da.16, i64 0, i64 0, i32 1), align 16
  %371 = icmp eq ptr %370, %85
  %372 = select i1 %371, i32 %362, i32 55
  %373 = select i1 %369, i1 %371, i1 false
  %374 = select i1 %369, i32 %372, i32 54
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %87) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %86) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %85) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %84) #19
  br i1 %373, label %375, label %555

375:                                              ; preds = %363
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %88) #19
  store double 3.000000e+00, ptr %88, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %89) #19
  store double 1.000000e+00, ptr %89, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %90) #19
  store double 0.000000e+00, ptr %90, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %91) #19
  store double 0.000000e+00, ptr %91, align 8, !tbaa !0
  %376 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %377 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @filled, i32 noundef %376, ptr noundef nonnull %88, ptr noundef nonnull %89, i32 noundef %376, ptr noundef nonnull @main.a.17, ptr noundef nonnull @main.da.18, i32 noundef %376, ptr noundef nonnull %90, ptr noundef nonnull %91) #19
  %378 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @filled, i32 noundef %378, ptr noundef nonnull %88, ptr noundef nonnull %89, i32 noundef %378, ptr noundef nonnull @main.a.17, ptr noundef nonnull @main.da.18, i32 noundef %378, ptr noundef nonnull %90, ptr noundef nonnull %91, ptr noundef %377) #19
  %379 = load double, ptr %91, align 8, !tbaa !0
  %380 = call fastcc i32 @wrong(double noundef %379, double noundef 4.000000e+00)
  %381 = icmp eq i32 %380, 0
  %382 = load ptr, ptr getelementptr inbounds ([1 x %struct.F], ptr @main.da.18, i64 0, i64 0, i32 1), align 16
  %383 = icmp eq ptr %382, %89
  %384 = select i1 %383, i32 %374, i32 57
  %385 = select i1 %381, i1 %383, i1 false
  %386 = select i1 %381, i32 %384, i32 56
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %91) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %90) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %89) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %88) #19
  br i1 %385, label %387, label %555

387:                                              ; preds = %375
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %92) #19
  store double 3.000000e+00, ptr %92, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %93) #19
  store double 1.000000e+00, ptr %93, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %94) #19
  store double 0.000000e+00, ptr %94, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %95) #19
  store double 0.000000e+00, ptr %95, align 8, !tbaa !0
  %388 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %389 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @at_end, i32 noundef %388, ptr noundef nonnull %92, ptr noundef nonnull %93, i32 noundef %388, ptr noundef nonnull @main.a.19, ptr noundef nonnull @main.da.20, i32 noundef %388, ptr noundef nonnull %94, ptr noundef nonnull %95) #19
  %390 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @at_end, i32 noundef %390, ptr noundef nonnull %92, ptr noundef nonnull %93, i32 noundef %390, ptr noundef nonnull @main.a.19, ptr noundef nonnull @main.da.20, i32 noundef %390, ptr noundef nonnull %94, ptr noundef nonnull %95, ptr noundef %389) #19
  %391 = load double, ptr %95, align 8, !tbaa !0
  %392 = call fastcc i32 @wrong(double noundef %391, double noundef 4.000000e+00)
  %393 = icmp eq i32 %392, 0
  %394 = load ptr, ptr getelementptr inbounds ([1 x %struct.F], ptr @main.da.20, i64 0, i64 0, i32 1), align 16
  %395 = icmp eq ptr %394, %93
  %396 = select i1 %395, i32 %386, i32 59
  %397 = select i1 %393, i1 %395, i1 false
  %398 = select i1 %393, i32 %396, i32 58
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %95) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %94) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %93) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %92) #19
  br i1 %397, label %399, label %555

399:                                              ; preds = %387
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %96) #19
  store double 3.000000e+00, ptr %96, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %97) #19
  store double 1.000000e+00, ptr %97, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %98) #19
  store double 0.000000e+00, ptr %98, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %99) #19
  store double 0.000000e+00, ptr %99, align 8, !tbaa !0
  %400 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %401 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @put_behind, i32 noundef %400, ptr noundef nonnull %96, ptr noundef nonnull %97, i32 noundef %400, ptr noundef nonnull @main.a.21, ptr noundef nonnull @main.da.22, i32 noundef %400, ptr noundef nonnull %98, ptr noundef nonnull %99) #19
  %402 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @put_behind, i32 noundef %402, ptr noundef nonnull %96, ptr noundef nonnull %97, i32 noundef %402, ptr noundef nonnull @main.a.21, ptr noundef nonnull @main.da.22, i32 noundef %402, ptr noundef nonnull %98, ptr noundef nonnull %99, ptr noundef %401) #19
  %403 = load double, ptr %99, align 8, !tbaa !0
  %404 = call fastcc i32 @wrong(double noundef %403, double noundef 4.000000e+00)
  %405 = icmp eq i32 %404, 0
  %406 = load ptr, ptr getelementptr inbounds ([1 x %struct.F], ptr @main.da.22, i64 0, i64 0, i32 1), align 16
  %407 = icmp eq ptr %406, %97
  %408 = select i1 %407, i32 %398, i32 61
  %409 = select i1 %405, i1 %407, i1 false
  %410 = select i1 %405, i32 %408, i32 60
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %99) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %98) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %97) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %96) #19
  br i1 %409, label %411, label %555

411:                                              ; preds = %399
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %100) #19
  store double 3.000000e+00, ptr %100, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %101) #19
  store double 1.000000e+00, ptr %101, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %102) #19
  store double 0.000000e+00, ptr %102, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %103) #19
  store double 0.000000e+00, ptr %103, align 8, !tbaa !0
  %412 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %413 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @tagged, i32 noundef %412, ptr noundef nonnull %100, ptr noundef nonnull %101, i32 noundef %412, ptr noundef nonnull @main.a.23, ptr noundef nonnull @main.da.24, i32 noundef %412, ptr noundef nonnull %102, ptr noundef nonnull %103) #19
  %414 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @tagged, i32 noundef %414, ptr noundef nonnull %100, ptr noundef nonnull %101, i32 noundef %414, ptr noundef nonnull @main.a.23, ptr noundef nonnull @main.da.24, i32 noundef %414, ptr noundef nonnull %102, ptr noundef nonnull %103, ptr noundef %413) #19
  %415 = load double, ptr %103, align 8, !tbaa !0
  %416 = call fastcc i32 @wrong(double noundef %415, double noundef 6.000000e+00)
  %417 = icmp eq i32 %416, 0
  %418 = load ptr, ptr getelementptr inbounds ([2 x %struct.K], ptr @main.da.24, i64 0, i64 0, i32 1), align 8
  %419 = icmp eq ptr %418, %101
  %420 = select i1 %419, i32 %410, i32 63
  %421 = select i1 %417, i1 %419, i1 false
  %422 = select i1 %417, i32 %420, i32 62
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %103) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %102) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %101) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %100) #19
  br i1 %421, label %423, label %555

423:                                              ; preds = %411
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %104) #19
  store double 3.000000e+00, ptr %104, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %105) #19
  store double 1.000000e+00, ptr %105, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %106) #19
  store double 0.000000e+00, ptr %106, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %107) #19
  store double 0.000000e+00, ptr %107, align 8, !tbaa !0
  %424 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %425 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @in_turn, i32 noundef %424, ptr noundef nonnull %104, ptr noundef nonnull %105, i32 noundef %424, ptr noundef nonnull @main.a.25, ptr noundef nonnull @main.da.26, i32 noundef %424, ptr noundef nonnull %106, ptr noundef nonnull %107) #19
  %426 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @in_turn, i32 noundef %426, ptr noundef nonnull %104, ptr noundef nonnull %105, i32 noundef %426, ptr noundef nonnull @main.a.25, ptr noundef nonnull @main.da.26, i32 noundef %426, ptr noundef nonnull %106, ptr noundef nonnull %107, ptr noundef %425) #19
  %427 = load double, ptr %107, align 8, !tbaa !0
  %428 = call fastcc i32 @wrong(double noundef %427, double noundef 4.000000e+00)
  %429 = icmp eq i32 %428, 0
  %430 = load ptr, ptr getelementptr inbounds ([4 x %struct.Q], ptr @main.da.26, i64 0, i64 3), align 16
  %431 = icmp eq ptr %430, %105
  %432 = select i1 %431, i32 %422, i32 67
  %433 = select i1 %429, i1 %431, i1 false
  %434 = select i1 %429, i32 %432, i32 66
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %107) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %106) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %105) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %104) #19
  br i1 %433, label %435, label %555

435:                                              ; preds = %423
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %108) #19
  store double 3.000000e+00, ptr %108, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %109) #19
  store double 1.000000e+00, ptr %109, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %110) #19
  store double 0.000000e+00, ptr %110, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %111) #19
  store double 0.000000e+00, ptr %111, align 8, !tbaa !0
  %436 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %437 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @copied_away, i32 noundef %436, ptr noundef nonnull %108, ptr noundef nonnull %109, i32 noundef %436, ptr noundef nonnull @main.a.27, ptr noundef nonnull @main.da.28, i32 noundef %436, ptr noundef nonnull %110, ptr noundef nonnull %111) #19
  %438 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @copied_away, i32 noundef %438, ptr noundef nonnull %108, ptr noundef nonnull %109, i32 noundef %438, ptr noundef nonnull @main.a.27, ptr noundef nonnull @main.da.28, i32 noundef %438, ptr noundef nonnull %110, ptr noundef nonnull %111, ptr noundef %437) #19
  %439 = load double, ptr %111, align 8, !tbaa !0
  %440 = call fastcc i32 @wrong(double noundef %439, double noundef 8.000000e+00)
  %441 = icmp eq i32 %440, 0
  %442 = load ptr, ptr getelementptr inbounds ([5 x %struct.V], ptr @main.da.28, i64 0, i64 4), align 16
  %443 = icmp eq ptr %442, %109
  %444 = select i1 %443, i32 %434, i32 69
  %445 = select i1 %441, i1 %443, i1 false
  %446 = select i1 %441, i32 %444, i32 68
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %111) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %110) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %109) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %108) #19
  br i1 %445, label %447, label %555

447:                                              ; preds = %435
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %112) #19
  store double 3.000000e+00, ptr %112, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %113) #19
  store double 1.000000e+00, ptr %113, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %114) #19
  store double 0.000000e+00, ptr %114, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %115) #19
  store double 0.000000e+00, ptr %115, align 8, !tbaa !0
  %448 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %449 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @before_loop, i32 noundef %448, ptr noundef nonnull %112, ptr noundef nonnull %113, i32 noundef %448, ptr noundef nonnull @main.a.29, ptr noundef nonnull @main.da.30, i32 noundef %448, ptr noundef nonnull %114, ptr noundef nonnull %115) #19
  %450 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @before_loop, i32 noundef %450, ptr noundef nonnull %112, ptr noundef nonnull %113, i32 noundef %450, ptr noundef nonnull @main.a.29, ptr noundef nonnull @main.da.30, i32 noundef %450, ptr noundef nonnull %114, ptr noundef nonnull %115, ptr noundef %449) #19
  %451 = load double, ptr %115, align 8, !tbaa !0
  %452 = call fastcc i32 @wrong(double noundef %451, double noundef 8.000000e+00)
  %453 = icmp eq i32 %452, 0
  %454 = load ptr, ptr getelementptr inbounds ([5 x %struct.V], ptr @main.da.30, i64 0, i64 4), align 16
  %455 = icmp eq ptr %454, %113
  %456 = select i1 %455, i32 %446, i32 73
  %457 = select i1 %453, i1 %455, i1 false
  %458 = select i1 %453, i32 %456, i32 72
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %115) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %114) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %113) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %112) #19
  br i1 %457, label %459, label %555

459:                                              ; preds = %447
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %116) #19
  store double 3.000000e+00, ptr %116, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %117) #19
  store double 1.000000e+00, ptr %117, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %118) #19
  store double 0.000000e+00, ptr %118, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %119) #19
  store double 0.000000e+00, ptr %119, align 8, !tbaa !0
  %460 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %461 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @as_numbers, i32 noundef %460, ptr noundef nonnull %116, ptr noundef nonnull %117, i32 noundef %460, ptr noundef nonnull @main.a.31, ptr noundef nonnull @main.da.32, i32 noundef %460, ptr noundef nonnull %118, ptr noundef nonnull %119) #19
  %462 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @as_numbers, i32 noundef %462, ptr noundef nonnull %116, ptr noundef nonnull %117, i32 noundef %462, ptr noundef nonnull @main.a.31, ptr noundef nonnull @main.da.32, i32 noundef %462, ptr noundef nonnull %118, ptr noundef nonnull %119, ptr noundef %461) #19
  %463 = load double, ptr %119, align 8, !tbaa !0
  %464 = call fastcc i32 @wrong(double noundef %463, double noundef 2.000000e+00)
  %465 = icmp eq i32 %464, 0
  %466 = load ptr, ptr @main.da.32, align 16
  %467 = icmp eq ptr %466, %117
  %468 = select i1 %467, i32 %458, i32 71
  %469 = select i1 %465, i1 %467, i1 false
  %470 = select i1 %465, i32 %468, i32 70
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %119) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %118) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %117) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %116) #19
  br i1 %469, label %471, label %555

471:                                              ; preds = %459
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %120) #19
  store double 3.000000e+00, ptr %120, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %121) #19
  store double 1.000000e+00, ptr %121, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %122) #19
  store double 0.000000e+00, ptr %122, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %123) #19
  store double 0.000000e+00, ptr %123, align 8, !tbaa !0
  %472 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %473 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @behind, i32 noundef %472, ptr noundef nonnull %120, ptr noundef nonnull %121, i32 noundef %472, ptr noundef nonnull @main.a.33, ptr noundef nonnull @main.da.34, i32 noundef %472, ptr noundef nonnull %122, ptr noundef nonnull %123) #19
  %474 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @behind, i32 noundef %474, ptr noundef nonnull %120, ptr noundef nonnull %121, i32 noundef %474, ptr noundef nonnull @main.a.33, ptr noundef nonnull @main.da.34, i32 noundef %474, ptr noundef nonnull %122, ptr noundef nonnull %123, ptr noundef %473) #19
  %475 = load double, ptr %123, align 8, !tbaa !0
  %476 = call fastcc i32 @wrong(double noundef %475, double noundef 2.400000e+01)
  %477 = icmp eq i32 %476, 0
  %478 = load ptr, ptr @main.da.34, align 16
  %479 = icmp eq ptr %478, %121
  %480 = select i1 %479, i32 %470, i32 45
  %481 = select i1 %477, i1 %479, i1 false
  %482 = select i1 %477, i32 %480, i32 44
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %123) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %122) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %121) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %120) #19
  br i1 %481, label %483, label %555

483:                                              ; preds = %471
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %124) #19
  store double 3.000000e+00, ptr %124, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %125) #19
  store double 1.000000e+00, ptr %125, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %126) #19
  store double 0.000000e+00, ptr %126, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %127) #19
  store double 0.000000e+00, ptr %127, align 8, !tbaa !0
  %484 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %485 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @gaps, i32 noundef %484, ptr noundef nonnull %124, ptr noundef nonnull %125, i32 noundef %484, ptr noundef nonnull @main.a.35, ptr noundef nonnull @main.da.36, i32 noundef %484, ptr noundef nonnull %126, ptr noundef nonnull %127) #19
  %486 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @gaps, i32 noundef %486, ptr noundef nonnull %124, ptr noundef nonnull %125, i32 noundef %486, ptr noundef nonnull @main.a.35, ptr noundef nonnull @main.da.36, i32 noundef %486, ptr noundef nonnull %126, ptr noundef nonnull %127, ptr noundef %485) #19
  %487 = load double, ptr %127, align 8, !tbaa !0
  %488 = call fastcc i32 @wrong(double noundef %487, double noundef 4.000000e+00)
  %489 = icmp eq i32 %488, 0
  %490 = load ptr, ptr getelementptr inbounds ([4 x %struct.A], ptr @main.da.36, i64 0, i64 0, i32 1), align 8
  %491 = icmp eq ptr %490, %125
  %492 = select i1 %491, i32 %482, i32 29
  %493 = select i1 %489, i1 %491, i1 false
  %494 = select i1 %489, i32 %492, i32 28
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %127) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %126) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %125) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %124) #19
  br i1 %493, label %495, label %555

495:                                              ; preds = %483
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %128) #19
  store double 3.000000e+00, ptr %128, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %129) #19
  store double 1.000000e+00, ptr %129, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %130) #19
  store double 0.000000e+00, ptr %130, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %131) #19
  store double 0.000000e+00, ptr %131, align 8, !tbaa !0
  %496 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %497 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @copied, i32 noundef %496, ptr noundef nonnull %128, ptr noundef nonnull %129, i32 noundef %496, ptr noundef nonnull @main.a.37, ptr noundef nonnull @main.da.38, i32 noundef %496, ptr noundef nonnull %130, ptr noundef nonnull %131) #19
  %498 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @copied, i32 noundef %498, ptr noundef nonnull %128, ptr noundef nonnull %129, i32 noundef %498, ptr noundef nonnull @main.a.37, ptr noundef nonnull @main.da.38, i32 noundef %498, ptr noundef nonnull %130, ptr noundef nonnull %131, ptr noundef %497) #19
  %499 = load double, ptr %131, align 8, !tbaa !0
  %500 = call fastcc i32 @wrong(double noundef %499, double noundef 1.000000e+00)
  %501 = icmp eq i32 %500, 0
  %502 = load ptr, ptr getelementptr inbounds ([4 x %struct.A], ptr @main.da.38, i64 0, i64 0, i32 1), align 8
  %503 = icmp eq ptr %502, %129
  %504 = select i1 %503, i32 %494, i32 31
  %505 = select i1 %501, i1 %503, i1 false
  %506 = select i1 %501, i32 %504, i32 30
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %131) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %130) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %129) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %128) #19
  br i1 %505, label %507, label %555

507:                                              ; preds = %495
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %132) #19
  store double 3.000000e+00, ptr %132, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %133) #19
  store double 1.000000e+00, ptr %133, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %134) #19
  store double 0.000000e+00, ptr %134, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %135) #19
  store double 0.000000e+00, ptr %135, align 8, !tbaa !0
  %508 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %509 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @caller, i32 noundef %508, ptr noundef nonnull %132, ptr noundef nonnull %133, i32 noundef %508, ptr noundef nonnull @main.a.39, ptr noundef nonnull @main.da.40, i32 noundef %508, ptr noundef nonnull %134, ptr noundef nonnull %135) #19
  %510 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @caller, i32 noundef %510, ptr noundef nonnull %132, ptr noundef nonnull %133, i32 noundef %510, ptr noundef nonnull @main.a.39, ptr noundef nonnull @main.da.40, i32 noundef %510, ptr noundef nonnull %134, ptr noundef nonnull %135, ptr noundef %509) #19
  %511 = load double, ptr %135, align 8, !tbaa !0
  %512 = call fastcc i32 @wrong(double noundef %511, double noundef 1.000000e+00)
  %513 = icmp eq i32 %512, 0
  %514 = load ptr, ptr getelementptr inbounds ([4 x %struct.A], ptr @main.da.40, i64 0, i64 0, i32 1), align 8
  %515 = icmp eq ptr %514, %133
  %516 = select i1 %515, i32 %506, i32 33
  %517 = select i1 %513, i1 %515, i1 false
  %518 = select i1 %513, i32 %516, i32 32
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %135) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %134) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %133) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %132) #19
  br i1 %517, label %519, label %555

519:                                              ; preds = %507
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %136) #19
  store double 3.000000e+00, ptr %136, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %137) #19
  store double 1.000000e+00, ptr %137, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %138) #19
  store double 0.000000e+00, ptr %138, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %139) #19
  store double 0.000000e+00, ptr %139, align 8, !tbaa !0
  %520 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %521 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @caller_large, i32 noundef %520, ptr noundef nonnull %136, ptr noundef nonnull %137, i32 noundef %520, ptr noundef nonnull @main.a.41, ptr noundef nonnull @main.da.42, i32 noundef %520, ptr noundef nonnull %138, ptr noundef nonnull %139) #19
  %522 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @caller_large, i32 noundef %522, ptr noundef nonnull %136, ptr noundef nonnull %137, i32 noundef %522, ptr noundef nonnull @main.a.41, ptr noundef nonnull @main.da.42, i32 noundef %522, ptr noundef nonnull %138, ptr noundef nonnull %139, ptr noundef %521) #19
  %523 = load double, ptr %139, align 8, !tbaa !0
  %524 = call fastcc i32 @wrong(double noundef %523, double noundef 1.000000e+02)
  %525 = icmp eq i32 %524, 0
  %526 = load ptr, ptr getelementptr inbounds ([1 x %struct.L], ptr @main.da.42, i64 0, i64 0, i32 1), align 16
  %527 = icmp eq ptr %526, %137
  %528 = select i1 %527, i32 %518, i32 35
  %529 = select i1 %525, i1 %527, i1 false
  %530 = select i1 %525, i32 %528, i32 34
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %139) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %138) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %137) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %136) #19
  br i1 %529, label %531, label %555

531:                                              ; preds = %519
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %140) #19
  store double 3.000000e+00, ptr %140, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %141) #19
  store double 1.000000e+00, ptr %141, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %142) #19
  store double 0.000000e+00, ptr %142, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %143) #19
  store double 0.000000e+00, ptr %143, align 8, !tbaa !0
  %532 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %533 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @walked, i32 noundef %532, ptr noundef nonnull %140, ptr noundef nonnull %141, i32 noundef %532, ptr noundef nonnull @main.a.43, ptr noundef nonnull @main.da.44, i32 noundef %532, ptr noundef nonnull %142, ptr noundef nonnull %143) #19
  %534 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @walked, i32 noundef %534, ptr noundef nonnull %140, ptr noundef nonnull %141, i32 noundef %534, ptr noundef nonnull @main.a.43, ptr noundef nonnull @main.da.44, i32 noundef %534, ptr noundef nonnull %142, ptr noundef nonnull %143, ptr noundef %533) #19
  %535 = load double, ptr %143, align 8, !tbaa !0
  %536 = call fastcc i32 @wrong(double noundef %535, double noundef 1.000000e+02)
  %537 = icmp eq i32 %536, 0
  %538 = load ptr, ptr getelementptr inbounds ([1 x %struct.W], ptr @main.da.44, i64 0, i64 0, i32 1), align 16
  %539 = icmp eq ptr %538, %141
  %540 = select i1 %539, i32 %530, i32 37
  %541 = select i1 %537, i1 %539, i1 false
  %542 = select i1 %537, i32 %540, i32 36
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %143) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %142) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %141) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %140) #19
  br i1 %541, label %543, label %555

543:                                              ; preds = %531
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %144) #19
  store double 3.000000e+00, ptr %144, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %145) #19
  store double 1.000000e+00, ptr %145, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %146) #19
  store double 0.000000e+00, ptr %146, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %147) #19
  store double 0.000000e+00, ptr %147, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 64, ptr nonnull %148) #19
  call void @llvm.lifetime.start.p0(i64 64, ptr nonnull %149) #19
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(64) %149, i8 0, i64 64, i1 false)
  %544 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %545 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @counts, i32 noundef %544, ptr noundef nonnull %144, ptr noundef nonnull %145, i32 noundef %544, ptr noundef nonnull %148, ptr noundef nonnull %149, i32 noundef %544, ptr noundef nonnull %146, ptr noundef nonnull %147) #19
  %546 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @counts, i32 noundef %546, ptr noundef nonnull %144, ptr noundef nonnull %145, i32 noundef %546, ptr noundef nonnull %148, ptr noundef nonnull %149, i32 noundef %546, ptr noundef nonnull %146, ptr noundef nonnull %147, ptr noundef %545) #19
  %547 = load double, ptr %147, align 8, !tbaa !0
  %548 = call fastcc i32 @wrong(double noundef %547, double noundef 3.400000e+01)
  %549 = icmp eq i32 %548, 0
  %550 = getelementptr inbounds [4 x %struct.J], ptr %149, i64 0, i64 1, i32 1
  %551 = load i64, ptr %550, align 8
  %552 = icmp eq i64 %551, 8
  %553 = select i1 %552, i32 0, i32 39
  %554 = select i1 %549, i32 %553, i32 38
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %149) #19
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %148) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %147) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %146) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %145) #19
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %144) #19
  br label %555

555:                                              ; preds = %543, %531, %519, %507, %495, %483, %471, %459, %447, %435, %423, %411, %399, %387, %375, %363, %351, %339, %327, %315, %303, %300, %275, %263, %251, %248, %230, %212, %194, %178, %162
  %556 = phi i32 [ %164, %162 ], [ %180, %178 ], [ %196, %194 ], [ %214, %212 ], [ %232, %230 ], [ %250, %248 ], [ %262, %251 ], [ %274, %263 ], [ %286, %275 ], [ %302, %300 ], [ %314, %303 ], [ %326, %315 ], [ %338, %327 ], [ %350, %339 ], [ %362, %351 ], [ %374, %363 ], [ %386, %375 ], [ %398, %387 ], [ %410, %399 ], [ %422, %411 ], [ %434, %423 ], [ %446, %435 ], [ %458, %447 ], [ %470, %459 ], [ %482, %471 ], [ %494, %483 ], [ %506, %495 ], [ %518, %507 ], [ %530, %519 ], [ %542, %531 ], [ %554, %543 ]
  ret i32 %556
}

declare void @llvm.lifetime.start.p0(i64 immarg, ptr nocapture) #1

declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg) #2

declare ptr @__enzyme_augmentfwd(ptr noundef, ...) #3

define internal void @given(ptr noalias nocapture noundef readonly %0, ptr noalias nocapture noundef %1, ptr noalias nocapture noundef writeonly %2) #4 {
  %4 = load i32, ptr @n, align 4, !tbaa !4
  %5 = icmp sgt i32 %4, 0
  br i1 %5, label %6, label %9

6:                                                ; preds = %3
  %7 = load double, ptr %0, align 8, !tbaa !0
  %8 = zext i32 %4 to i64
  br label %13

9:                                                ; preds = %13, %3
  %10 = icmp sgt i32 %4, 0
  br i1 %10, label %11, label %21

11:                                               ; preds = %9
  %12 = zext i32 %4 to i64
  br label %29

13:                                               ; preds = %6, %13
  %14 = phi i64 [ 0, %6 ], [ %15, %13 ]
  %15 = add nuw nsw i64 %14, 1
  %16 = trunc i64 %15 to i32
  %17 = sitofp i32 %16 to double
  %18 = fmul double %7, %17
  %19 = getelementptr inbounds double, ptr %1, i64 %14
  store double %18, ptr %19, align 8, !tbaa !0
  %20 = icmp eq i64 %15, %8
  br i1 %20, label %9, label %13

21:                                               ; preds = %29, %9
  %22 = phi double [ 0.000000e+00, %9 ], [ %34, %29 ]
  %23 = shl nsw i32 %4, 3
  %24 = sext i32 %23 to i64
  tail call void @llvm.memset.p0.i64(ptr align 8 %1, i8 0, i64 %24, i1 false)
  %25 = icmp sgt i32 %4, 0
  br i1 %25, label %26, label %37

26:                                               ; preds = %21
  %27 = load double, ptr %0, align 8, !tbaa !0
  %28 = zext i32 %4 to i64
  br label %39

29:                                               ; preds = %11, %29
  %30 = phi i64 [ 0, %11 ], [ %35, %29 ]
  %31 = phi double [ 0.000000e+00, %11 ], [ %34, %29 ]
  %32 = getelementptr inbounds double, ptr %1, i64 %30
  %33 = load double, ptr %32, align 8, !tbaa !0
  %34 = fadd double %31, %33
  %35 = add nuw nsw i64 %30, 1
  %36 = icmp eq i64 %35, %12
  br i1 %36, label %21, label %29

37:                                               ; preds = %39, %21
  %38 = phi double [ %22, %21 ], [ %44, %39 ]
  store double %38, ptr %2, align 8, !tbaa !0
  ret void

39:                                               ; preds = %26, %39
  %40 = phi i64 [ 0, %26 ], [ %45, %39 ]
  %41 = phi double [ %22, %26 ], [ %44, %39 ]
  %42 = getelementptr inbounds double, ptr %1, i64 %40
  %43 = load double, ptr %42, align 8, !tbaa !0
  %44 = tail call double @llvm.fmuladd.f64(double %43, double %27, double %41)
  %45 = add nuw nsw i64 %40, 1
  %46 = icmp eq i64 %45, %28
  br i1 %46, label %37, label %39
}

define internal fastcc i32 @wrong(double noundef %0, double noundef %1) unnamed_addr #5 {
  %3 = fsub double %0, %1
  %4 = fcmp ogt double %3, 1.000000e-09
  %5 = fcmp olt double %3, -1.000000e-09
  %6 = or i1 %4, %5
  %7 = zext i1 %6 to i32
  ret i32 %7
}

declare void @__enzyme_fwdsplit(ptr noundef, ...) #3

declare void @llvm.lifetime.end.p0(i64 immarg, ptr nocapture) #1

define internal void @own(ptr noalias nocapture noundef readonly %0, ptr noalias nocapture readnone %1, ptr noalias nocapture noundef writeonly %2) #0 {
  %4 = load i32, ptr @n, align 4, !tbaa !4
  %5 = shl nsw i32 %4, 3
  %6 = sext i32 %5 to i64
  %7 = tail call ptr @malloc(i64 noundef %6) #20
  %8 = icmp sgt i32 %4, 0
  br i1 %8, label %9, label %12

9:                                                ; preds = %3
  %10 = load double, ptr %0, align 8, !tbaa !0
  %11 = zext i32 %4 to i64
  br label %16

12:                                               ; preds = %16, %3
  %13 = icmp sgt i32 %4, 0
  br i1 %13, label %14, label %24

14:                                               ; preds = %12
  %15 = zext i32 %4 to i64
  br label %29

16:                                               ; preds = %9, %16
  %17 = phi i64 [ 0, %9 ], [ %18, %16 ]
  %18 = add nuw nsw i64 %17, 1
  %19 = trunc i64 %18 to i32
  %20 = sitofp i32 %19 to double
  %21 = fmul double %10, %20
  %22 = getelementptr inbounds double, ptr %7, i64 %17
  store double %21, ptr %22, align 8, !tbaa !0
  %23 = icmp eq i64 %18, %11
  br i1 %23, label %12, label %16

24:                                               ; preds = %29, %12
  %25 = phi double [ 0.000000e+00, %12 ], [ %34, %29 ]
  tail call void @llvm.memset.p0.i64(ptr align 8 %7, i8 0, i64 %6, i1 false)
  %26 = icmp sgt i32 %4, 0
  br i1 %26, label %27, label %37

27:                                               ; preds = %24
  %28 = zext i32 %4 to i64
  br label %39

29:                                               ; preds = %14, %29
  %30 = phi i64 [ 0, %14 ], [ %35, %29 ]
  %31 = phi double [ 0.000000e+00, %14 ], [ %34, %29 ]
  %32 = getelementptr inbounds double, ptr %7, i64 %30
  %33 = load double, ptr %32, align 8, !tbaa !0
  %34 = fadd double %31, %33
  %35 = add nuw nsw i64 %30, 1
  %36 = icmp eq i64 %35, %15
  br i1 %36, label %24, label %29

37:                                               ; preds = %39, %24
  %38 = phi double [ %25, %24 ], [ %44, %39 ]
  tail call void @free(ptr noundef %7)
  store double %38, ptr %2, align 8, !tbaa !0
  ret void

39:                                               ; preds = %27, %39
  %40 = phi i64 [ 0, %27 ], [ %45, %39 ]
  %41 = phi double [ %25, %27 ], [ %44, %39 ]
  %42 = getelementptr inbounds double, ptr %7, i64 %40
  %43 = load double, ptr %42, align 8, !tbaa !0
  %44 = fadd double %41, %43
  %45 = add nuw nsw i64 %40, 1
  %46 = icmp eq i64 %45, %28
  br i1 %46, label %37, label %39
}

define internal void @rounds(ptr noalias nocapture noundef readonly %0, ptr noalias nocapture readnone %1, ptr noalias nocapture noundef writeonly %2) #0 {
  %4 = load i32, ptr @n, align 4, !tbaa !4
  %5 = icmp sgt i32 %4, 1
  br i1 %5, label %6, label %9

6:                                                ; preds = %3
  %7 = load double, ptr %0, align 8, !tbaa !0
  %8 = zext i32 %4 to i64
  br label %11

9:                                                ; preds = %30, %3
  %10 = phi double [ 0.000000e+00, %3 ], [ %38, %30 ]
  store double %10, ptr %2, align 8, !tbaa !0
  ret void

11:                                               ; preds = %6, %30
  %12 = phi i64 [ 1, %6 ], [ %31, %30 ]
  %13 = phi double [ 0.000000e+00, %6 ], [ %38, %30 ]
  %14 = shl nsw i64 %12, 3
  %15 = tail call ptr @malloc(i64 noundef %14) #20
  br label %16

16:                                               ; preds = %11, %16
  %17 = phi i64 [ 0, %11 ], [ %19, %16 ]
  %18 = getelementptr inbounds double, ptr %15, i64 %17
  store double %7, ptr %18, align 8, !tbaa !0
  %19 = add nuw nsw i64 %17, 1
  %20 = icmp eq i64 %19, %12
  br i1 %20, label %22, label %16

21:                                               ; preds = %22
  tail call void @llvm.memset.p0.i64(ptr align 8 %15, i8 0, i64 %14, i1 false)
  br label %33

22:                                               ; preds = %16, %22
  %23 = phi i64 [ %28, %22 ], [ 0, %16 ]
  %24 = phi double [ %27, %22 ], [ %13, %16 ]
  %25 = getelementptr inbounds double, ptr %15, i64 %23
  %26 = load double, ptr %25, align 8, !tbaa !0
  %27 = fadd double %24, %26
  %28 = add nuw nsw i64 %23, 1
  %29 = icmp eq i64 %28, %12
  br i1 %29, label %21, label %22

30:                                               ; preds = %33
  tail call void @free(ptr noundef %15)
  %31 = add nuw nsw i64 %12, 1
  %32 = icmp eq i64 %31, %8
  br i1 %32, label %9, label %11

33:                                               ; preds = %21, %33
  %34 = phi i64 [ 0, %21 ], [ %39, %33 ]
  %35 = phi double [ %27, %21 ], [ %38, %33 ]
  %36 = getelementptr inbounds double, ptr %15, i64 %34
  %37 = load double, ptr %36, align 8, !tbaa !0
  %38 = fadd double %35, %37
  %39 = add nuw nsw i64 %34, 1
  %40 = icmp eq i64 %39, %12
  br i1 %40, label %30, label %33
}

define internal void @mixed(ptr noalias noundef %0, ptr noalias nocapture noundef %1, ptr noalias nocapture noundef writeonly %2) #4 {
  %4 = load i32, ptr @n, align 4, !tbaa !4
  %5 = shl nsw i32 %4, 4
  %6 = sext i32 %5 to i64
  tail call void @llvm.memset.p0.i64(ptr align 8 %1, i8 0, i64 %6, i1 false)
  %7 = icmp sgt i32 %4, 0
  br i1 %7, label %8, label %11

8:                                                ; preds = %3
  %9 = load double, ptr %0, align 8, !tbaa !0
  %10 = zext i32 %4 to i64
  br label %15

11:                                               ; preds = %15, %3
  %12 = icmp sgt i32 %4, 0
  br i1 %12, label %13, label %21

13:                                               ; preds = %11
  %14 = zext i32 %4 to i64
  br label %23

15:                                               ; preds = %8, %15
  %16 = phi i64 [ 0, %8 ], [ %19, %15 ]
  %17 = getelementptr inbounds %struct.A, ptr %1, i64 %16
  store double %9, ptr %17, align 8, !tbaa !6
  %18 = getelementptr inbounds %struct.A, ptr %1, i64 %16, i32 1
  store ptr %0, ptr %18, align 8, !tbaa !9
  %19 = add nuw nsw i64 %16, 1
  %20 = icmp eq i64 %19, %10
  br i1 %20, label %11, label %15

21:                                               ; preds = %23, %11
  %22 = phi double [ 0.000000e+00, %11 ], [ %31, %23 ]
  store double %22, ptr %2, align 8, !tbaa !0
  ret void

23:                                               ; preds = %13, %23
  %24 = phi i64 [ 0, %13 ], [ %32, %23 ]
  %25 = phi double [ 0.000000e+00, %13 ], [ %31, %23 ]
  %26 = getelementptr inbounds %struct.A, ptr %1, i64 %24
  %27 = load double, ptr %26, align 8, !tbaa !6
  %28 = getelementptr inbounds %struct.A, ptr %1, i64 %24, i32 1
  %29 = load ptr, ptr %28, align 8, !tbaa !9
  %30 = load double, ptr %29, align 8, !tbaa !0
  %31 = tail call double @llvm.fmuladd.f64(double %27, double %30, double %25)
  %32 = add nuw nsw i64 %24, 1
  %33 = icmp eq i64 %32, %14
  br i1 %33, label %21, label %23
}

define internal void @front(ptr noalias noundef %0, ptr noalias nocapture noundef %1, ptr noalias nocapture noundef writeonly %2) #4 {
  %4 = getelementptr inbounds %struct.F, ptr %1, i64 0, i32 1
  store ptr %0, ptr %4, align 8, !tbaa !10
  %5 = load i32, ptr @n, align 4, !tbaa !4
  %6 = icmp sgt i32 %5, 0
  br i1 %6, label %7, label %10

7:                                                ; preds = %3
  %8 = load double, ptr %0, align 8, !tbaa !0
  %9 = zext i32 %5 to i64
  br label %14

10:                                               ; preds = %14, %3
  %11 = icmp sgt i32 %5, 0
  br i1 %11, label %12, label %19

12:                                               ; preds = %10
  %13 = zext i32 %5 to i64
  br label %26

14:                                               ; preds = %7, %14
  %15 = phi i64 [ 0, %7 ], [ %17, %14 ]
  %16 = getelementptr inbounds [4 x double], ptr %1, i64 0, i64 %15
  store double %8, ptr %16, align 8, !tbaa !0
  %17 = add nuw nsw i64 %15, 1
  %18 = icmp eq i64 %17, %9
  br i1 %18, label %10, label %14

19:                                               ; preds = %26, %10
  %20 = phi double [ 0.000000e+00, %10 ], [ %31, %26 ]
  %21 = shl nsw i32 %5, 3
  %22 = sext i32 %21 to i64
  tail call void @llvm.memset.p0.i64(ptr align 8 %1, i8 0, i64 %22, i1 false)
  %23 = icmp sgt i32 %5, 0
  br i1 %23, label %24, label %34

24:                                               ; preds = %19
  %25 = zext i32 %5 to i64
  br label %39

26:                                               ; preds = %12, %26
  %27 = phi i64 [ 0, %12 ], [ %32, %26 ]
  %28 = phi double [ 0.000000e+00, %12 ], [ %31, %26 ]
  %29 = getelementptr inbounds [4 x double], ptr %1, i64 0, i64 %27
  %30 = load double, ptr %29, align 8, !tbaa !0
  %31 = fadd double %28, %30
  %32 = add nuw nsw i64 %27, 1
  %33 = icmp eq i64 %32, %13
  br i1 %33, label %19, label %26

34:                                               ; preds = %39, %19
  %35 = phi double [ %20, %19 ], [ %44, %39 ]
  %36 = load ptr, ptr %4, align 8, !tbaa !10
  %37 = load double, ptr %36, align 8, !tbaa !0
  %38 = fmul double %35, %37
  store double %38, ptr %2, align 8, !tbaa !0
  ret void

39:                                               ; preds = %24, %39
  %40 = phi i64 [ 0, %24 ], [ %45, %39 ]
  %41 = phi double [ %20, %24 ], [ %44, %39 ]
  %42 = getelementptr inbounds [4 x double], ptr %1, i64 0, i64 %40
  %43 = load double, ptr %42, align 8, !tbaa !0
  %44 = fadd double %41, %43
  %45 = add nuw nsw i64 %40, 1
  %46 = icmp eq i64 %45, %25
  br i1 %46, label %34, label %39
}

define internal void @large(ptr noalias noundef %0, ptr noalias nocapture noundef %1, ptr noalias nocapture noundef writeonly %2) #4 {
  %4 = load double, ptr %0, align 8, !tbaa !0
  br label %5

5:                                                ; preds = %3, %5
  %6 = phi i64 [ 0, %3 ], [ %8, %5 ]
  %7 = getelementptr inbounds [100 x double], ptr %1, i64 0, i64 %6
  store double %4, ptr %7, align 8, !tbaa !0
  %8 = add nuw nsw i64 %6, 1
  %9 = icmp eq i64 %8, 100
  br i1 %9, label %12, label %5

10:                                               ; preds = %12
  tail call void @llvm.memset.p0.i64(ptr noundef nonnull align 8 dereferenceable(808) %1, i8 0, i64 808, i1 false)
  %11 = getelementptr inbounds %struct.L, ptr %1, i64 0, i32 1
  store ptr %0, ptr %11, align 8, !tbaa !12
  br label %23

12:                                               ; preds = %5, %12
  %13 = phi i64 [ %18, %12 ], [ 0, %5 ]
  %14 = phi double [ %17, %12 ], [ 0.000000e+00, %5 ]
  %15 = getelementptr inbounds [100 x double], ptr %1, i64 0, i64 %13
  %16 = load double, ptr %15, align 8, !tbaa !0
  %17 = fadd double %14, %16
  %18 = add nuw nsw i64 %13, 1
  %19 = icmp eq i64 %18, 100
  br i1 %19, label %10, label %12

20:                                               ; preds = %23
  %21 = load double, ptr %0, align 8, !tbaa !0
  %22 = fmul double %28, %21
  store double %22, ptr %2, align 8, !tbaa !0
  ret void

23:                                               ; preds = %10, %23
  %24 = phi i64 [ 0, %10 ], [ %29, %23 ]
  %25 = phi double [ %17, %10 ], [ %28, %23 ]
  %26 = getelementptr inbounds [100 x double], ptr %1, i64 0, i64 %24
  %27 = load double, ptr %26, align 8, !tbaa !0
  %28 = fadd double %25, %27
  %29 = add nuw nsw i64 %24, 1
  %30 = icmp eq i64 %29, 100
  br i1 %30, label %20, label %23
}

define internal void @down(ptr noalias nocapture noundef readonly %0, ptr noalias nocapture noundef %1, ptr noalias nocapture noundef writeonly %2) #6 {
  %4 = load double, ptr %0, align 8, !tbaa !0
  br label %5

5:                                                ; preds = %3, %5
  %6 = phi i64 [ 3, %3 ], [ %11, %5 ]
  %7 = add nuw nsw i64 %6, 1
  %8 = sitofp i64 %7 to double
  %9 = fmul double %4, %8
  %10 = getelementptr inbounds double, ptr %1, i64 %6
  store double %9, ptr %10, align 8, !tbaa !0
  %11 = add nsw i64 %6, -1
  %12 = icmp eq i64 %6, 0
  br i1 %12, label %14, label %5

13:                                               ; preds = %14
  tail call void @llvm.memset.p0.i64(ptr noundef nonnull align 8 dereferenceable(32) %1, i8 0, i64 32, i1 false)
  br label %23

14:                                               ; preds = %5, %14
  %15 = phi i64 [ %20, %14 ], [ 3, %5 ]
  %16 = phi double [ %19, %14 ], [ 0.000000e+00, %5 ]
  %17 = getelementptr inbounds double, ptr %1, i64 %15
  %18 = load double, ptr %17, align 8, !tbaa !0
  %19 = fadd double %16, %18
  %20 = add nsw i64 %15, -1
  %21 = icmp eq i64 %15, 0
  br i1 %21, label %13, label %14

22:                                               ; preds = %23
  store double %28, ptr %2, align 8, !tbaa !0
  ret void

23:                                               ; preds = %13, %23
  %24 = phi i64 [ 3, %13 ], [ %29, %23 ]
  %25 = phi double [ %19, %13 ], [ %28, %23 ]
  %26 = getelementptr inbounds double, ptr %1, i64 %24
  %27 = load double, ptr %26, align 8, !tbaa !0
  %28 = fadd double %25, %27
  %29 = add nsw i64 %24, -1
  %30 = icmp eq i64 %24, 0
  br i1 %30, label %22, label %23
}

define internal void @skipped(ptr noalias noundef %0, ptr noalias nocapture noundef %1, ptr noalias nocapture noundef writeonly %2) #4 {
  tail call void @llvm.memset.p0.i64(ptr noundef nonnull align 8 dereferenceable(40) %1, i8 0, i64 40, i1 false)
  %4 = load double, ptr %0, align 8, !tbaa !0
  br label %8

5:                                                ; preds = %15
  %6 = getelementptr inbounds %struct.F, ptr %1, i64 0, i32 1
  store ptr %0, ptr %6, align 8, !tbaa !10
  %7 = fmul double %18, 0.000000e+00
  br label %24

8:                                                ; preds = %3, %15
  %9 = phi i64 [ 0, %3 ], [ %19, %15 ]
  %10 = phi double [ 0.000000e+00, %3 ], [ %18, %15 ]
  %11 = icmp ult i64 %9, 4
  br i1 %11, label %12, label %15

12:                                               ; preds = %8
  %13 = load double, ptr %0, align 8, !tbaa !0
  %14 = getelementptr inbounds [4 x double], ptr %1, i64 0, i64 %9
  store double %13, ptr %14, align 8, !tbaa !0
  br label %15

15:                                               ; preds = %12, %8
  %16 = trunc i64 %9 to i32
  %17 = sitofp i32 %16 to double
  %18 = tail call double @llvm.fmuladd.f64(double %17, double %4, double %10)
  %19 = add nuw nsw i64 %9, 1
  %20 = icmp eq i64 %19, 100
  br i1 %20, label %5, label %8

21:                                               ; preds = %24
  %22 = load double, ptr %0, align 8, !tbaa !0
  %23 = fmul double %29, %22
  store double %23, ptr %2, align 8, !tbaa !0
  ret void

24:                                               ; preds = %5, %24
  %25 = phi i64 [ 0, %5 ], [ %30, %24 ]
  %26 = phi double [ %7, %5 ], [ %29, %24 ]
  %27 = getelementptr inbounds [4 x double], ptr %1, i64 0, i64 %25
  %28 = load double, ptr %27, align 8, !tbaa !0
  %29 = fadd double %26, %28
  %30 = add nuw nsw i64 %25, 1
  %31 = icmp eq i64 %30, 4
  br i1 %31, label %21, label %24
}

define internal void @skipped_flat(ptr noalias noundef %0, ptr noalias nocapture noundef %1, ptr noalias nocapture noundef writeonly %2) #4 {
  %4 = load i32, ptr @one, align 4, !tbaa !4
  %5 = sext i32 %4 to i64
  %6 = mul nsw i64 %5, 40
  tail call void @llvm.memset.p0.i64(ptr align 8 %1, i8 0, i64 %6, i1 false)
  %7 = load i32, ptr @n, align 4, !tbaa !4
  %8 = sext i32 %7 to i64
  br label %13

9:                                                ; preds = %19
  %10 = load i32, ptr @place, align 16, !tbaa !4
  %11 = sext i32 %10 to i64
  %12 = getelementptr inbounds %struct.F, ptr %1, i64 %11, i32 1
  store ptr %0, ptr %12, align 8, !tbaa !10
  br label %23

13:                                               ; preds = %3, %19
  %14 = phi i64 [ 0, %3 ], [ %20, %19 ]
  %15 = icmp slt i64 %14, %8
  br i1 %15, label %16, label %19

16:                                               ; preds = %13
  %17 = load double, ptr %0, align 8, !tbaa !0
  %18 = getelementptr inbounds double, ptr %1, i64 %14
  store double %17, ptr %18, align 8, !tbaa !0
  br label %19

19:                                               ; preds = %16, %13
  %20 = add nuw nsw i64 %14, 1
  %21 = icmp eq i64 %20, 100
  br i1 %21, label %9, label %13

22:                                               ; preds = %23
  store double %28, ptr %2, align 8, !tbaa !0
  ret void

23:                                               ; preds = %9, %23
  %24 = phi i64 [ 0, %9 ], [ %29, %23 ]
  %25 = phi double [ 0.000000e+00, %9 ], [ %28, %23 ]
  %26 = getelementptr inbounds [4 x double], ptr %1, i64 0, i64 %24
  %27 = load double, ptr %26, align 8, !tbaa !0
  %28 = fadd double %25, %27
  %29 = add nuw nsw i64 %24, 1
  %30 = icmp eq i64 %29, 4
  br i1 %30, label %22, label %23
}

define internal void @left(ptr noalias noundef %0, ptr noalias nocapture noundef %1, ptr noalias nocapture noundef writeonly %2) #4 {
  tail call void @llvm.memset.p0.i64(ptr noundef nonnull align 8 dereferenceable(40) %1, i8 0, i64 40, i1 false)
  %4 = load double, ptr %0, align 8, !tbaa !0
  br label %7

5:                                                ; preds = %7
  %6 = getelementptr inbounds %struct.F, ptr %1, i64 0, i32 1
  store ptr %0, ptr %6, align 8, !tbaa !10
  br label %15

7:                                                ; preds = %3, %7
  %8 = phi i64 [ 0, %3 ], [ %10, %7 ]
  %9 = getelementptr inbounds [4 x double], ptr %1, i64 0, i64 %8
  store double %4, ptr %9, align 8, !tbaa !0
  %10 = add nuw nsw i64 %8, 1
  %11 = icmp eq i64 %10, 4
  br i1 %11, label %5, label %7

12:                                               ; preds = %15
  %13 = load double, ptr %0, align 8, !tbaa !0
  %14 = fmul double %20, %13
  store double %14, ptr %2, align 8, !tbaa !0
  ret void

15:                                               ; preds = %5, %15
  %16 = phi i64 [ 0, %5 ], [ %21, %15 ]
  %17 = phi double [ 0.000000e+00, %5 ], [ %20, %15 ]
  %18 = getelementptr inbounds [4 x double], ptr %1, i64 0, i64 %16
  %19 = load double, ptr %18, align 8, !tbaa !0
  %20 = fadd double %17, %19
  %21 = add nuw nsw i64 %16, 1
  %22 = icmp eq i64 %21, 4
  br i1 %22, label %12, label %15
}

define internal void @given_length(ptr noalias noundef %0, ptr noalias nocapture noundef %1, ptr noalias nocapture noundef writeonly %2) #4 {
  %4 = load i32, ptr @one, align 4, !tbaa !4
  %5 = sext i32 %4 to i64
  %6 = mul nsw i64 %5, 808
  %7 = load i32, ptr @n, align 4, !tbaa !4
  %8 = sext i32 %7 to i64
  tail call fastcc void @clear_bytes(ptr noundef %1, i64 noundef %6, i64 noundef %8, ptr noundef %0)
  %9 = getelementptr inbounds %struct.L, ptr %1, i64 0, i32 1
  store ptr %0, ptr %9, align 8, !tbaa !12
  br label %11

10:                                               ; preds = %11
  store double %16, ptr %2, align 8, !tbaa !0
  ret void

11:                                               ; preds = %3, %11
  %12 = phi i64 [ 0, %3 ], [ %17, %11 ]
  %13 = phi double [ 0.000000e+00, %3 ], [ %16, %11 ]
  %14 = getelementptr inbounds [100 x double], ptr %1, i64 0, i64 %12
  %15 = load double, ptr %14, align 8, !tbaa !0
  %16 = fadd double %13, %15
  %17 = add nuw nsw i64 %12, 1
  %18 = icmp eq i64 %17, 4
  br i1 %18, label %10, label %11
}

define internal void @open_end(ptr noalias noundef %0, ptr noalias nocapture noundef %1, ptr noalias nocapture noundef writeonly %2) #4 {
  tail call fastcc void @clear_flat(ptr noundef %1, ptr noundef %0)
  %4 = load i32, ptr @place, align 16, !tbaa !4
  %5 = sext i32 %4 to i64
  %6 = getelementptr inbounds %struct.F, ptr %1, i64 %5, i32 1
  store ptr %0, ptr %6, align 8, !tbaa !10
  br label %8

7:                                                ; preds = %8
  store double %13, ptr %2, align 8, !tbaa !0
  ret void

8:                                                ; preds = %3, %8
  %9 = phi i64 [ 0, %3 ], [ %14, %8 ]
  %10 = phi double [ 0.000000e+00, %3 ], [ %13, %8 ]
  %11 = getelementptr inbounds [4 x double], ptr %1, i64 0, i64 %9
  %12 = load double, ptr %11, align 8, !tbaa !0
  %13 = fadd double %10, %12
  %14 = add nuw nsw i64 %9, 1
  %15 = icmp eq i64 %14, 4
  br i1 %15, label %7, label %8
}

define internal void @either(ptr noalias noundef %0, ptr noalias nocapture noundef %1, ptr noalias nocapture noundef writeonly %2) #4 {
  tail call void @llvm.memset.p0.i64(ptr noundef nonnull align 8 dereferenceable(808) %1, i8 0, i64 808, i1 false)
  %4 = load i32, ptr @n, align 4, !tbaa !4
  %5 = icmp slt i32 %4, 0
  br i1 %5, label %6, label %9

6:                                                ; preds = %3
  %7 = load double, ptr %0, align 8, !tbaa !0
  %8 = getelementptr inbounds %struct.O, ptr %1, i64 0, i32 1
  store double %7, ptr %8, align 8, !tbaa !14
  br label %11

9:                                                ; preds = %3
  %10 = getelementptr inbounds %struct.O, ptr %1, i64 0, i32 1
  store ptr %0, ptr %10, align 8, !tbaa !14
  br label %11

11:                                               ; preds = %9, %6
  %12 = load double, ptr %0, align 8, !tbaa !0
  br label %13

13:                                               ; preds = %11, %13
  %14 = phi i64 [ 0, %11 ], [ %16, %13 ]
  %15 = getelementptr inbounds [100 x double], ptr %1, i64 0, i64 %14
  store double %12, ptr %15, align 8, !tbaa !0
  %16 = add nuw nsw i64 %14, 1
  %17 = icmp eq i64 %16, 4
  br i1 %17, label %19, label %13

18:                                               ; preds = %19
  store double %24, ptr %2, align 8, !tbaa !0
  ret void

19:                                               ; preds = %13, %19
  %20 = phi i64 [ %25, %19 ], [ 0, %13 ]
  %21 = phi double [ %24, %19 ], [ 0.000000e+00, %13 ]
  %22 = getelementptr inbounds [100 x double], ptr %1, i64 0, i64 %20
  %23 = load double, ptr %22, align 8, !tbaa !0
  %24 = fadd double %21, %23
  %25 = add nuw nsw i64 %20, 1
  %26 = icmp eq i64 %25, 4
  br i1 %26, label %18, label %19
}

define internal void @filled(ptr noalias noundef %0, ptr noalias nocapture noundef %1, ptr noalias nocapture noundef writeonly %2) #4 {
  tail call void @llvm.memset.p0.i64(ptr noundef nonnull align 8 dereferenceable(40) %1, i8 0, i64 40, i1 false)
  tail call fastcc void @fill_some(ptr noundef %1, ptr noundef %0)
  %4 = load i32, ptr @place, align 16, !tbaa !4
  %5 = sext i32 %4 to i64
  %6 = getelementptr inbounds %struct.F, ptr %1, i64 %5, i32 1
  store ptr %0, ptr %6, align 8, !tbaa !10
  br label %8

7:                                                ; preds = %8
  store double %13, ptr %2, align 8, !tbaa !0
  ret void

8:                                                ; preds = %3, %8
  %9 = phi i64 [ 0, %3 ], [ %14, %8 ]
  %10 = phi double [ 0.000000e+00, %3 ], [ %13, %8 ]
  %11 = getelementptr inbounds [4 x double], ptr %1, i64 0, i64 %9
  %12 = load double, ptr %11, align 8, !tbaa !0
  %13 = fadd double %10, %12
  %14 = add nuw nsw i64 %9, 1
  %15 = icmp eq i64 %14, 4
  br i1 %15, label %7, label %8
}

define internal void @at_end(ptr noalias noundef %0, ptr noalias nocapture noundef %1, ptr noalias nocapture noundef writeonly %2) #4 {
  %4 = load i32, ptr @n, align 4, !tbaa !4
  %5 = sext i32 %4 to i64
  tail call fastcc void @clear_end(ptr noundef %1, i64 noundef %5, ptr noundef %0)
  %6 = getelementptr inbounds %struct.F, ptr %1, i64 0, i32 1
  store ptr %0, ptr %6, align 8, !tbaa !10
  br label %8

7:                                                ; preds = %8
  store double %13, ptr %2, align 8, !tbaa !0
  ret void

8:                                                ; preds = %3, %8
  %9 = phi i64 [ 0, %3 ], [ %14, %8 ]
  %10 = phi double [ 0.000000e+00, %3 ], [ %13, %8 ]
  %11 = getelementptr inbounds [4 x double], ptr %1, i64 0, i64 %9
  %12 = load double, ptr %11, align 8, !tbaa !0
  %13 = fadd double %10, %12
  %14 = add nuw nsw i64 %9, 1
  %15 = icmp eq i64 %14, 4
  br i1 %15, label %7, label %8
}

define internal void @put_behind(ptr noalias noundef %0, ptr noalias nocapture noundef %1, ptr noalias nocapture noundef writeonly %2) #4 {
  %4 = alloca [2 x ptr], align 16
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %4)
  store ptr %0, ptr %4, align 16, !tbaa !15
  %5 = getelementptr inbounds i8, ptr %4, i64 8
  store ptr %0, ptr %5, align 8, !tbaa !15
  %6 = load i32, ptr @n, align 4, !tbaa !4
  %7 = load i32, ptr @one, align 4, !tbaa !4
  %8 = add nsw i32 %7, %6
  %9 = shl nsw i32 %8, 3
  %10 = sext i32 %9 to i64
  tail call void @llvm.memset.p0.i64(ptr align 8 %1, i8 0, i64 %10, i1 false)
  %11 = icmp sgt i32 %6, 0
  br i1 %11, label %12, label %15

12:                                               ; preds = %3
  %13 = load double, ptr %0, align 8, !tbaa !0
  %14 = zext i32 %6 to i64
  br label %20

15:                                               ; preds = %20, %3
  %16 = sext i32 %6 to i64
  %17 = getelementptr inbounds double, ptr %1, i64 %16
  %18 = shl nsw i32 %7, 3
  %19 = sext i32 %18 to i64
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %17, ptr nonnull align 16 %4, i64 %19, i1 false)
  br label %26

20:                                               ; preds = %12, %20
  %21 = phi i64 [ 0, %12 ], [ %23, %20 ]
  %22 = getelementptr inbounds [4 x double], ptr %1, i64 0, i64 %21
  store double %13, ptr %22, align 8, !tbaa !0
  %23 = add nuw nsw i64 %21, 1
  %24 = icmp eq i64 %23, %14
  br i1 %24, label %15, label %20

25:                                               ; preds = %26
  store double %31, ptr %2, align 8, !tbaa !0
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %4)
  ret void

26:                                               ; preds = %15, %26
  %27 = phi i64 [ 0, %15 ], [ %32, %26 ]
  %28 = phi double [ 0.000000e+00, %15 ], [ %31, %26 ]
  %29 = getelementptr inbounds [4 x double], ptr %1, i64 0, i64 %27
  %30 = load double, ptr %29, align 8, !tbaa !0
  %31 = fadd double %28, %30
  %32 = add nuw nsw i64 %27, 1
  %33 = icmp eq i64 %32, 4
  br i1 %33, label %25, label %26
}

define internal void @tagged(ptr noalias noundef %0, ptr noalias nocapture noundef %1, ptr noalias nocapture noundef writeonly %2) #4 {
  %4 = load i32, ptr @one, align 4, !tbaa !4
  %5 = icmp sgt i32 %4, 0
  br i1 %5, label %6, label %10

6:                                                ; preds = %3
  %7 = shl i32 %4, 1
  %8 = tail call i32 @llvm.smax.i32(i32 %7, i32 1)
  %9 = zext i32 %8 to i64
  br label %20

10:                                               ; preds = %20, %3
  %11 = load i32, ptr @place, align 16, !tbaa !4
  %12 = sext i32 %11 to i64
  %13 = getelementptr inbounds %struct.K, ptr %1, i64 %12, i32 1
  store ptr %0, ptr %13, align 8, !tbaa !14
  %14 = load i32, ptr getelementptr inbounds ([4 x i32], ptr @place, i64 0, i64 1), align 4, !tbaa !4
  %15 = sext i32 %14 to i64
  %16 = getelementptr inbounds %struct.K, ptr %1, i64 %15, i32 1
  %17 = load double, ptr %16, align 8, !tbaa !14
  %18 = load double, ptr %0, align 8, !tbaa !0
  %19 = fmul double %17, %18
  store double %19, ptr %2, align 8, !tbaa !0
  ret void

20:                                               ; preds = %6, %20
  %21 = phi i64 [ 0, %6 ], [ %27, %20 ]
  %22 = getelementptr inbounds [4 x i32], ptr @place, i64 0, i64 %21
  %23 = load i32, ptr %22, align 4, !tbaa !4
  %24 = sext i32 %23 to i64
  %25 = getelementptr inbounds %struct.K, ptr %1, i64 %24
  %26 = sub nsw i64 1, %21
  tail call fastcc void @fill_kind(ptr noundef %25, ptr noundef %0, i64 noundef %26)
  %27 = add nuw nsw i64 %21, 1
  %28 = icmp eq i64 %27, %9
  br i1 %28, label %10, label %20
}

define internal void @in_turn(ptr noalias noundef %0, ptr noalias nocapture noundef %1, ptr noalias nocapture noundef writeonly %2) #4 {
  %4 = load i32, ptr @n, align 4, !tbaa !4
  %5 = shl nsw i32 %4, 4
  %6 = sext i32 %5 to i64
  tail call void @llvm.memset.p0.i64(ptr align 8 %1, i8 0, i64 %6, i1 false)
  %7 = load i32, ptr @one, align 4, !tbaa !4
  %8 = shl i32 %7, 1
  %9 = icmp sgt i32 %7, 0
  br i1 %9, label %10, label %14

10:                                               ; preds = %3
  %11 = load double, ptr %0, align 8, !tbaa !0
  %12 = tail call i32 @llvm.smax.i32(i32 %8, i32 1)
  %13 = zext i32 %12 to i64
  br label %22

14:                                               ; preds = %22, %3
  %15 = load i32, ptr getelementptr inbounds ([4 x i32], ptr @place, i64 0, i64 3), align 4, !tbaa !4
  %16 = sext i32 %15 to i64
  %17 = getelementptr inbounds %struct.Q, ptr %1, i64 %16
  tail call fastcc void @put_two(ptr noundef %17, ptr noundef %0)
  %18 = icmp sgt i32 %7, 0
  br i1 %18, label %19, label %28

19:                                               ; preds = %14
  %20 = tail call i32 @llvm.smax.i32(i32 %8, i32 1)
  %21 = zext i32 %20 to i64
  br label %30

22:                                               ; preds = %10, %22
  %23 = phi i64 [ 0, %10 ], [ %26, %22 ]
  %24 = getelementptr inbounds %struct.Q, ptr %1, i64 %23
  store double %11, ptr %24, align 8, !tbaa !14
  %25 = getelementptr inbounds %struct.anon, ptr %24, i64 0, i32 1
  store double %11, ptr %25, align 8, !tbaa !14
  %26 = add nuw nsw i64 %23, 1
  %27 = icmp eq i64 %26, %13
  br i1 %27, label %14, label %22

28:                                               ; preds = %30, %14
  %29 = phi double [ 0.000000e+00, %14 ], [ %38, %30 ]
  store double %29, ptr %2, align 8, !tbaa !0
  ret void

30:                                               ; preds = %19, %30
  %31 = phi i64 [ 0, %19 ], [ %39, %30 ]
  %32 = phi double [ 0.000000e+00, %19 ], [ %38, %30 ]
  %33 = getelementptr inbounds %struct.Q, ptr %1, i64 %31
  %34 = load double, ptr %33, align 8, !tbaa !14
  %35 = getelementptr inbounds %struct.anon, ptr %33, i64 0, i32 1
  %36 = load double, ptr %35, align 8, !tbaa !14
  %37 = fadd double %34, %36
  %38 = fadd double %32, %37
  %39 = add nuw nsw i64 %31, 1
  %40 = icmp eq i64 %39, %21
  br i1 %40, label %28, label %30
}

define internal void @copied_away(ptr noalias noundef %0, ptr noalias nocapture noundef %1, ptr noalias nocapture noundef writeonly %2) #0 {
  %4 = tail call dereferenceable_or_null(32) ptr @malloc(i64 noundef 32) #20
  %5 = load i32, ptr @n, align 4, !tbaa !4
  %6 = shl nsw i32 %5, 3
  %7 = sext i32 %6 to i64
  tail call void @llvm.memset.p0.i64(ptr align 8 %1, i8 0, i64 %7, i1 false)
  %8 = icmp slt i32 %5, 0
  br i1 %8, label %9, label %14

9:                                                ; preds = %14, %3
  tail call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 8 dereferenceable(32) %4, ptr noundef nonnull align 8 dereferenceable(32) %1, i64 32, i1 false)
  %10 = icmp sgt i32 %5, 0
  br i1 %10, label %11, label %26

11:                                               ; preds = %9
  %12 = load double, ptr %0, align 8, !tbaa !0
  %13 = zext i32 %5 to i64
  br label %30

14:                                               ; preds = %3, %14
  %15 = phi i32 [ %24, %14 ], [ 0, %3 ]
  %16 = and i32 %15, 3
  %17 = zext i32 %16 to i64
  %18 = getelementptr inbounds [4 x i32], ptr @place, i64 0, i64 %17
  %19 = load i32, ptr %18, align 4, !tbaa !4
  %20 = and i32 %15, 4
  %21 = add nsw i32 %19, %20
  %22 = sext i32 %21 to i64
  %23 = getelementptr inbounds %struct.V, ptr %1, i64 %22
  tail call fastcc void @put_one(ptr noundef %23, ptr noundef %0)
  %24 = add nuw i32 %15, 1
  %25 = icmp eq i32 %15, %5
  br i1 %25, label %9, label %14

26:                                               ; preds = %30, %9
  %27 = icmp sgt i32 %5, 0
  br i1 %27, label %28, label %35

28:                                               ; preds = %26
  %29 = zext i32 %5 to i64
  br label %46

30:                                               ; preds = %11, %30
  %31 = phi i64 [ 0, %11 ], [ %33, %30 ]
  %32 = getelementptr inbounds %struct.V, ptr %1, i64 %31
  store double %12, ptr %32, align 8, !tbaa !14
  %33 = add nuw nsw i64 %31, 1
  %34 = icmp eq i64 %33, %13
  br i1 %34, label %26, label %30

35:                                               ; preds = %46, %26
  %36 = phi double [ 0.000000e+00, %26 ], [ %51, %46 ]
  %37 = load i32, ptr @place, align 16, !tbaa !4
  %38 = sext i32 %37 to i64
  %39 = getelementptr inbounds %struct.V, ptr %4, i64 %38
  %40 = load i32, ptr getelementptr inbounds ([4 x i32], ptr @place, i64 0, i64 3), align 4, !tbaa !4
  %41 = add nsw i32 %40, 1
  %42 = sext i32 %41 to i64
  %43 = getelementptr inbounds %struct.V, ptr %4, i64 %42
  %44 = tail call fastcc double @sum_all(ptr noundef %39, ptr noundef %43)
  %45 = fadd double %36, %44
  tail call void @free(ptr noundef %4)
  store double %45, ptr %2, align 8, !tbaa !0
  ret void

46:                                               ; preds = %28, %46
  %47 = phi i64 [ 0, %28 ], [ %52, %46 ]
  %48 = phi double [ 0.000000e+00, %28 ], [ %51, %46 ]
  %49 = getelementptr inbounds %struct.V, ptr %1, i64 %47
  %50 = load double, ptr %49, align 8, !tbaa !14
  %51 = fadd double %48, %50
  %52 = add nuw nsw i64 %47, 1
  %53 = icmp eq i64 %52, %29
  br i1 %53, label %35, label %46
}

define internal void @before_loop(ptr noalias noundef %0, ptr noalias nocapture noundef %1, ptr noalias nocapture noundef writeonly %2) #0 {
  %4 = load i64, ptr @long_n, align 8, !tbaa !16
  %5 = tail call dereferenceable_or_null(32) ptr @malloc(i64 noundef 32) #20
  %6 = icmp sgt i64 %4, 0
  br i1 %6, label %7, label %30

7:                                                ; preds = %3
  %8 = shl nsw i64 %4, 3
  tail call void @llvm.memset.p0.i64(ptr align 8 %1, i8 0, i64 %8, i1 false)
  %9 = load i32, ptr @place, align 16, !tbaa !4
  %10 = sext i32 %9 to i64
  %11 = getelementptr inbounds %struct.V, ptr %1, i64 %10
  tail call fastcc void @put_one(ptr noundef %11, ptr noundef %0)
  %12 = load i32, ptr getelementptr inbounds ([4 x i32], ptr @place, i64 0, i64 1), align 4, !tbaa !4
  %13 = sext i32 %12 to i64
  %14 = getelementptr inbounds %struct.V, ptr %1, i64 %13
  tail call fastcc void @put_one(ptr noundef %14, ptr noundef %0)
  %15 = load i32, ptr getelementptr inbounds ([4 x i32], ptr @place, i64 0, i64 2), align 8, !tbaa !4
  %16 = sext i32 %15 to i64
  %17 = getelementptr inbounds %struct.V, ptr %1, i64 %16
  tail call fastcc void @put_one(ptr noundef %17, ptr noundef %0)
  %18 = load i32, ptr getelementptr inbounds ([4 x i32], ptr @place, i64 0, i64 3), align 4, !tbaa !4
  %19 = sext i32 %18 to i64
  %20 = getelementptr inbounds %struct.V, ptr %1, i64 %19
  tail call fastcc void @put_one(ptr noundef %20, ptr noundef %0)
  %21 = add nsw i32 %9, 4
  %22 = sext i32 %21 to i64
  %23 = getelementptr inbounds %struct.V, ptr %1, i64 %22
  tail call fastcc void @put_one(ptr noundef %23, ptr noundef %0)
  tail call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 8 dereferenceable(32) %5, ptr noundef nonnull align 8 dereferenceable(32) %1, i64 32, i1 false)
  %24 = load double, ptr %0, align 8, !tbaa !0
  br label %25

25:                                               ; preds = %7, %25
  %26 = phi i64 [ 0, %7 ], [ %28, %25 ]
  %27 = getelementptr inbounds %struct.V, ptr %1, i64 %26
  store double %24, ptr %27, align 8, !tbaa !14
  %28 = add nuw nsw i64 %26, 1
  %29 = icmp eq i64 %28, %4
  br i1 %29, label %30, label %25

30:                                               ; preds = %25, %3
  %31 = icmp sgt i64 %4, 0
  br i1 %31, label %43, label %32

32:                                               ; preds = %43, %30
  %33 = phi double [ 0.000000e+00, %30 ], [ %48, %43 ]
  %34 = load i32, ptr @place, align 16, !tbaa !4
  %35 = sext i32 %34 to i64
  %36 = getelementptr inbounds %struct.V, ptr %5, i64 %35
  %37 = load i32, ptr getelementptr inbounds ([4 x i32], ptr @place, i64 0, i64 3), align 4, !tbaa !4
  %38 = add nsw i32 %37, 1
  %39 = sext i32 %38 to i64
  %40 = getelementptr inbounds %struct.V, ptr %5, i64 %39
  %41 = tail call fastcc double @sum_all(ptr noundef %36, ptr noundef %40)
  %42 = fadd double %33, %41
  tail call void @free(ptr noundef %5)
  store double %42, ptr %2, align 8, !tbaa !0
  ret void

43:                                               ; preds = %30, %43
  %44 = phi i64 [ %49, %43 ], [ 0, %30 ]
  %45 = phi double [ %48, %43 ], [ 0.000000e+00, %30 ]
  %46 = getelementptr inbounds %struct.V, ptr %1, i64 %44
  %47 = load double, ptr %46, align 8, !tbaa !14
  %48 = fadd double %45, %47
  %49 = add nuw nsw i64 %44, 1
  %50 = icmp eq i64 %49, %4
  br i1 %50, label %32, label %43
}

define internal void @as_numbers(ptr noalias noundef %0, ptr noalias nocapture noundef writeonly %1, ptr noalias nocapture noundef writeonly %2) #4 {
  %4 = alloca [4 x ptr], align 16
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %4) #19
  store ptr %0, ptr %4, align 16, !tbaa !15
  %5 = getelementptr inbounds ptr, ptr %4, i64 1
  store ptr %0, ptr %5, align 8, !tbaa !15
  %6 = getelementptr inbounds ptr, ptr %4, i64 2
  store ptr %0, ptr %6, align 16, !tbaa !15
  %7 = getelementptr inbounds ptr, ptr %4, i64 3
  store ptr %0, ptr %7, align 8, !tbaa !15
  %8 = load i32, ptr @n, align 4, !tbaa !4
  %9 = icmp sgt i32 %8, 0
  br i1 %9, label %10, label %12

10:                                               ; preds = %3
  %11 = zext i32 %8 to i64
  br label %20

12:                                               ; preds = %20, %3
  %13 = shl nsw i32 %8, 3
  %14 = sext i32 %13 to i64
  tail call void @llvm.memset.p0.i64(ptr align 8 %1, i8 0, i64 %14, i1 false)
  %15 = load i32, ptr @place, align 16, !tbaa !4
  %16 = sext i32 %15 to i64
  %17 = getelementptr inbounds %struct.V, ptr %1, i64 %16
  tail call fastcc void @put_one(ptr noundef %17, ptr noundef %0)
  %18 = load double, ptr %0, align 8, !tbaa !0
  %19 = fmul double %18, 2.000000e+00
  store double %19, ptr %2, align 8, !tbaa !0
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %4) #19
  ret void

20:                                               ; preds = %10, %20
  %21 = phi i64 [ 0, %10 ], [ %28, %20 ]
  %22 = getelementptr inbounds [4 x i32], ptr @place, i64 0, i64 %21
  %23 = load i32, ptr %22, align 4, !tbaa !4
  %24 = sext i32 %23 to i64
  %25 = getelementptr inbounds double, ptr %4, i64 %24
  %26 = load double, ptr %25, align 8, !tbaa !14
  %27 = getelementptr inbounds double, ptr %1, i64 %21
  store double %26, ptr %27, align 8, !tbaa !14
  %28 = add nuw nsw i64 %21, 1
  %29 = icmp eq i64 %28, %11
  br i1 %29, label %12, label %20
}

define internal void @behind(ptr noalias noundef %0, ptr noalias nocapture noundef %1, ptr noalias nocapture noundef writeonly %2) #4 {
  tail call fastcc void @clear_front(ptr noundef %1, ptr noundef %0)
  store ptr %0, ptr %1, align 8, !tbaa !18
  br label %7

4:                                                ; preds = %7
  %5 = load double, ptr %0, align 8, !tbaa !0
  %6 = fmul double %12, %5
  store double %6, ptr %2, align 8, !tbaa !0
  ret void

7:                                                ; preds = %3, %7
  %8 = phi i64 [ 0, %3 ], [ %13, %7 ]
  %9 = phi double [ 0.000000e+00, %3 ], [ %12, %7 ]
  %10 = getelementptr inbounds %struct.H, ptr %1, i64 0, i32 1, i64 %8
  %11 = load double, ptr %10, align 8, !tbaa !0
  %12 = fadd double %9, %11
  %13 = add nuw nsw i64 %8, 1
  %14 = icmp eq i64 %13, 4
  br i1 %14, label %4, label %7
}

define internal void @gaps(ptr noalias noundef %0, ptr noalias nocapture noundef %1, ptr noalias nocapture noundef writeonly %2) #4 {
  tail call void @llvm.memset.p0.i64(ptr noundef nonnull align 8 dereferenceable(64) %1, i8 0, i64 64, i1 false)
  %4 = load double, ptr %0, align 8, !tbaa !0
  br label %11

5:                                                ; preds = %11
  %6 = load i32, ptr @n, align 4, !tbaa !4
  %7 = icmp sgt i32 %6, 0
  br i1 %7, label %9, label %8

8:                                                ; preds = %16, %5
  br label %25

9:                                                ; preds = %5
  %10 = zext i32 %6 to i64
  br label %16

11:                                               ; preds = %3, %11
  %12 = phi i64 [ 0, %3 ], [ %14, %11 ]
  %13 = getelementptr inbounds %struct.A, ptr %1, i64 %12
  store double %4, ptr %13, align 8, !tbaa !6
  %14 = add nuw nsw i64 %12, 1
  %15 = icmp eq i64 %14, 4
  br i1 %15, label %5, label %11

16:                                               ; preds = %9, %16
  %17 = phi i64 [ 0, %9 ], [ %22, %16 ]
  %18 = getelementptr inbounds [4 x i32], ptr @place, i64 0, i64 %17
  %19 = load i32, ptr %18, align 4, !tbaa !4
  %20 = sext i32 %19 to i64
  %21 = getelementptr inbounds %struct.A, ptr %1, i64 %20, i32 1
  store ptr %0, ptr %21, align 8, !tbaa !9
  %22 = add nuw nsw i64 %17, 1
  %23 = icmp eq i64 %22, %10
  br i1 %23, label %8, label %16

24:                                               ; preds = %25
  store double %30, ptr %2, align 8, !tbaa !0
  ret void

25:                                               ; preds = %8, %25
  %26 = phi i64 [ %31, %25 ], [ 0, %8 ]
  %27 = phi double [ %30, %25 ], [ 0.000000e+00, %8 ]
  %28 = getelementptr inbounds %struct.A, ptr %1, i64 %26
  %29 = load double, ptr %28, align 8, !tbaa !6
  %30 = fadd double %27, %29
  %31 = add nuw nsw i64 %26, 1
  %32 = icmp eq i64 %31, 4
  br i1 %32, label %24, label %25
}

define internal void @copied(ptr noalias noundef %0, ptr noalias nocapture noundef %1, ptr noalias nocapture noundef writeonly %2) #4 {
  %4 = alloca [2 x %struct.A], align 16
  %5 = load i32, ptr @n, align 4, !tbaa !4
  %6 = shl nsw i32 %5, 4
  %7 = sext i32 %6 to i64
  tail call void @llvm.memset.p0.i64(ptr align 8 %1, i8 0, i64 %7, i1 false)
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %4) #19
  %8 = load double, ptr %0, align 8, !tbaa !0
  store double %8, ptr %4, align 16, !tbaa !6
  %9 = getelementptr inbounds %struct.A, ptr %4, i64 0, i32 1
  store ptr %0, ptr %9, align 8, !tbaa !9
  %10 = getelementptr inbounds %struct.A, ptr %4, i64 1
  store double %8, ptr %10, align 16, !tbaa !6
  %11 = getelementptr inbounds %struct.A, ptr %4, i64 1, i32 1
  store ptr %0, ptr %11, align 8, !tbaa !9
  %12 = icmp sgt i32 %5, 0
  br i1 %12, label %13, label %15

13:                                               ; preds = %3
  %14 = zext i32 %5 to i64
  br label %17

15:                                               ; preds = %17, %3
  %16 = load double, ptr %1, align 8, !tbaa !6
  store double %16, ptr %2, align 8, !tbaa !0
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %4) #19
  ret void

17:                                               ; preds = %13, %17
  %18 = phi i64 [ 0, %13 ], [ %26, %17 ]
  %19 = getelementptr inbounds [4 x i32], ptr @place, i64 0, i64 %18
  %20 = load i32, ptr %19, align 4, !tbaa !4
  %21 = sext i32 %20 to i64
  %22 = getelementptr inbounds %struct.A, ptr %1, i64 %21
  %23 = and i32 %20, 1
  %24 = zext i32 %23 to i64
  %25 = getelementptr inbounds [2 x %struct.A], ptr %4, i64 0, i64 %24
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 8 dereferenceable(16) %22, ptr noundef nonnull align 16 dereferenceable(16) %25, i64 16, i1 false)
  %26 = add nuw nsw i64 %18, 1
  %27 = icmp eq i64 %26, %14
  br i1 %27, label %15, label %17
}

define internal void @caller(ptr noalias noundef %0, ptr noalias nocapture noundef %1, ptr noalias nocapture noundef writeonly %2) #4 {
  tail call fastcc void @clear(ptr noundef %1, ptr noundef %0)
  %4 = load i32, ptr @n, align 4, !tbaa !4
  %5 = icmp sgt i32 %4, 0
  br i1 %5, label %6, label %8

6:                                                ; preds = %3
  %7 = zext i32 %4 to i64
  br label %10

8:                                                ; preds = %10, %3
  %9 = load double, ptr %1, align 8, !tbaa !6
  store double %9, ptr %2, align 8, !tbaa !0
  ret void

10:                                               ; preds = %6, %10
  %11 = phi i64 [ 0, %6 ], [ %16, %10 ]
  %12 = getelementptr inbounds [4 x i32], ptr @place, i64 0, i64 %11
  %13 = load i32, ptr %12, align 4, !tbaa !4
  %14 = sext i32 %13 to i64
  %15 = getelementptr inbounds %struct.A, ptr %1, i64 %14, i32 1
  store ptr %0, ptr %15, align 8, !tbaa !9
  %16 = add nuw nsw i64 %11, 1
  %17 = icmp eq i64 %16, %7
  br i1 %17, label %8, label %10
}

define internal void @caller_large(ptr noalias noundef %0, ptr noalias nocapture noundef %1, ptr noalias nocapture noundef writeonly %2) #6 {
  tail call fastcc void @clear_large(ptr noundef %1, ptr noundef %0)
  %4 = getelementptr inbounds %struct.L, ptr %1, i64 0, i32 1
  store ptr %0, ptr %4, align 8, !tbaa !12
  %5 = load double, ptr %0, align 8, !tbaa !0
  br label %6

6:                                                ; preds = %3, %6
  %7 = phi i64 [ 0, %3 ], [ %9, %6 ]
  %8 = getelementptr inbounds [100 x double], ptr %1, i64 0, i64 %7
  store double %5, ptr %8, align 8, !tbaa !0
  %9 = add nuw nsw i64 %7, 1
  %10 = icmp eq i64 %9, 100
  br i1 %10, label %12, label %6

11:                                               ; preds = %12
  store double %17, ptr %2, align 8, !tbaa !0
  ret void

12:                                               ; preds = %6, %12
  %13 = phi i64 [ %18, %12 ], [ 0, %6 ]
  %14 = phi double [ %17, %12 ], [ 0.000000e+00, %6 ]
  %15 = getelementptr inbounds [100 x double], ptr %1, i64 0, i64 %13
  %16 = load double, ptr %15, align 8, !tbaa !0
  %17 = fadd double %14, %16
  %18 = add nuw nsw i64 %13, 1
  %19 = icmp eq i64 %18, 100
  br i1 %19, label %11, label %12
}

define internal void @walked(ptr noalias noundef %0, ptr noalias nocapture noundef %1, ptr noalias nocapture noundef writeonly %2) #4 {
  tail call void @llvm.memset.p0.i64(ptr noundef nonnull align 8 dereferenceable(864) %1, i8 0, i64 864, i1 false)
  %4 = load i32, ptr @n, align 4, !tbaa !4
  %5 = icmp sgt i32 %4, 0
  br i1 %5, label %6, label %9

6:                                                ; preds = %3
  %7 = getelementptr inbounds %struct.W, ptr %1, i64 0, i32 1
  %8 = zext i32 %4 to i64
  br label %11

9:                                                ; preds = %11, %3
  %10 = load double, ptr %0, align 8, !tbaa !0
  br label %22

11:                                               ; preds = %6, %11
  %12 = phi i64 [ 0, %6 ], [ %20, %11 ]
  %13 = phi ptr [ %7, %6 ], [ %19, %11 ]
  store ptr %0, ptr %13, align 8, !tbaa !15
  %14 = getelementptr inbounds [4 x i32], ptr @place, i64 0, i64 %12
  %15 = load i32, ptr %14, align 4, !tbaa !4
  %16 = srem i32 %15, 2
  %17 = add nsw i32 %16, 1
  %18 = zext i32 %17 to i64
  %19 = getelementptr inbounds ptr, ptr %13, i64 %18
  %20 = add nuw nsw i64 %12, 1
  %21 = icmp eq i64 %20, %8
  br i1 %21, label %9, label %11

22:                                               ; preds = %9, %22
  %23 = phi i64 [ 0, %9 ], [ %25, %22 ]
  %24 = getelementptr inbounds [100 x double], ptr %1, i64 0, i64 %23
  store double %10, ptr %24, align 8, !tbaa !0
  %25 = add nuw nsw i64 %23, 1
  %26 = icmp eq i64 %25, 100
  br i1 %26, label %28, label %22

27:                                               ; preds = %28
  store double %33, ptr %2, align 8, !tbaa !0
  ret void

28:                                               ; preds = %22, %28
  %29 = phi i64 [ %34, %28 ], [ 0, %22 ]
  %30 = phi double [ %33, %28 ], [ 0.000000e+00, %22 ]
  %31 = getelementptr inbounds [100 x double], ptr %1, i64 0, i64 %29
  %32 = load double, ptr %31, align 8, !tbaa !0
  %33 = fadd double %30, %32
  %34 = add nuw nsw i64 %29, 1
  %35 = icmp eq i64 %34, 100
  br i1 %35, label %27, label %28
}

define internal void @counts(ptr noalias nocapture noundef readonly %0, ptr noalias nocapture noundef %1, ptr noalias nocapture noundef writeonly %2) #4 {
  %4 = load i32, ptr @n, align 4, !tbaa !4
  %5 = shl nsw i32 %4, 4
  %6 = sext i32 %5 to i64
  tail call void @llvm.memset.p0.i64(ptr align 8 %1, i8 0, i64 %6, i1 false)
  %7 = icmp sgt i32 %4, 0
  br i1 %7, label %8, label %11

8:                                                ; preds = %3
  %9 = load double, ptr %0, align 8, !tbaa !0
  %10 = zext i32 %4 to i64
  br label %15

11:                                               ; preds = %15, %3
  %12 = icmp sgt i32 %4, 0
  br i1 %12, label %13, label %22

13:                                               ; preds = %11
  %14 = zext i32 %4 to i64
  br label %24

15:                                               ; preds = %8, %15
  %16 = phi i64 [ 0, %8 ], [ %20, %15 ]
  %17 = getelementptr inbounds %struct.J, ptr %1, i64 %16
  store double %9, ptr %17, align 8, !tbaa !20
  %18 = add nuw nsw i64 %16, 7
  %19 = getelementptr inbounds %struct.J, ptr %1, i64 %16, i32 1
  store i64 %18, ptr %19, align 8, !tbaa !22
  %20 = add nuw nsw i64 %16, 1
  %21 = icmp eq i64 %20, %10
  br i1 %21, label %11, label %15

22:                                               ; preds = %24, %11
  %23 = phi double [ 0.000000e+00, %11 ], [ %32, %24 ]
  store double %23, ptr %2, align 8, !tbaa !0
  ret void

24:                                               ; preds = %13, %24
  %25 = phi i64 [ 0, %13 ], [ %33, %24 ]
  %26 = phi double [ 0.000000e+00, %13 ], [ %32, %24 ]
  %27 = getelementptr inbounds %struct.J, ptr %1, i64 %25
  %28 = load double, ptr %27, align 8, !tbaa !20
  %29 = getelementptr inbounds %struct.J, ptr %1, i64 %25, i32 1
  %30 = load i64, ptr %29, align 8, !tbaa !22
  %31 = sitofp i64 %30 to double
  %32 = tail call double @llvm.fmuladd.f64(double %28, double %31, double %26)
  %33 = add nuw nsw i64 %25, 1
  %34 = icmp eq i64 %33, %14
  br i1 %34, label %22, label %24
}

declare double @llvm.fmuladd.f64(double, double, double) #7

declare noalias noundef ptr @malloc(i64 noundef) #8

declare void @free(ptr allocptr nocapture noundef) #9

define internal fastcc void @clear_bytes(ptr noalias nocapture noundef writeonly %0, i64 noundef %1, i64 noundef %2, ptr noalias nocapture noundef readonly %3) unnamed_addr #10 {
  tail call void @llvm.memset.p0.i64(ptr align 8 %0, i8 0, i64 %1, i1 false)
  %5 = icmp sgt i64 %2, 0
  br i1 %5, label %6, label %8

6:                                                ; preds = %4
  %7 = load double, ptr %3, align 8, !tbaa !0
  br label %9

8:                                                ; preds = %9, %4
  ret void

9:                                                ; preds = %6, %9
  %10 = phi i64 [ 0, %6 ], [ %12, %9 ]
  %11 = getelementptr inbounds double, ptr %0, i64 %10
  store double %7, ptr %11, align 8, !tbaa !0
  %12 = add nuw nsw i64 %10, 1
  %13 = icmp eq i64 %12, %2
  br i1 %13, label %8, label %9
}

define internal fastcc void @clear_flat(ptr noalias nocapture noundef writeonly %0, ptr noalias nocapture noundef readonly %1) unnamed_addr #11 {
  %3 = load i32, ptr @one, align 4, !tbaa !4
  %4 = sext i32 %3 to i64
  %5 = mul nsw i64 %4, 40
  tail call void @llvm.memset.p0.i64(ptr align 8 %0, i8 0, i64 %5, i1 false)
  %6 = load i32, ptr @n, align 4, !tbaa !4
  %7 = icmp sgt i32 %6, 0
  br i1 %7, label %8, label %11

8:                                                ; preds = %2
  %9 = load double, ptr %1, align 8, !tbaa !0
  %10 = zext i32 %6 to i64
  br label %12

11:                                               ; preds = %12, %2
  ret void

12:                                               ; preds = %8, %12
  %13 = phi i64 [ 0, %8 ], [ %15, %12 ]
  %14 = getelementptr inbounds double, ptr %0, i64 %13
  store double %9, ptr %14, align 8, !tbaa !0
  %15 = add nuw nsw i64 %13, 1
  %16 = icmp eq i64 %15, %10
  br i1 %16, label %11, label %12
}

define internal fastcc void @fill_some(ptr noalias nocapture noundef writeonly %0, ptr noalias nocapture noundef readonly %1) unnamed_addr #12 {
  %3 = load i32, ptr @n, align 4, !tbaa !4
  %4 = load i32, ptr @last, align 4, !tbaa !4
  %5 = sext i32 %3 to i64
  br label %7

6:                                                ; preds = %16
  ret void

7:                                                ; preds = %2, %16
  %8 = phi i64 [ 0, %2 ], [ %18, %16 ]
  %9 = phi i32 [ %4, %2 ], [ %17, %16 ]
  %10 = icmp slt i64 %8, %5
  br i1 %10, label %11, label %14

11:                                               ; preds = %7
  %12 = load double, ptr %1, align 8, !tbaa !0
  %13 = getelementptr inbounds double, ptr %0, i64 %8
  store double %12, ptr %13, align 8, !tbaa !0
  br label %16

14:                                               ; preds = %7
  %15 = add nsw i32 %9, 1
  store i32 %15, ptr @last, align 4, !tbaa !4
  br label %16

16:                                               ; preds = %11, %14
  %17 = phi i32 [ %9, %11 ], [ %15, %14 ]
  %18 = add nuw nsw i64 %8, 1
  %19 = icmp eq i64 %18, 100
  br i1 %19, label %6, label %7
}

define internal fastcc void @clear_end(ptr noalias nocapture noundef writeonly %0, i64 noundef %1, ptr noalias nocapture noundef readonly %2) unnamed_addr #10 {
  %4 = shl nsw i64 %1, 3
  %5 = add nsw i64 %4, 8
  tail call void @llvm.memset.p0.i64(ptr align 8 %0, i8 0, i64 %5, i1 false)
  %6 = icmp sgt i64 %1, 0
  br i1 %6, label %7, label %9

7:                                                ; preds = %3
  %8 = load double, ptr %2, align 8, !tbaa !0
  br label %10

9:                                                ; preds = %10, %3
  ret void

10:                                               ; preds = %7, %10
  %11 = phi i64 [ 0, %7 ], [ %13, %10 ]
  %12 = getelementptr inbounds double, ptr %0, i64 %11
  store double %8, ptr %12, align 8, !tbaa !0
  %13 = add nuw nsw i64 %11, 1
  %14 = icmp eq i64 %13, %1
  br i1 %14, label %9, label %10
}

declare void @llvm.memcpy.p0.p0.i64(ptr noalias nocapture writeonly, ptr noalias nocapture readonly, i64, i1 immarg) #13

define internal fastcc void @fill_kind(ptr noalias nocapture noundef writeonly %0, ptr noalias nocapture noundef readonly %1, i64 noundef %2) unnamed_addr #14 {
  tail call void @llvm.memset.p0.i64(ptr noundef nonnull align 8 dereferenceable(16) %0, i8 0, i64 16, i1 false)
  store i64 %2, ptr %0, align 8, !tbaa !23
  %4 = icmp eq i64 %2, 0
  br i1 %4, label %5, label %8

5:                                                ; preds = %3
  %6 = load double, ptr %1, align 8, !tbaa !0
  %7 = getelementptr inbounds %struct.K, ptr %0, i64 0, i32 1
  store double %6, ptr %7, align 8, !tbaa !14
  br label %8

8:                                                ; preds = %5, %3
  ret void
}

define internal fastcc void @put_two(ptr noalias nocapture noundef writeonly %0, ptr noalias noundef %1) unnamed_addr #15 {
  store ptr %1, ptr %0, align 8, !tbaa !14
  %3 = getelementptr inbounds %struct.anon.2, ptr %0, i64 0, i32 1
  store ptr %1, ptr %3, align 8, !tbaa !14
  ret void
}

define internal fastcc void @put_one(ptr noalias nocapture noundef writeonly %0, ptr noundef %1) unnamed_addr #15 {
  store ptr %1, ptr %0, align 8, !tbaa !14
  ret void
}

define internal fastcc double @sum_all(ptr noundef readonly %0, ptr noundef readnone %1) unnamed_addr #16 {
  %3 = icmp eq ptr %0, %1
  br i1 %3, label %12, label %4

4:                                                ; preds = %2, %4
  %5 = phi double [ %9, %4 ], [ 0.000000e+00, %2 ]
  %6 = phi ptr [ %10, %4 ], [ %0, %2 ]
  %7 = load ptr, ptr %6, align 8, !tbaa !14
  %8 = load double, ptr %7, align 8, !tbaa !0
  %9 = fadd double %5, %8
  %10 = getelementptr inbounds %struct.V, ptr %6, i64 1
  %11 = icmp eq ptr %10, %1
  br i1 %11, label %12, label %4

12:                                               ; preds = %4, %2
  %13 = phi double [ 0.000000e+00, %2 ], [ %9, %4 ]
  ret double %13
}

define internal fastcc void @clear_front(ptr noalias nocapture noundef writeonly %0, ptr noalias nocapture noundef readonly %1) unnamed_addr #11 {
  %3 = getelementptr inbounds %struct.H, ptr %0, i64 0, i32 1
  %4 = load i32, ptr @one, align 4, !tbaa !4
  %5 = sext i32 %4 to i64
  %6 = mul nsw i64 %5, 40
  tail call void @llvm.memset.p0.i64(ptr align 8 %0, i8 0, i64 %6, i1 false)
  %7 = load i32, ptr @n, align 4, !tbaa !4
  %8 = icmp sgt i32 %7, 0
  br i1 %8, label %9, label %13

9:                                                ; preds = %2
  %10 = add nsw i32 %7, -1
  %11 = sext i32 %10 to i64
  %12 = load double, ptr %1, align 8, !tbaa !0
  br label %14

13:                                               ; preds = %14, %2
  ret void

14:                                               ; preds = %9, %14
  %15 = phi i64 [ %11, %9 ], [ %17, %14 ]
  %16 = getelementptr inbounds double, ptr %3, i64 %15
  store double %12, ptr %16, align 8, !tbaa !0
  %17 = add nsw i64 %15, -1
  %18 = icmp sgt i64 %15, 0
  br i1 %18, label %14, label %13
}

define internal fastcc void @clear(ptr noalias nocapture noundef writeonly %0, ptr nocapture noundef readonly %1) unnamed_addr #17 {
  %3 = load i32, ptr @n, align 4, !tbaa !4
  %4 = shl nsw i32 %3, 4
  %5 = sext i32 %4 to i64
  tail call void @llvm.memset.p0.i64(ptr align 8 %0, i8 0, i64 %5, i1 false)
  %6 = load double, ptr %1, align 8, !tbaa !0
  store double %6, ptr %0, align 8, !tbaa !6
  ret void
}

define internal fastcc void @clear_large(ptr noalias nocapture noundef writeonly %0, ptr nocapture noundef readonly %1) unnamed_addr #14 {
  tail call void @llvm.memset.p0.i64(ptr noundef nonnull align 8 dereferenceable(808) %0, i8 0, i64 808, i1 false)
  %3 = load double, ptr %1, align 8, !tbaa !0
  store double %3, ptr %0, align 8, !tbaa !0
  ret void
}

declare i32 @llvm.smax.i32(i32, i32) #18

; Written by hand: the block that frees the memory comes before the one that
; allocates it.
define internal void @order(ptr noalias %x, ptr noalias %o) {
entry:
  br label %start

done:
  %s2 = fadd double %s, %v
  call void @free(ptr %m)
  %k1 = add i64 %k, 1
  %e = icmp eq i64 %k1, 4
  br i1 %e, label %out, label %start

start:
  %k = phi i64 [ 1, %entry ], [ %k1, %done ]
  %s = phi double [ 0.0, %entry ], [ %s2, %done ]
  %m = call ptr @malloc(i64 8)
  %xv = load double, ptr %x, align 8
  %q = fmul double %xv, %xv
  store double %q, ptr %m, align 8
  %v = load double, ptr %m, align 8
  br label %done

out:
  store double %s2, ptr %o, align 8
  ret void
}

define i32 @main() {
  %x = alloca double, align 8
  %dx = alloca double, align 8
  %o = alloca double, align 8
  %do = alloca double, align 8
  store double 3.0, ptr %x, align 8
  store double 1.0, ptr %dx, align 8
  store double 0.0, ptr %o, align 8
  store double 0.0, ptr %do, align 8
  %d = load i32, ptr @enzyme_dup, align 4
  %t = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr @order, i32 %d, ptr %x, ptr %dx, i32 %d, ptr %o, ptr %do)
  call void (ptr, ...) @__enzyme_fwdsplit(ptr @order, i32 %d, ptr %x, ptr %dx, i32 %d, ptr %o, ptr %do, ptr %t)
  %r = load double, ptr %do, align 8
  %ok = fcmp oeq double %r, 18.0
  %rest = call i32 @programs()
  %c = select i1 %ok, i32 %rest, i32 30
  ret i32 %c
}

attributes #0 = { nounwind }
attributes #1 = { nofree nosync nounwind willreturn }
attributes #2 = { nofree nounwind willreturn }
attributes #3 = { nounwind }
attributes #4 = { nofree nosync nounwind }
attributes #5 = { nofree noinline norecurse nosync nounwind willreturn }
attributes #6 = { nofree nosync nounwind }
attributes #7 = { nofree nosync nounwind willreturn }
attributes #8 = { nofree nounwind willreturn allockind("alloc,uninitialized") allocsize(0) "alloc-family"="malloc" }
attributes #9 = { nounwind willreturn allockind("free") "alloc-family"="malloc" }
attributes #10 = { nofree noinline nosync nounwind }
attributes #11 = { nofree noinline nosync nounwind }
attributes #12 = { nofree noinline norecurse nosync nounwind }
attributes #13 = { nofree nounwind willreturn }
attributes #14 = { nofree noinline nosync nounwind willreturn }
attributes #15 = { nofree noinline norecurse nosync nounwind willreturn }
attributes #16 = { nofree noinline norecurse nosync nounwind }
attributes #17 = { nofree noinline nosync nounwind willreturn }
attributes #18 = { nofree nosync nounwind willreturn }
attributes #19 = { nounwind }
attributes #20 = { allocsize(0) }

!0 = !{!1, !1, i64 0}
!1 = !{!"double", !2, i64 0}
!2 = !{!"omnipotent char", !3, i64 0}
!3 = !{!"Simple C/C++ TBAA"}
!4 = !{!5, !5, i64 0}
!5 = !{!"int", !2, i64 0}
!6 = !{!7, !1, i64 0}
!7 = !{!"A", !1, i64 0, !8, i64 8}
!8 = !{!"any pointer", !2, i64 0}
!9 = !{!7, !8, i64 8}
!10 = !{!11, !8, i64 32}
!11 = !{!"F", !2, i64 0, !8, i64 32}
!12 = !{!13, !8, i64 800}
!13 = !{!"L", !2, i64 0, !8, i64 800}
!14 = !{!2, !2, i64 0}
!15 = !{!8, !8, i64 0}
!16 = !{!17, !17, i64 0}
!17 = !{!"long", !2, i64 0}
!18 = !{!19, !8, i64 0}
!19 = !{!"H", !8, i64 0, !2, i64 8}
!20 = !{!21, !1, i64 0}
!21 = !{!"J", !1, i64 0, !17, i64 8}
!22 = !{!21, !17, i64 8}
!23 = !{!24, !17, i64 0}
!24 = !{!"K", !17, i64 0, !2, i64 8}
