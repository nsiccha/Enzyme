; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -S -o %t && %lli %t; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %t -passes="default<O2>" -S -o %t.opt && %lli %t.opt; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S -o %t.raw && %lli %t.raw; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %t.raw -passes="default<O2>" -S -o %t.raw.opt && %lli %t.raw.opt; fi

; Clang turned the two moves into copies. Restore memmove in moved and
; counted_move and also run without preoptimization to keep both paths.

; A memset or a copy of a struct with numbers and pointers is done in parts. Only
; the first part is as well aligned as the struct.
; And the reverse pass clears the shadow of the numbers that a copy of constant
; memory overwrites where they are, not at the start of the struct.
; Made from this C program with clang -O1 -fno-vectorize -fno-slp-vectorize
; -fno-unroll-loops:
;
;   void* memset(void*, int, unsigned long); void* memcpy(void*, const void*, unsigned long); void* memmove(void*, const void*, unsigned long);
;   extern int enzyme_dup, enzyme_const, enzyme_width; void __enzyme_autodiff(void*, ...); void __enzyme_fwddiff(void*, ...);
;   #define R restrict
;   #define NI __attribute__((noinline)) static
;   /* Numbers behind a pointer, and pointers behind a number, in memory aligned to 16 bytes. */
;   struct U { double* p; double v[3]; };
;   struct V { double v; double* p[3]; };
;   NI void put_u(struct U* R a, double* R x) { a->p = x; for (int i = 0; i < 3; i++) a->v[i] = *x; }
;   NI double get_u(struct U* R a) { return a->v[0] + a->v[1] + a->v[2]; }
;   NI double all_u(struct U* R a) { return (a->v[0] + a->v[1] + a->v[2]) * *a->p; }
;   NI void put_v(struct V* R a, double* R x) { a->v = *x; for (int i = 0; i < 3; i++) a->p[i] = x; }
;   NI double get_v(struct V* R a) { return a->v * *a->p[0] * *a->p[2]; }
;   NI void cleared(double* R x, double* R o) { _Alignas(16) struct U a; put_u(&a, x); double s = get_u(&a); memset(&a, 0, sizeof a); s += get_u(&a); *o = s; }
;   NI void numbers(double* R x, double* R o) { _Alignas(16) struct U a, b; put_u(&a, x); memcpy(&b, &a, sizeof a); b.v[1] *= 2; *o = all_u(&b) + all_u(&a); }
;   NI void pointers(double* R x, double* R o) { _Alignas(16) struct V a, b; put_v(&a, x); memcpy(&b, &a, sizeof a); b.v *= 2; *o = get_v(&b) + get_v(&a); }
;   NI void moved(double* R x, double* R o) { _Alignas(16) struct V a, b; put_v(&a, x); memmove(&b, &a, sizeof a); b.v *= 2; *o = get_v(&b) + get_v(&a); }
;   /* A struct is overwritten from constant memory. Some of its numbers are behind an integer. */
;   struct N { long n; double v[3]; };
;   NI void put_n(struct N* R a, double* R x) { a->n = 3; for (int i = 0; i < 3; i++) a->v[i] = *x; }
;   NI double get_n(struct N* R a) { double s = 0; for (int i = 0; i < a->n; i++) s += a->v[i]; return s; }
;   NI void counted(double* R x, struct N* R a, const struct N* R c, double* R o) { put_n(a, x); double s = get_n(a); memcpy(a, c, sizeof *a); s += get_n(a); *o = s; }
;   NI void counted_move(double* R x, struct N* R a, const struct N* R c, double* R o) { put_n(a, x); double s = get_n(a); memmove(a, c, sizeof *a); s += get_n(a); *o = s; }
;   struct M { double u; long n; double v[3]; };
;   NI void put_m(struct M* R a, double* R x) { a->u = *x; a->n = 3; for (int i = 0; i < 3; i++) a->v[i] = *x; }
;   NI double get_m(struct M* R a) { double s = a->u; for (int i = 0; i < a->n; i++) s += a->v[i]; return s; }
;   NI void between(double* R x, struct M* R a, const struct M* R c, double* R o) { put_m(a, x); double s = get_m(a); memcpy(a, c, sizeof *a); s += get_m(a); *o = s; }
;   NI int wrong(double got, double want) { double e = got - want; return e > 1e-9 || -e > 1e-9; }
;   #define TRY(f, X, D, code) { double x = X, d = 0, o = 0, od = 1; __enzyme_autodiff((void*)f, enzyme_dup, &x, &d, enzyme_dup, &o, &od); if (wrong(d, D)) return code; } { double x = X, dx = 1, o = 0, od = 0; __enzyme_fwddiff((void*)f, enzyme_dup, &x, &dx, enzyme_dup, &o, &od); if (wrong(od, D)) return code + 1; }
;   /* Two directions at once. */
;   #define TWO(f, X, D, code) { double x = X, a = 0, b = 0, o = 0, oa = 1, ob = 2; __enzyme_autodiff((void*)f, enzyme_width, 2, enzyme_dup, &x, &a, &b, enzyme_dup, &o, &oa, &ob); if (wrong(a, D) || wrong(b, 2 * D)) return code; }
;   #define N_FROM {3, {5, 5, 5}}
;   #define M_FROM {5, 3, {5, 5, 5}}
;   #define FROM(f, T, D, code) { struct T a, da = {0}, c = T##_FROM; double x = 3, d = 0, o = 0, od = 1; __enzyme_autodiff((void*)f, enzyme_dup, &x, &d, enzyme_dup, &a, &da, enzyme_const, &c, enzyme_dup, &o, &od); if (wrong(d, D)) return code; } { struct T a, da = {0}, c = T##_FROM; double x = 3, dx = 1, o = 0, od = 0; __enzyme_fwddiff((void*)f, enzyme_dup, &x, &dx, enzyme_dup, &a, &da, enzyme_const, &c, enzyme_dup, &o, &od); if (wrong(od, D)) return code + 1; }
;   #define TWO_FROM(f, T, D, code) { struct T a, da = {0}, db = {0}, c = T##_FROM; double x = 3, dx = 0, ex = 0, o = 0, od = 1, oe = 2; __enzyme_autodiff((void*)f, enzyme_width, 2, enzyme_dup, &x, &dx, &ex, enzyme_dup, &a, &da, &db, enzyme_const, &c, enzyme_dup, &o, &od, &oe); if (wrong(dx, D) || wrong(ex, 2 * D)) return code; }
;   int main(void) {
;     TRY(cleared, 3, 3, 1)
;     TRY(numbers, 3, 42, 3)
;     TRY(pointers, 3, 81, 5)
;     TRY(moved, 3, 81, 7)
;     TWO(cleared, 3, 3, 9)
;     TWO(pointers, 3, 81, 10)
;     FROM(counted, N, 3, 11)
;     FROM(counted_move, N, 3, 13)
;     FROM(between, M, 4, 15)
;     TWO_FROM(counted, N, 3, 17)
;     return 0;
;   }

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

%struct.N = type { i64, [3 x double] }
%struct.M = type { double, i64, [3 x double] }
%struct.U = type { ptr, [3 x double] }
%struct.V = type { double, [3 x ptr] }

@enzyme_dup = external global i32, align 4
@enzyme_width = external global i32, align 4
@enzyme_const = external global i32, align 4
@__const.main.c.4 = private unnamed_addr constant %struct.N { i64 3, [3 x double] [double 5.000000e+00, double 5.000000e+00, double 5.000000e+00] }, align 8

define dso_local i32 @main() #0 {
  %1 = alloca double, align 8
  %2 = alloca double, align 8
  %3 = alloca double, align 8
  %4 = alloca double, align 8
  %5 = alloca double, align 8
  %6 = alloca double, align 8
  %7 = alloca double, align 8
  %8 = alloca double, align 8
  %9 = alloca double, align 8
  %10 = alloca double, align 8
  %11 = alloca double, align 8
  %12 = alloca double, align 8
  %13 = alloca double, align 8
  %14 = alloca double, align 8
  %15 = alloca double, align 8
  %16 = alloca double, align 8
  %17 = alloca double, align 8
  %18 = alloca double, align 8
  %19 = alloca double, align 8
  %20 = alloca double, align 8
  %21 = alloca double, align 8
  %22 = alloca double, align 8
  %23 = alloca double, align 8
  %24 = alloca double, align 8
  %25 = alloca double, align 8
  %26 = alloca double, align 8
  %27 = alloca double, align 8
  %28 = alloca double, align 8
  %29 = alloca double, align 8
  %30 = alloca double, align 8
  %31 = alloca double, align 8
  %32 = alloca double, align 8
  %33 = alloca double, align 8
  %34 = alloca double, align 8
  %35 = alloca double, align 8
  %36 = alloca double, align 8
  %37 = alloca double, align 8
  %38 = alloca double, align 8
  %39 = alloca double, align 8
  %40 = alloca double, align 8
  %41 = alloca double, align 8
  %42 = alloca double, align 8
  %43 = alloca double, align 8
  %44 = alloca double, align 8
  %45 = alloca %struct.N, align 8
  %46 = alloca %struct.N, align 8
  %47 = alloca %struct.N, align 8
  %48 = alloca double, align 8
  %49 = alloca double, align 8
  %50 = alloca double, align 8
  %51 = alloca double, align 8
  %52 = alloca %struct.N, align 8
  %53 = alloca %struct.N, align 8
  %54 = alloca %struct.N, align 8
  %55 = alloca double, align 8
  %56 = alloca double, align 8
  %57 = alloca double, align 8
  %58 = alloca double, align 8
  %59 = alloca %struct.N, align 8
  %60 = alloca %struct.N, align 8
  %61 = alloca %struct.N, align 8
  %62 = alloca double, align 8
  %63 = alloca double, align 8
  %64 = alloca double, align 8
  %65 = alloca double, align 8
  %66 = alloca %struct.N, align 8
  %67 = alloca %struct.N, align 8
  %68 = alloca %struct.N, align 8
  %69 = alloca double, align 8
  %70 = alloca double, align 8
  %71 = alloca double, align 8
  %72 = alloca double, align 8
  %73 = alloca %struct.M, align 8
  %74 = alloca %struct.M, align 8
  %75 = alloca %struct.M, align 8
  %76 = alloca double, align 8
  %77 = alloca double, align 8
  %78 = alloca double, align 8
  %79 = alloca double, align 8
  %80 = alloca %struct.M, align 8
  %81 = alloca %struct.M, align 8
  %82 = alloca %struct.M, align 8
  %83 = alloca double, align 8
  %84 = alloca double, align 8
  %85 = alloca double, align 8
  %86 = alloca double, align 8
  %87 = alloca %struct.N, align 8
  %88 = alloca %struct.N, align 8
  %89 = alloca %struct.N, align 8
  %90 = alloca %struct.N, align 8
  %91 = alloca double, align 8
  %92 = alloca double, align 8
  %93 = alloca double, align 8
  %94 = alloca double, align 8
  %95 = alloca double, align 8
  %96 = alloca double, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %1) #12
  store double 3.000000e+00, ptr %1, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %2) #12
  store double 0.000000e+00, ptr %2, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %3) #12
  store double 0.000000e+00, ptr %3, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %4) #12
  store double 1.000000e+00, ptr %4, align 8, !tbaa !0
  %97 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @cleared, i32 noundef %97, ptr noundef nonnull %1, ptr noundef nonnull %2, i32 noundef %97, ptr noundef nonnull %3, ptr noundef nonnull %4) #12
  %98 = load double, ptr %2, align 8, !tbaa !0
  %99 = call fastcc i32 @wrong(double noundef %98, double noundef 3.000000e+00)
  %100 = icmp eq i32 %99, 0
  %101 = xor i1 %100, true
  %102 = zext i1 %101 to i32
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %4) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %3) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %2) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %1) #12
  br i1 %100, label %103, label %237

103:                                              ; preds = %0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %5) #12
  store double 3.000000e+00, ptr %5, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %6) #12
  store double 1.000000e+00, ptr %6, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %7) #12
  store double 0.000000e+00, ptr %7, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %8) #12
  store double 0.000000e+00, ptr %8, align 8, !tbaa !0
  %104 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_fwddiff(ptr noundef nonnull @cleared, i32 noundef %104, ptr noundef nonnull %5, ptr noundef nonnull %6, i32 noundef %104, ptr noundef nonnull %7, ptr noundef nonnull %8) #12
  %105 = load double, ptr %8, align 8, !tbaa !0
  %106 = call fastcc i32 @wrong(double noundef %105, double noundef 3.000000e+00)
  %107 = icmp eq i32 %106, 0
  %108 = select i1 %107, i32 %102, i32 2
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %8) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %7) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %6) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %5) #12
  br i1 %107, label %109, label %237

109:                                              ; preds = %103
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %9) #12
  store double 3.000000e+00, ptr %9, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %10) #12
  store double 0.000000e+00, ptr %10, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %11) #12
  store double 0.000000e+00, ptr %11, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %12) #12
  store double 1.000000e+00, ptr %12, align 8, !tbaa !0
  %110 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @numbers, i32 noundef %110, ptr noundef nonnull %9, ptr noundef nonnull %10, i32 noundef %110, ptr noundef nonnull %11, ptr noundef nonnull %12) #12
  %111 = load double, ptr %10, align 8, !tbaa !0
  %112 = call fastcc i32 @wrong(double noundef %111, double noundef 4.200000e+01)
  %113 = icmp eq i32 %112, 0
  %114 = select i1 %113, i32 %108, i32 3
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %12) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %11) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %10) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %9) #12
  br i1 %113, label %115, label %237

115:                                              ; preds = %109
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %13) #12
  store double 3.000000e+00, ptr %13, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %14) #12
  store double 1.000000e+00, ptr %14, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %15) #12
  store double 0.000000e+00, ptr %15, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %16) #12
  store double 0.000000e+00, ptr %16, align 8, !tbaa !0
  %116 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_fwddiff(ptr noundef nonnull @numbers, i32 noundef %116, ptr noundef nonnull %13, ptr noundef nonnull %14, i32 noundef %116, ptr noundef nonnull %15, ptr noundef nonnull %16) #12
  %117 = load double, ptr %16, align 8, !tbaa !0
  %118 = call fastcc i32 @wrong(double noundef %117, double noundef 4.200000e+01)
  %119 = icmp eq i32 %118, 0
  %120 = select i1 %119, i32 %114, i32 4
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %16) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %15) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %14) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %13) #12
  br i1 %119, label %121, label %237

121:                                              ; preds = %115
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %17) #12
  store double 3.000000e+00, ptr %17, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %18) #12
  store double 0.000000e+00, ptr %18, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %19) #12
  store double 0.000000e+00, ptr %19, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %20) #12
  store double 1.000000e+00, ptr %20, align 8, !tbaa !0
  %122 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @pointers, i32 noundef %122, ptr noundef nonnull %17, ptr noundef nonnull %18, i32 noundef %122, ptr noundef nonnull %19, ptr noundef nonnull %20) #12
  %123 = load double, ptr %18, align 8, !tbaa !0
  %124 = call fastcc i32 @wrong(double noundef %123, double noundef 8.100000e+01)
  %125 = icmp eq i32 %124, 0
  %126 = select i1 %125, i32 %120, i32 5
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %20) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %19) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %18) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %17) #12
  br i1 %125, label %127, label %237

127:                                              ; preds = %121
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %21) #12
  store double 3.000000e+00, ptr %21, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %22) #12
  store double 1.000000e+00, ptr %22, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %23) #12
  store double 0.000000e+00, ptr %23, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %24) #12
  store double 0.000000e+00, ptr %24, align 8, !tbaa !0
  %128 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_fwddiff(ptr noundef nonnull @pointers, i32 noundef %128, ptr noundef nonnull %21, ptr noundef nonnull %22, i32 noundef %128, ptr noundef nonnull %23, ptr noundef nonnull %24) #12
  %129 = load double, ptr %24, align 8, !tbaa !0
  %130 = call fastcc i32 @wrong(double noundef %129, double noundef 8.100000e+01)
  %131 = icmp eq i32 %130, 0
  %132 = select i1 %131, i32 %126, i32 6
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %24) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %23) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %22) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %21) #12
  br i1 %131, label %133, label %237

133:                                              ; preds = %127
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %25) #12
  store double 3.000000e+00, ptr %25, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %26) #12
  store double 0.000000e+00, ptr %26, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %27) #12
  store double 0.000000e+00, ptr %27, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %28) #12
  store double 1.000000e+00, ptr %28, align 8, !tbaa !0
  %134 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @moved, i32 noundef %134, ptr noundef nonnull %25, ptr noundef nonnull %26, i32 noundef %134, ptr noundef nonnull %27, ptr noundef nonnull %28) #12
  %135 = load double, ptr %26, align 8, !tbaa !0
  %136 = call fastcc i32 @wrong(double noundef %135, double noundef 8.100000e+01)
  %137 = icmp eq i32 %136, 0
  %138 = select i1 %137, i32 %132, i32 7
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %28) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %27) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %26) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %25) #12
  br i1 %137, label %139, label %237

139:                                              ; preds = %133
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %29) #12
  store double 3.000000e+00, ptr %29, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %30) #12
  store double 1.000000e+00, ptr %30, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %31) #12
  store double 0.000000e+00, ptr %31, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %32) #12
  store double 0.000000e+00, ptr %32, align 8, !tbaa !0
  %140 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_fwddiff(ptr noundef nonnull @moved, i32 noundef %140, ptr noundef nonnull %29, ptr noundef nonnull %30, i32 noundef %140, ptr noundef nonnull %31, ptr noundef nonnull %32) #12
  %141 = load double, ptr %32, align 8, !tbaa !0
  %142 = call fastcc i32 @wrong(double noundef %141, double noundef 8.100000e+01)
  %143 = icmp eq i32 %142, 0
  %144 = select i1 %143, i32 %138, i32 8
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %32) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %31) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %30) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %29) #12
  br i1 %143, label %145, label %237

145:                                              ; preds = %139
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %33) #12
  store double 3.000000e+00, ptr %33, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %34) #12
  store double 0.000000e+00, ptr %34, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %35) #12
  store double 0.000000e+00, ptr %35, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %36) #12
  store double 0.000000e+00, ptr %36, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %37) #12
  store double 1.000000e+00, ptr %37, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %38) #12
  store double 2.000000e+00, ptr %38, align 8, !tbaa !0
  %146 = load i32, ptr @enzyme_width, align 4, !tbaa !4
  %147 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @cleared, i32 noundef %146, i32 noundef 2, i32 noundef %147, ptr noundef nonnull %33, ptr noundef nonnull %34, ptr noundef nonnull %35, i32 noundef %147, ptr noundef nonnull %36, ptr noundef nonnull %37, ptr noundef nonnull %38) #12
  %148 = load double, ptr %34, align 8, !tbaa !0
  %149 = call fastcc i32 @wrong(double noundef %148, double noundef 3.000000e+00)
  %150 = icmp eq i32 %149, 0
  br i1 %150, label %151, label %156

151:                                              ; preds = %145
  %152 = load double, ptr %35, align 8, !tbaa !0
  %153 = call fastcc i32 @wrong(double noundef %152, double noundef 6.000000e+00)
  %154 = icmp eq i32 %153, 0
  %155 = select i1 %154, i32 %144, i32 9
  br label %156

156:                                              ; preds = %151, %145
  %157 = phi i32 [ 9, %145 ], [ %155, %151 ]
  %158 = phi i1 [ false, %145 ], [ %154, %151 ]
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %38) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %37) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %36) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %35) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %34) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %33) #12
  br i1 %158, label %159, label %237

159:                                              ; preds = %156
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %39) #12
  store double 3.000000e+00, ptr %39, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %40) #12
  store double 0.000000e+00, ptr %40, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %41) #12
  store double 0.000000e+00, ptr %41, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %42) #12
  store double 0.000000e+00, ptr %42, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %43) #12
  store double 1.000000e+00, ptr %43, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %44) #12
  store double 2.000000e+00, ptr %44, align 8, !tbaa !0
  %160 = load i32, ptr @enzyme_width, align 4, !tbaa !4
  %161 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @pointers, i32 noundef %160, i32 noundef 2, i32 noundef %161, ptr noundef nonnull %39, ptr noundef nonnull %40, ptr noundef nonnull %41, i32 noundef %161, ptr noundef nonnull %42, ptr noundef nonnull %43, ptr noundef nonnull %44) #12
  %162 = load double, ptr %40, align 8, !tbaa !0
  %163 = call fastcc i32 @wrong(double noundef %162, double noundef 8.100000e+01)
  %164 = icmp eq i32 %163, 0
  br i1 %164, label %165, label %170

165:                                              ; preds = %159
  %166 = load double, ptr %41, align 8, !tbaa !0
  %167 = call fastcc i32 @wrong(double noundef %166, double noundef 1.620000e+02)
  %168 = icmp eq i32 %167, 0
  %169 = select i1 %168, i32 %157, i32 10
  br label %170

170:                                              ; preds = %165, %159
  %171 = phi i32 [ 10, %159 ], [ %169, %165 ]
  %172 = phi i1 [ false, %159 ], [ %168, %165 ]
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %44) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %43) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %42) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %41) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %40) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %39) #12
  br i1 %172, label %173, label %237

173:                                              ; preds = %170
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %45) #12
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %46) #12
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 8 dereferenceable(32) %46, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %47) #12
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 8 dereferenceable(32) %47, ptr noundef nonnull align 8 dereferenceable(32) @__const.main.c.4, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %48) #12
  store double 3.000000e+00, ptr %48, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %49) #12
  store double 0.000000e+00, ptr %49, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %50) #12
  store double 0.000000e+00, ptr %50, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %51) #12
  store double 1.000000e+00, ptr %51, align 8, !tbaa !0
  %174 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %175 = load i32, ptr @enzyme_const, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @counted, i32 noundef %174, ptr noundef nonnull %48, ptr noundef nonnull %49, i32 noundef %174, ptr noundef nonnull %45, ptr noundef nonnull %46, i32 noundef %175, ptr noundef nonnull %47, i32 noundef %174, ptr noundef nonnull %50, ptr noundef nonnull %51) #12
  %176 = load double, ptr %49, align 8, !tbaa !0
  %177 = call fastcc i32 @wrong(double noundef %176, double noundef 3.000000e+00)
  %178 = icmp eq i32 %177, 0
  %179 = select i1 %178, i32 %171, i32 11
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %51) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %50) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %49) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %48) #12
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %47) #12
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %46) #12
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %45) #12
  br i1 %178, label %180, label %237

180:                                              ; preds = %173
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %52) #12
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %53) #12
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 8 dereferenceable(32) %53, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %54) #12
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 8 dereferenceable(32) %54, ptr noundef nonnull align 8 dereferenceable(32) @__const.main.c.4, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %55) #12
  store double 3.000000e+00, ptr %55, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %56) #12
  store double 1.000000e+00, ptr %56, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %57) #12
  store double 0.000000e+00, ptr %57, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %58) #12
  store double 0.000000e+00, ptr %58, align 8, !tbaa !0
  %181 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %182 = load i32, ptr @enzyme_const, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_fwddiff(ptr noundef nonnull @counted, i32 noundef %181, ptr noundef nonnull %55, ptr noundef nonnull %56, i32 noundef %181, ptr noundef nonnull %52, ptr noundef nonnull %53, i32 noundef %182, ptr noundef nonnull %54, i32 noundef %181, ptr noundef nonnull %57, ptr noundef nonnull %58) #12
  %183 = load double, ptr %58, align 8, !tbaa !0
  %184 = call fastcc i32 @wrong(double noundef %183, double noundef 3.000000e+00)
  %185 = icmp eq i32 %184, 0
  %186 = select i1 %185, i32 %179, i32 12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %58) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %57) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %56) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %55) #12
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %54) #12
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %53) #12
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %52) #12
  br i1 %185, label %187, label %237

187:                                              ; preds = %180
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %59) #12
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %60) #12
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 8 dereferenceable(32) %60, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %61) #12
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 8 dereferenceable(32) %61, ptr noundef nonnull align 8 dereferenceable(32) @__const.main.c.4, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %62) #12
  store double 3.000000e+00, ptr %62, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %63) #12
  store double 0.000000e+00, ptr %63, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %64) #12
  store double 0.000000e+00, ptr %64, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %65) #12
  store double 1.000000e+00, ptr %65, align 8, !tbaa !0
  %188 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %189 = load i32, ptr @enzyme_const, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @counted_move, i32 noundef %188, ptr noundef nonnull %62, ptr noundef nonnull %63, i32 noundef %188, ptr noundef nonnull %59, ptr noundef nonnull %60, i32 noundef %189, ptr noundef nonnull %61, i32 noundef %188, ptr noundef nonnull %64, ptr noundef nonnull %65) #12
  %190 = load double, ptr %63, align 8, !tbaa !0
  %191 = call fastcc i32 @wrong(double noundef %190, double noundef 3.000000e+00)
  %192 = icmp eq i32 %191, 0
  %193 = select i1 %192, i32 %186, i32 13
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %65) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %64) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %63) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %62) #12
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %61) #12
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %60) #12
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %59) #12
  br i1 %192, label %194, label %237

194:                                              ; preds = %187
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %66) #12
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %67) #12
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 8 dereferenceable(32) %67, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %68) #12
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 8 dereferenceable(32) %68, ptr noundef nonnull align 8 dereferenceable(32) @__const.main.c.4, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %69) #12
  store double 3.000000e+00, ptr %69, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %70) #12
  store double 1.000000e+00, ptr %70, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %71) #12
  store double 0.000000e+00, ptr %71, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %72) #12
  store double 0.000000e+00, ptr %72, align 8, !tbaa !0
  %195 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %196 = load i32, ptr @enzyme_const, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_fwddiff(ptr noundef nonnull @counted_move, i32 noundef %195, ptr noundef nonnull %69, ptr noundef nonnull %70, i32 noundef %195, ptr noundef nonnull %66, ptr noundef nonnull %67, i32 noundef %196, ptr noundef nonnull %68, i32 noundef %195, ptr noundef nonnull %71, ptr noundef nonnull %72) #12
  %197 = load double, ptr %72, align 8, !tbaa !0
  %198 = call fastcc i32 @wrong(double noundef %197, double noundef 3.000000e+00)
  %199 = icmp eq i32 %198, 0
  %200 = select i1 %199, i32 %193, i32 14
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %72) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %71) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %70) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %69) #12
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %68) #12
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %67) #12
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %66) #12
  br i1 %199, label %201, label %237

201:                                              ; preds = %194
  call void @llvm.lifetime.start.p0(i64 40, ptr nonnull %73) #12
  call void @llvm.lifetime.start.p0(i64 40, ptr nonnull %74) #12
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 8 dereferenceable(40) %74, i8 0, i64 40, i1 false)
  call void @llvm.lifetime.start.p0(i64 40, ptr nonnull %75) #12
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 8 dereferenceable(40) %75, i8 0, i64 40, i1 false)
  store double 5.000000e+00, ptr %75, align 8
  %202 = getelementptr inbounds %struct.M, ptr %75, i64 0, i32 1
  store i64 3, ptr %202, align 8
  %203 = getelementptr inbounds %struct.M, ptr %75, i64 0, i32 2
  store double 5.000000e+00, ptr %203, align 8
  %204 = getelementptr inbounds %struct.M, ptr %75, i64 0, i32 2, i64 1
  store double 5.000000e+00, ptr %204, align 8
  %205 = getelementptr inbounds %struct.M, ptr %75, i64 0, i32 2, i64 2
  store double 5.000000e+00, ptr %205, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %76) #12
  store double 3.000000e+00, ptr %76, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %77) #12
  store double 0.000000e+00, ptr %77, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %78) #12
  store double 0.000000e+00, ptr %78, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %79) #12
  store double 1.000000e+00, ptr %79, align 8, !tbaa !0
  %206 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %207 = load i32, ptr @enzyme_const, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @between, i32 noundef %206, ptr noundef nonnull %76, ptr noundef nonnull %77, i32 noundef %206, ptr noundef nonnull %73, ptr noundef nonnull %74, i32 noundef %207, ptr noundef nonnull %75, i32 noundef %206, ptr noundef nonnull %78, ptr noundef nonnull %79) #12
  %208 = load double, ptr %77, align 8, !tbaa !0
  %209 = call fastcc i32 @wrong(double noundef %208, double noundef 4.000000e+00)
  %210 = icmp eq i32 %209, 0
  %211 = select i1 %210, i32 %200, i32 15
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %79) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %78) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %77) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %76) #12
  call void @llvm.lifetime.end.p0(i64 40, ptr nonnull %75) #12
  call void @llvm.lifetime.end.p0(i64 40, ptr nonnull %74) #12
  call void @llvm.lifetime.end.p0(i64 40, ptr nonnull %73) #12
  br i1 %210, label %212, label %237

212:                                              ; preds = %201
  call void @llvm.lifetime.start.p0(i64 40, ptr nonnull %80) #12
  call void @llvm.lifetime.start.p0(i64 40, ptr nonnull %81) #12
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 8 dereferenceable(40) %81, i8 0, i64 40, i1 false)
  call void @llvm.lifetime.start.p0(i64 40, ptr nonnull %82) #12
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 8 dereferenceable(40) %82, i8 0, i64 40, i1 false)
  store double 5.000000e+00, ptr %82, align 8
  %213 = getelementptr inbounds %struct.M, ptr %82, i64 0, i32 1
  store i64 3, ptr %213, align 8
  %214 = getelementptr inbounds %struct.M, ptr %82, i64 0, i32 2
  store double 5.000000e+00, ptr %214, align 8
  %215 = getelementptr inbounds %struct.M, ptr %82, i64 0, i32 2, i64 1
  store double 5.000000e+00, ptr %215, align 8
  %216 = getelementptr inbounds %struct.M, ptr %82, i64 0, i32 2, i64 2
  store double 5.000000e+00, ptr %216, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %83) #12
  store double 3.000000e+00, ptr %83, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %84) #12
  store double 1.000000e+00, ptr %84, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %85) #12
  store double 0.000000e+00, ptr %85, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %86) #12
  store double 0.000000e+00, ptr %86, align 8, !tbaa !0
  %217 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %218 = load i32, ptr @enzyme_const, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_fwddiff(ptr noundef nonnull @between, i32 noundef %217, ptr noundef nonnull %83, ptr noundef nonnull %84, i32 noundef %217, ptr noundef nonnull %80, ptr noundef nonnull %81, i32 noundef %218, ptr noundef nonnull %82, i32 noundef %217, ptr noundef nonnull %85, ptr noundef nonnull %86) #12
  %219 = load double, ptr %86, align 8, !tbaa !0
  %220 = call fastcc i32 @wrong(double noundef %219, double noundef 4.000000e+00)
  %221 = icmp eq i32 %220, 0
  %222 = select i1 %221, i32 %211, i32 16
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %86) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %85) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %84) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %83) #12
  call void @llvm.lifetime.end.p0(i64 40, ptr nonnull %82) #12
  call void @llvm.lifetime.end.p0(i64 40, ptr nonnull %81) #12
  call void @llvm.lifetime.end.p0(i64 40, ptr nonnull %80) #12
  br i1 %221, label %223, label %237

223:                                              ; preds = %212
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %87) #12
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %88) #12
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 8 dereferenceable(32) %88, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %89) #12
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 8 dereferenceable(32) %89, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %90) #12
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 8 dereferenceable(32) %90, ptr noundef nonnull align 8 dereferenceable(32) @__const.main.c.4, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %91) #12
  store double 3.000000e+00, ptr %91, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %92) #12
  store double 0.000000e+00, ptr %92, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %93) #12
  store double 0.000000e+00, ptr %93, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %94) #12
  store double 0.000000e+00, ptr %94, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %95) #12
  store double 1.000000e+00, ptr %95, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %96) #12
  store double 2.000000e+00, ptr %96, align 8, !tbaa !0
  %224 = load i32, ptr @enzyme_width, align 4, !tbaa !4
  %225 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %226 = load i32, ptr @enzyme_const, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @counted, i32 noundef %224, i32 noundef 2, i32 noundef %225, ptr noundef nonnull %91, ptr noundef nonnull %92, ptr noundef nonnull %93, i32 noundef %225, ptr noundef nonnull %87, ptr noundef nonnull %88, ptr noundef nonnull %89, i32 noundef %226, ptr noundef nonnull %90, i32 noundef %225, ptr noundef nonnull %94, ptr noundef nonnull %95, ptr noundef nonnull %96) #12
  %227 = load double, ptr %92, align 8, !tbaa !0
  %228 = call fastcc i32 @wrong(double noundef %227, double noundef 3.000000e+00)
  %229 = icmp eq i32 %228, 0
  br i1 %229, label %230, label %235

230:                                              ; preds = %223
  %231 = load double, ptr %93, align 8, !tbaa !0
  %232 = call fastcc i32 @wrong(double noundef %231, double noundef 6.000000e+00)
  %233 = icmp eq i32 %232, 0
  %234 = select i1 %233, i32 0, i32 17
  br label %235

235:                                              ; preds = %230, %223
  %236 = phi i32 [ 17, %223 ], [ %234, %230 ]
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %96) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %95) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %94) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %93) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %92) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %91) #12
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %90) #12
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %89) #12
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %88) #12
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %87) #12
  br label %237

237:                                              ; preds = %235, %212, %201, %194, %187, %180, %173, %139, %133, %127, %121, %115, %109, %103, %0, %170, %156
  %238 = phi i32 [ %102, %0 ], [ %108, %103 ], [ %114, %109 ], [ %120, %115 ], [ %126, %121 ], [ %132, %127 ], [ %138, %133 ], [ %144, %139 ], [ %157, %156 ], [ %171, %170 ], [ %179, %173 ], [ %186, %180 ], [ %193, %187 ], [ %200, %194 ], [ %211, %201 ], [ %222, %212 ], [ %236, %235 ]
  ret i32 %238
}

declare void @llvm.lifetime.start.p0(i64 immarg, ptr nocapture) #1

declare void @__enzyme_autodiff(ptr noundef, ...) #2

define internal void @cleared(ptr noalias noundef %0, ptr noalias nocapture noundef writeonly %1) #3 {
  %3 = alloca %struct.U, align 16
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %3) #12
  call fastcc void @put_u(ptr noundef nonnull %3, ptr noundef %0)
  %4 = call fastcc double @get_u(ptr noundef nonnull %3)
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %3, i8 0, i64 32, i1 false)
  %5 = call fastcc double @get_u(ptr noundef nonnull %3)
  %6 = fadd double %4, %5
  store double %6, ptr %1, align 8, !tbaa !0
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %3) #12
  ret void
}

define internal fastcc i32 @wrong(double noundef %0, double noundef %1) unnamed_addr #4 {
  %3 = fsub double %0, %1
  %4 = fcmp ogt double %3, 1.000000e-09
  %5 = fcmp olt double %3, -1.000000e-09
  %6 = or i1 %4, %5
  %7 = zext i1 %6 to i32
  ret i32 %7
}

declare void @llvm.lifetime.end.p0(i64 immarg, ptr nocapture) #1

declare void @__enzyme_fwddiff(ptr noundef, ...) #2

define internal void @numbers(ptr noalias noundef %0, ptr noalias nocapture noundef writeonly %1) #5 {
  %3 = alloca %struct.U, align 16
  %4 = alloca %struct.U, align 16
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %3) #12
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %4) #12
  call fastcc void @put_u(ptr noundef nonnull %3, ptr noundef %0)
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %4, ptr noundef nonnull align 16 dereferenceable(32) %3, i64 32, i1 false)
  %5 = getelementptr inbounds %struct.U, ptr %4, i64 0, i32 1, i64 1
  %6 = load double, ptr %5, align 16, !tbaa !0
  %7 = fmul double %6, 2.000000e+00
  store double %7, ptr %5, align 16, !tbaa !0
  %8 = call fastcc double @all_u(ptr noundef nonnull %4)
  %9 = call fastcc double @all_u(ptr noundef nonnull %3)
  %10 = fadd double %8, %9
  store double %10, ptr %1, align 8, !tbaa !0
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %4) #12
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %3) #12
  ret void
}

define internal void @pointers(ptr noalias noundef %0, ptr noalias nocapture noundef writeonly %1) #5 {
  %3 = alloca %struct.V, align 16
  %4 = alloca %struct.V, align 16
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %3) #12
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %4) #12
  call fastcc void @put_v(ptr noundef nonnull %3, ptr noundef %0)
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %4, ptr noundef nonnull align 16 dereferenceable(32) %3, i64 32, i1 false)
  %5 = load double, ptr %4, align 16, !tbaa !6
  %6 = fmul double %5, 2.000000e+00
  store double %6, ptr %4, align 16, !tbaa !6
  %7 = call fastcc double @get_v(ptr noundef nonnull %4)
  %8 = call fastcc double @get_v(ptr noundef nonnull %3)
  %9 = fadd double %7, %8
  store double %9, ptr %1, align 8, !tbaa !0
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %4) #12
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %3) #12
  ret void
}

define internal void @moved(ptr noalias noundef %0, ptr noalias nocapture noundef writeonly %1) #5 {
  %3 = alloca %struct.V, align 16
  %4 = alloca %struct.V, align 16
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %3) #12
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %4) #12
  call fastcc void @put_v(ptr noundef nonnull %3, ptr noundef %0)
  call void @llvm.memmove.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %4, ptr noundef nonnull align 16 dereferenceable(32) %3, i64 32, i1 false)
  %5 = load double, ptr %4, align 16, !tbaa !6
  %6 = fmul double %5, 2.000000e+00
  store double %6, ptr %4, align 16, !tbaa !6
  %7 = call fastcc double @get_v(ptr noundef nonnull %4)
  %8 = call fastcc double @get_v(ptr noundef nonnull %3)
  %9 = fadd double %7, %8
  store double %9, ptr %1, align 8, !tbaa !0
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %4) #12
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %3) #12
  ret void
}

declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg) #6

declare void @llvm.memmove.p0.p0.i64(ptr nocapture writeonly, ptr nocapture readonly, i64, i1 immarg)

declare void @llvm.memcpy.p0.p0.i64(ptr noalias nocapture writeonly, ptr noalias nocapture readonly, i64, i1 immarg) #7

define internal void @counted(ptr noalias nocapture noundef readonly %0, ptr noalias nocapture noundef %1, ptr noalias nocapture noundef readonly %2, ptr noalias nocapture noundef writeonly %3) #3 {
  tail call fastcc void @put_n(ptr noundef %1, ptr noundef %0)
  %5 = tail call fastcc double @get_n(ptr noundef %1)
  tail call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 8 dereferenceable(32) %1, ptr noundef nonnull align 8 dereferenceable(32) %2, i64 32, i1 false)
  %6 = tail call fastcc double @get_n(ptr noundef %1)
  %7 = fadd double %5, %6
  store double %7, ptr %3, align 8, !tbaa !0
  ret void
}

define internal void @counted_move(ptr noalias nocapture noundef readonly %0, ptr noalias nocapture noundef %1, ptr noalias nocapture noundef readonly %2, ptr noalias nocapture noundef writeonly %3) #3 {
  tail call fastcc void @put_n(ptr noundef %1, ptr noundef %0)
  %5 = tail call fastcc double @get_n(ptr noundef %1)
  tail call void @llvm.memmove.p0.p0.i64(ptr noundef nonnull align 8 dereferenceable(32) %1, ptr noundef nonnull align 8 dereferenceable(32) %2, i64 32, i1 false)
  %6 = tail call fastcc double @get_n(ptr noundef %1)
  %7 = fadd double %5, %6
  store double %7, ptr %3, align 8, !tbaa !0
  ret void
}

define internal void @between(ptr noalias nocapture noundef readonly %0, ptr noalias nocapture noundef %1, ptr noalias nocapture noundef readonly %2, ptr noalias nocapture noundef writeonly %3) #3 {
  tail call fastcc void @put_m(ptr noundef %1, ptr noundef %0)
  %5 = tail call fastcc double @get_m(ptr noundef %1)
  tail call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 8 dereferenceable(40) %1, ptr noundef nonnull align 8 dereferenceable(40) %2, i64 40, i1 false)
  %6 = tail call fastcc double @get_m(ptr noundef %1)
  %7 = fadd double %5, %6
  store double %7, ptr %3, align 8, !tbaa !0
  ret void
}

define internal fastcc void @put_u(ptr noalias nocapture noundef writeonly %0, ptr noalias noundef %1) unnamed_addr #8 {
  store ptr %1, ptr %0, align 8, !tbaa !8
  %3 = load double, ptr %1, align 8, !tbaa !0
  br label %5

4:                                                ; preds = %5
  ret void

5:                                                ; preds = %2, %5
  %6 = phi i64 [ 0, %2 ], [ %8, %5 ]
  %7 = getelementptr inbounds %struct.U, ptr %0, i64 0, i32 1, i64 %6
  store double %3, ptr %7, align 8, !tbaa !0
  %8 = add nuw nsw i64 %6, 1
  %9 = icmp eq i64 %8, 3
  br i1 %9, label %4, label %5
}

define internal fastcc double @get_u(ptr noalias nocapture noundef readonly %0) unnamed_addr #9 {
  %2 = getelementptr inbounds %struct.U, ptr %0, i64 0, i32 1
  %3 = load double, ptr %2, align 8, !tbaa !0
  %4 = getelementptr inbounds %struct.U, ptr %0, i64 0, i32 1, i64 1
  %5 = load double, ptr %4, align 8, !tbaa !0
  %6 = fadd double %3, %5
  %7 = getelementptr inbounds %struct.U, ptr %0, i64 0, i32 1, i64 2
  %8 = load double, ptr %7, align 8, !tbaa !0
  %9 = fadd double %6, %8
  ret double %9
}

define internal fastcc double @all_u(ptr noalias nocapture noundef readonly %0) unnamed_addr #10 {
  %2 = getelementptr inbounds %struct.U, ptr %0, i64 0, i32 1
  %3 = load double, ptr %2, align 8, !tbaa !0
  %4 = getelementptr inbounds %struct.U, ptr %0, i64 0, i32 1, i64 1
  %5 = load double, ptr %4, align 8, !tbaa !0
  %6 = fadd double %3, %5
  %7 = getelementptr inbounds %struct.U, ptr %0, i64 0, i32 1, i64 2
  %8 = load double, ptr %7, align 8, !tbaa !0
  %9 = fadd double %6, %8
  %10 = load ptr, ptr %0, align 8, !tbaa !8
  %11 = load double, ptr %10, align 8, !tbaa !0
  %12 = fmul double %9, %11
  ret double %12
}

define internal fastcc void @put_v(ptr noalias nocapture noundef writeonly %0, ptr noalias noundef %1) unnamed_addr #8 {
  %3 = load double, ptr %1, align 8, !tbaa !0
  store double %3, ptr %0, align 8, !tbaa !6
  br label %5

4:                                                ; preds = %5
  ret void

5:                                                ; preds = %2, %5
  %6 = phi i64 [ 0, %2 ], [ %8, %5 ]
  %7 = getelementptr inbounds %struct.V, ptr %0, i64 0, i32 1, i64 %6
  store ptr %1, ptr %7, align 8, !tbaa !11
  %8 = add nuw nsw i64 %6, 1
  %9 = icmp eq i64 %8, 3
  br i1 %9, label %4, label %5
}

define internal fastcc double @get_v(ptr noalias nocapture noundef readonly %0) unnamed_addr #10 {
  %2 = load double, ptr %0, align 8, !tbaa !6
  %3 = getelementptr inbounds %struct.V, ptr %0, i64 0, i32 1
  %4 = load ptr, ptr %3, align 8, !tbaa !11
  %5 = load double, ptr %4, align 8, !tbaa !0
  %6 = fmul double %2, %5
  %7 = getelementptr inbounds %struct.V, ptr %0, i64 0, i32 1, i64 2
  %8 = load ptr, ptr %7, align 8, !tbaa !11
  %9 = load double, ptr %8, align 8, !tbaa !0
  %10 = fmul double %6, %9
  ret double %10
}

define internal fastcc void @put_n(ptr noalias nocapture noundef writeonly %0, ptr noalias nocapture noundef readonly %1) unnamed_addr #8 {
  store i64 3, ptr %0, align 8, !tbaa !12
  %3 = load double, ptr %1, align 8, !tbaa !0
  br label %5

4:                                                ; preds = %5
  ret void

5:                                                ; preds = %2, %5
  %6 = phi i64 [ 0, %2 ], [ %8, %5 ]
  %7 = getelementptr inbounds %struct.N, ptr %0, i64 0, i32 1, i64 %6
  store double %3, ptr %7, align 8, !tbaa !0
  %8 = add nuw nsw i64 %6, 1
  %9 = icmp eq i64 %8, 3
  br i1 %9, label %4, label %5
}

define internal fastcc double @get_n(ptr noalias nocapture noundef readonly %0) unnamed_addr #11 {
  %2 = load i64, ptr %0, align 8, !tbaa !12
  %3 = icmp sgt i64 %2, 0
  br i1 %3, label %6, label %4

4:                                                ; preds = %6, %1
  %5 = phi double [ 0.000000e+00, %1 ], [ %11, %6 ]
  ret double %5

6:                                                ; preds = %1, %6
  %7 = phi i64 [ %12, %6 ], [ 0, %1 ]
  %8 = phi double [ %11, %6 ], [ 0.000000e+00, %1 ]
  %9 = getelementptr inbounds %struct.N, ptr %0, i64 0, i32 1, i64 %7
  %10 = load double, ptr %9, align 8, !tbaa !0
  %11 = fadd double %8, %10
  %12 = add nuw nsw i64 %7, 1
  %13 = icmp eq i64 %12, %2
  br i1 %13, label %4, label %6
}

define internal fastcc void @put_m(ptr noalias nocapture noundef writeonly %0, ptr noalias nocapture noundef readonly %1) unnamed_addr #8 {
  %3 = load double, ptr %1, align 8, !tbaa !0
  store double %3, ptr %0, align 8, !tbaa !15
  %4 = getelementptr inbounds %struct.M, ptr %0, i64 0, i32 1
  store i64 3, ptr %4, align 8, !tbaa !17
  br label %6

5:                                                ; preds = %6
  ret void

6:                                                ; preds = %2, %6
  %7 = phi i64 [ 0, %2 ], [ %9, %6 ]
  %8 = getelementptr inbounds %struct.M, ptr %0, i64 0, i32 2, i64 %7
  store double %3, ptr %8, align 8, !tbaa !0
  %9 = add nuw nsw i64 %7, 1
  %10 = icmp eq i64 %9, 3
  br i1 %10, label %5, label %6
}

define internal fastcc double @get_m(ptr noalias nocapture noundef readonly %0) unnamed_addr #11 {
  %2 = load double, ptr %0, align 8, !tbaa !15
  %3 = getelementptr inbounds %struct.M, ptr %0, i64 0, i32 1
  %4 = load i64, ptr %3, align 8, !tbaa !17
  %5 = icmp sgt i64 %4, 0
  br i1 %5, label %8, label %6

6:                                                ; preds = %8, %1
  %7 = phi double [ %2, %1 ], [ %13, %8 ]
  ret double %7

8:                                                ; preds = %1, %8
  %9 = phi i64 [ %14, %8 ], [ 0, %1 ]
  %10 = phi double [ %13, %8 ], [ %2, %1 ]
  %11 = getelementptr inbounds %struct.M, ptr %0, i64 0, i32 2, i64 %9
  %12 = load double, ptr %11, align 8, !tbaa !0
  %13 = fadd double %10, %12
  %14 = add nuw nsw i64 %9, 1
  %15 = icmp eq i64 %14, %4
  br i1 %15, label %6, label %8
}

attributes #0 = { nounwind }
attributes #1 = { nofree nosync nounwind willreturn }
attributes #2 = { nounwind }
attributes #3 = { nofree noinline nosync nounwind }
attributes #4 = { nofree noinline norecurse nosync nounwind willreturn }
attributes #5 = { nofree noinline nosync nounwind }
attributes #6 = { nofree nounwind willreturn }
attributes #7 = { nofree nounwind willreturn }
attributes #8 = { nofree noinline norecurse nosync nounwind }
attributes #9 = { nofree noinline norecurse nosync nounwind willreturn }
attributes #10 = { nofree noinline norecurse nosync nounwind willreturn }
attributes #11 = { nofree noinline norecurse nosync nounwind }
attributes #12 = { nounwind }

!0 = !{!1, !1, i64 0}
!1 = !{!"double", !2, i64 0}
!2 = !{!"omnipotent char", !3, i64 0}
!3 = !{!"Simple C/C++ TBAA"}
!4 = !{!5, !5, i64 0}
!5 = !{!"int", !2, i64 0}
!6 = !{!7, !1, i64 0}
!7 = !{!"V", !1, i64 0, !2, i64 8}
!8 = !{!9, !10, i64 0}
!9 = !{!"U", !10, i64 0, !2, i64 8}
!10 = !{!"any pointer", !2, i64 0}
!11 = !{!10, !10, i64 0}
!12 = !{!13, !14, i64 0}
!13 = !{!"N", !14, i64 0, !2, i64 8}
!14 = !{!"long", !2, i64 0}
!15 = !{!16, !1, i64 0}
!16 = !{!"M", !1, i64 0, !14, i64 8, !2, i64 16}
!17 = !{!16, !14, i64 8}
