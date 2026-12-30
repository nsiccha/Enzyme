; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -S -o %t && %lli %t; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %t -passes="default<O2>" -S -o %t.opt && %lli %t.opt; fi

; Split Forward mode for functions that overwrite an array of numbers with a copy
; of constant memory. The second pass clears the shadow there, or what the array
; held before would still count.
; Made from this C program with clang -O1 -fno-vectorize -fno-slp-vectorize
; -fno-unroll-loops:
;
;   void* malloc(unsigned long); void free(void*); void* memcpy(void*, const void*, unsigned long); void* memmove(void*, const void*, unsigned long);
;   extern int enzyme_dup, enzyme_const, enzyme_width; void* __enzyme_augmentfwd(void*, ...); void __enzyme_fwdsplit(void*, ...);
;   #define R restrict
;   int n = 4;
;   /* An array of the caller is filled, read, overwritten and read again. */
;   static void given(double* R x, double* R w, const double* R c, double* R o) { double s = 0; for (int i = 0; i < n; i++) w[i] = *x * (i + 1); for (int i = 0; i < n; i++) s += w[i]; memcpy(w, c, 8 * n); for (int i = 0; i < n; i++) s += w[i]; *o = s; }
;   static void moved(double* R x, double* R w, const double* R c, double* R o) { double s = 0; for (int i = 0; i < n; i++) w[i] = *x * (i + 1); for (int i = 0; i < n; i++) s += w[i]; memmove(w, c, 8 * n); for (int i = 0; i < n; i++) s += w[i]; *o = s; }
;   /* Memory of the function, and memory of each round of a loop. */
;   static void own(double* R x, double* R w, const double* R c, double* R o) { double s = 0; double* q = malloc(8 * n); for (int i = 0; i < n; i++) q[i] = *x * (i + 1); for (int i = 0; i < n; i++) s += q[i]; memcpy(q, c, 8 * n); for (int i = 0; i < n; i++) s += q[i]; free(q); *o = s; }
;   static void rounds(double* R x, double* R w, const double* R c, double* R o) { double s = 0; for (int k = 1; k < n; k++) { double* q = malloc(8 * k); for (int i = 0; i < k; i++) q[i] = *x; for (int i = 0; i < k; i++) s += q[i]; memcpy(q, c, 8 * k); for (int i = 0; i < k; i++) s += q[i]; free(q); } *o = s; }
;   /* From an array with derivatives. */
;   static void active(double* R x, double* R w, const double* R c, double* R o) { double s = 0, t[4]; for (int i = 0; i < 4; i++) t[i] = 2 * *x; for (int i = 0; i < n; i++) w[i] = *x * (i + 1); for (int i = 0; i < n; i++) s += w[i]; memcpy(w, t, 8 * n); for (int i = 0; i < n; i++) s += w[i]; *o = s; }
;   /* A struct whose pointer is stored after the copy. */
;   struct L { double v[100]; double* p; };
;   static void beside(double* R x, struct L* R a, const double* R c, double* R o) { double s = 0; for (int i = 0; i < n; i++) a->v[i] = *x; for (int i = 0; i < n; i++) s += a->v[i]; memcpy(a->v, c, 8 * n); a->p = x; for (int i = 0; i < n; i++) s += a->v[i]; *o = s * *a->p; }
;   __attribute__((noinline)) static int wrong(double got, double want) { double e = got - want; return e > 1e-9 || -e > 1e-9; }
;   #define TRY(f, X, O, D, code) { double x = X, dx = 1, w[4], dw[4] = {0}, c[4] = {5, 5, 5, 5}, o = 0, od = 0; void* t = __enzyme_augmentfwd((void*)f, enzyme_dup, &x, &dx, enzyme_dup, w, dw, enzyme_const, c, enzyme_dup, &o, &od); if (wrong(o, O)) return code; __enzyme_fwdsplit((void*)f, enzyme_dup, &x, &dx, enzyme_dup, w, dw, enzyme_const, c, enzyme_dup, &o, &od, t); if (wrong(od, D)) return code + 1; }
;   /* Two directions at once. */
;   #define TWO(f, X, D, code) { double x = X, a = 1, b = 2, w[4], wa[4] = {0}, wb[4] = {0}, c[4] = {5, 5, 5, 5}, o = 0, oa = 0, ob = 0; void* t = __enzyme_augmentfwd((void*)f, enzyme_width, 2, enzyme_dup, &x, &a, &b, enzyme_dup, w, wa, wb, enzyme_const, c, enzyme_dup, &o, &oa, &ob); __enzyme_fwdsplit((void*)f, enzyme_width, 2, enzyme_dup, &x, &a, &b, enzyme_dup, w, wa, wb, enzyme_const, c, enzyme_dup, &o, &oa, &ob, t); if (wrong(oa, D) || wrong(ob, 2 * D)) return code; }
;   int main(void) {
;     TRY(given, 3, 50, 10, 1)
;     TRY(moved, 3, 50, 10, 3)
;     TRY(own, 3, 50, 10, 7)
;     TRY(rounds, 3, 48, 6, 9)
;     TRY(active, 3, 54, 18, 11)
;     TWO(given, 3, 10, 13)
;     TWO(own, 3, 10, 14)
;     { static struct L a, da; double x = 3, dx = 1, c[4] = {5, 5, 5, 5}, o = 0, od = 0; void* t = __enzyme_augmentfwd((void*)beside, enzyme_dup, &x, &dx, enzyme_dup, &a, &da, enzyme_const, c, enzyme_dup, &o, &od); __enzyme_fwdsplit((void*)beside, enzyme_dup, &x, &dx, enzyme_dup, &a, &da, enzyme_const, c, enzyme_dup, &o, &od, t); if (wrong(od, 44)) return 15; if (da.p != &dx) return 16; }
;     return 0;
;   }

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

%struct.L = type { [100 x double], ptr }

@n = dso_local global i32 4, align 4
@enzyme_dup = external global i32, align 4
@enzyme_const = external global i32, align 4
@enzyme_width = external global i32, align 4
@main.a = internal global %struct.L zeroinitializer, align 8
@main.da = internal global %struct.L zeroinitializer, align 8
@__const.main.c.7 = private unnamed_addr constant [4 x double] [double 5.000000e+00, double 5.000000e+00, double 5.000000e+00, double 5.000000e+00], align 16

define dso_local i32 @main() #0 {
  %1 = alloca double, align 8
  %2 = alloca double, align 8
  %3 = alloca [4 x double], align 16
  %4 = alloca [4 x double], align 16
  %5 = alloca [4 x double], align 16
  %6 = alloca double, align 8
  %7 = alloca double, align 8
  %8 = alloca double, align 8
  %9 = alloca double, align 8
  %10 = alloca [4 x double], align 16
  %11 = alloca [4 x double], align 16
  %12 = alloca [4 x double], align 16
  %13 = alloca double, align 8
  %14 = alloca double, align 8
  %15 = alloca double, align 8
  %16 = alloca double, align 8
  %17 = alloca [4 x double], align 16
  %18 = alloca [4 x double], align 16
  %19 = alloca [4 x double], align 16
  %20 = alloca double, align 8
  %21 = alloca double, align 8
  %22 = alloca double, align 8
  %23 = alloca double, align 8
  %24 = alloca [4 x double], align 16
  %25 = alloca [4 x double], align 16
  %26 = alloca [4 x double], align 16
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
  %39 = alloca [4 x double], align 16
  %40 = alloca [4 x double], align 16
  %41 = alloca [4 x double], align 16
  %42 = alloca [4 x double], align 16
  %43 = alloca double, align 8
  %44 = alloca double, align 8
  %45 = alloca double, align 8
  %46 = alloca double, align 8
  %47 = alloca double, align 8
  %48 = alloca double, align 8
  %49 = alloca [4 x double], align 16
  %50 = alloca [4 x double], align 16
  %51 = alloca [4 x double], align 16
  %52 = alloca [4 x double], align 16
  %53 = alloca double, align 8
  %54 = alloca double, align 8
  %55 = alloca double, align 8
  %56 = alloca double, align 8
  %57 = alloca double, align 8
  %58 = alloca [4 x double], align 16
  %59 = alloca double, align 8
  %60 = alloca double, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %1) #9
  store double 3.000000e+00, ptr %1, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %2) #9
  store double 1.000000e+00, ptr %2, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %3) #9
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %4) #9
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %4, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %5) #9
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %5, ptr noundef nonnull align 16 dereferenceable(32) @__const.main.c.7, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %6) #9
  store double 0.000000e+00, ptr %6, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %7) #9
  store double 0.000000e+00, ptr %7, align 8, !tbaa !0
  %61 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %62 = load i32, ptr @enzyme_const, align 4, !tbaa !4
  %63 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @given, i32 noundef %61, ptr noundef nonnull %1, ptr noundef nonnull %2, i32 noundef %61, ptr noundef nonnull %3, ptr noundef nonnull %4, i32 noundef %62, ptr noundef nonnull %5, i32 noundef %61, ptr noundef nonnull %6, ptr noundef nonnull %7) #9
  %64 = load double, ptr %6, align 8, !tbaa !0
  %65 = call fastcc i32 @wrong(double noundef %64, double noundef 5.000000e+01)
  %66 = icmp eq i32 %65, 0
  br i1 %66, label %67, label %74

67:                                               ; preds = %0
  %68 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %69 = load i32, ptr @enzyme_const, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @given, i32 noundef %68, ptr noundef nonnull %1, ptr noundef nonnull %2, i32 noundef %68, ptr noundef nonnull %3, ptr noundef nonnull %4, i32 noundef %69, ptr noundef nonnull %5, i32 noundef %68, ptr noundef nonnull %6, ptr noundef nonnull %7, ptr noundef %63) #9
  %70 = load double, ptr %7, align 8, !tbaa !0
  %71 = call fastcc i32 @wrong(double noundef %70, double noundef 1.000000e+01)
  %72 = icmp eq i32 %71, 0
  %73 = select i1 %72, i32 0, i32 2
  br label %74

74:                                               ; preds = %67, %0
  %75 = phi i1 [ false, %0 ], [ %72, %67 ]
  %76 = phi i32 [ 1, %0 ], [ %73, %67 ]
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %7) #9
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %6) #9
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %5) #9
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %4) #9
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %3) #9
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %2) #9
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %1) #9
  br i1 %75, label %77, label %196

77:                                               ; preds = %74
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %8) #9
  store double 3.000000e+00, ptr %8, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %9) #9
  store double 1.000000e+00, ptr %9, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %10) #9
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %11) #9
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %11, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %12) #9
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %12, ptr noundef nonnull align 16 dereferenceable(32) @__const.main.c.7, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %13) #9
  store double 0.000000e+00, ptr %13, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %14) #9
  store double 0.000000e+00, ptr %14, align 8, !tbaa !0
  %78 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %79 = load i32, ptr @enzyme_const, align 4, !tbaa !4
  %80 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @moved, i32 noundef %78, ptr noundef nonnull %8, ptr noundef nonnull %9, i32 noundef %78, ptr noundef nonnull %10, ptr noundef nonnull %11, i32 noundef %79, ptr noundef nonnull %12, i32 noundef %78, ptr noundef nonnull %13, ptr noundef nonnull %14) #9
  %81 = load double, ptr %13, align 8, !tbaa !0
  %82 = call fastcc i32 @wrong(double noundef %81, double noundef 5.000000e+01)
  %83 = icmp eq i32 %82, 0
  br i1 %83, label %84, label %91

84:                                               ; preds = %77
  %85 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %86 = load i32, ptr @enzyme_const, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @moved, i32 noundef %85, ptr noundef nonnull %8, ptr noundef nonnull %9, i32 noundef %85, ptr noundef nonnull %10, ptr noundef nonnull %11, i32 noundef %86, ptr noundef nonnull %12, i32 noundef %85, ptr noundef nonnull %13, ptr noundef nonnull %14, ptr noundef %80) #9
  %87 = load double, ptr %14, align 8, !tbaa !0
  %88 = call fastcc i32 @wrong(double noundef %87, double noundef 1.000000e+01)
  %89 = icmp eq i32 %88, 0
  %90 = select i1 %89, i32 %76, i32 4
  br label %91

91:                                               ; preds = %84, %77
  %92 = phi i1 [ false, %77 ], [ %89, %84 ]
  %93 = phi i32 [ 3, %77 ], [ %90, %84 ]
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %14) #9
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %13) #9
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %12) #9
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %11) #9
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %10) #9
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %9) #9
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %8) #9
  br i1 %92, label %94, label %196

94:                                               ; preds = %91
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %15) #9
  store double 3.000000e+00, ptr %15, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %16) #9
  store double 1.000000e+00, ptr %16, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %17) #9
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %18) #9
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %18, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %19) #9
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %19, ptr noundef nonnull align 16 dereferenceable(32) @__const.main.c.7, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %20) #9
  store double 0.000000e+00, ptr %20, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %21) #9
  store double 0.000000e+00, ptr %21, align 8, !tbaa !0
  %95 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %96 = load i32, ptr @enzyme_const, align 4, !tbaa !4
  %97 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @own, i32 noundef %95, ptr noundef nonnull %15, ptr noundef nonnull %16, i32 noundef %95, ptr noundef nonnull %17, ptr noundef nonnull %18, i32 noundef %96, ptr noundef nonnull %19, i32 noundef %95, ptr noundef nonnull %20, ptr noundef nonnull %21) #9
  %98 = load double, ptr %20, align 8, !tbaa !0
  %99 = call fastcc i32 @wrong(double noundef %98, double noundef 5.000000e+01)
  %100 = icmp eq i32 %99, 0
  br i1 %100, label %101, label %108

101:                                              ; preds = %94
  %102 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %103 = load i32, ptr @enzyme_const, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @own, i32 noundef %102, ptr noundef nonnull %15, ptr noundef nonnull %16, i32 noundef %102, ptr noundef nonnull %17, ptr noundef nonnull %18, i32 noundef %103, ptr noundef nonnull %19, i32 noundef %102, ptr noundef nonnull %20, ptr noundef nonnull %21, ptr noundef %97) #9
  %104 = load double, ptr %21, align 8, !tbaa !0
  %105 = call fastcc i32 @wrong(double noundef %104, double noundef 1.000000e+01)
  %106 = icmp eq i32 %105, 0
  %107 = select i1 %106, i32 %93, i32 8
  br label %108

108:                                              ; preds = %101, %94
  %109 = phi i1 [ false, %94 ], [ %106, %101 ]
  %110 = phi i32 [ 7, %94 ], [ %107, %101 ]
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %21) #9
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %20) #9
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %19) #9
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %18) #9
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %17) #9
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %16) #9
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %15) #9
  br i1 %109, label %111, label %196

111:                                              ; preds = %108
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %22) #9
  store double 3.000000e+00, ptr %22, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %23) #9
  store double 1.000000e+00, ptr %23, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %24) #9
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %25) #9
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %25, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %26) #9
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %26, ptr noundef nonnull align 16 dereferenceable(32) @__const.main.c.7, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %27) #9
  store double 0.000000e+00, ptr %27, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %28) #9
  store double 0.000000e+00, ptr %28, align 8, !tbaa !0
  %112 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %113 = load i32, ptr @enzyme_const, align 4, !tbaa !4
  %114 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @rounds, i32 noundef %112, ptr noundef nonnull %22, ptr noundef nonnull %23, i32 noundef %112, ptr noundef nonnull %24, ptr noundef nonnull %25, i32 noundef %113, ptr noundef nonnull %26, i32 noundef %112, ptr noundef nonnull %27, ptr noundef nonnull %28) #9
  %115 = load double, ptr %27, align 8, !tbaa !0
  %116 = call fastcc i32 @wrong(double noundef %115, double noundef 4.800000e+01)
  %117 = icmp eq i32 %116, 0
  br i1 %117, label %118, label %125

118:                                              ; preds = %111
  %119 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %120 = load i32, ptr @enzyme_const, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @rounds, i32 noundef %119, ptr noundef nonnull %22, ptr noundef nonnull %23, i32 noundef %119, ptr noundef nonnull %24, ptr noundef nonnull %25, i32 noundef %120, ptr noundef nonnull %26, i32 noundef %119, ptr noundef nonnull %27, ptr noundef nonnull %28, ptr noundef %114) #9
  %121 = load double, ptr %28, align 8, !tbaa !0
  %122 = call fastcc i32 @wrong(double noundef %121, double noundef 6.000000e+00)
  %123 = icmp eq i32 %122, 0
  %124 = select i1 %123, i32 %110, i32 10
  br label %125

125:                                              ; preds = %118, %111
  %126 = phi i1 [ false, %111 ], [ %123, %118 ]
  %127 = phi i32 [ 9, %111 ], [ %124, %118 ]
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %28) #9
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %27) #9
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %26) #9
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %25) #9
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %24) #9
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %23) #9
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %22) #9
  br i1 %126, label %128, label %196

128:                                              ; preds = %125
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %29) #9
  store double 3.000000e+00, ptr %29, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %30) #9
  store double 1.000000e+00, ptr %30, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %31) #9
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %32) #9
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %32, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %33) #9
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %33, ptr noundef nonnull align 16 dereferenceable(32) @__const.main.c.7, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %34) #9
  store double 0.000000e+00, ptr %34, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %35) #9
  store double 0.000000e+00, ptr %35, align 8, !tbaa !0
  %129 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %130 = load i32, ptr @enzyme_const, align 4, !tbaa !4
  %131 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @active, i32 noundef %129, ptr noundef nonnull %29, ptr noundef nonnull %30, i32 noundef %129, ptr noundef nonnull %31, ptr noundef nonnull %32, i32 noundef %130, ptr noundef nonnull %33, i32 noundef %129, ptr noundef nonnull %34, ptr noundef nonnull %35) #9
  %132 = load double, ptr %34, align 8, !tbaa !0
  %133 = call fastcc i32 @wrong(double noundef %132, double noundef 5.400000e+01)
  %134 = icmp eq i32 %133, 0
  br i1 %134, label %135, label %142

135:                                              ; preds = %128
  %136 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %137 = load i32, ptr @enzyme_const, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @active, i32 noundef %136, ptr noundef nonnull %29, ptr noundef nonnull %30, i32 noundef %136, ptr noundef nonnull %31, ptr noundef nonnull %32, i32 noundef %137, ptr noundef nonnull %33, i32 noundef %136, ptr noundef nonnull %34, ptr noundef nonnull %35, ptr noundef %131) #9
  %138 = load double, ptr %35, align 8, !tbaa !0
  %139 = call fastcc i32 @wrong(double noundef %138, double noundef 1.800000e+01)
  %140 = icmp eq i32 %139, 0
  %141 = select i1 %140, i32 %127, i32 12
  br label %142

142:                                              ; preds = %135, %128
  %143 = phi i1 [ false, %128 ], [ %140, %135 ]
  %144 = phi i32 [ 11, %128 ], [ %141, %135 ]
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %35) #9
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %34) #9
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %33) #9
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %32) #9
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %31) #9
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %30) #9
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %29) #9
  br i1 %143, label %145, label %196

145:                                              ; preds = %142
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %36) #9
  store double 3.000000e+00, ptr %36, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %37) #9
  store double 1.000000e+00, ptr %37, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %38) #9
  store double 2.000000e+00, ptr %38, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %39) #9
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %40) #9
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %40, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %41) #9
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %41, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %42) #9
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %42, ptr noundef nonnull align 16 dereferenceable(32) @__const.main.c.7, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %43) #9
  store double 0.000000e+00, ptr %43, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %44) #9
  store double 0.000000e+00, ptr %44, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %45) #9
  store double 0.000000e+00, ptr %45, align 8, !tbaa !0
  %146 = load i32, ptr @enzyme_width, align 4, !tbaa !4
  %147 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %148 = load i32, ptr @enzyme_const, align 4, !tbaa !4
  %149 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @given, i32 noundef %146, i32 noundef 2, i32 noundef %147, ptr noundef nonnull %36, ptr noundef nonnull %37, ptr noundef nonnull %38, i32 noundef %147, ptr noundef nonnull %39, ptr noundef nonnull %40, ptr noundef nonnull %41, i32 noundef %148, ptr noundef nonnull %42, i32 noundef %147, ptr noundef nonnull %43, ptr noundef nonnull %44, ptr noundef nonnull %45) #9
  %150 = load i32, ptr @enzyme_width, align 4, !tbaa !4
  %151 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %152 = load i32, ptr @enzyme_const, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @given, i32 noundef %150, i32 noundef 2, i32 noundef %151, ptr noundef nonnull %36, ptr noundef nonnull %37, ptr noundef nonnull %38, i32 noundef %151, ptr noundef nonnull %39, ptr noundef nonnull %40, ptr noundef nonnull %41, i32 noundef %152, ptr noundef nonnull %42, i32 noundef %151, ptr noundef nonnull %43, ptr noundef nonnull %44, ptr noundef nonnull %45, ptr noundef %149) #9
  %153 = load double, ptr %44, align 8, !tbaa !0
  %154 = call fastcc i32 @wrong(double noundef %153, double noundef 1.000000e+01)
  %155 = icmp eq i32 %154, 0
  br i1 %155, label %156, label %161

156:                                              ; preds = %145
  %157 = load double, ptr %45, align 8, !tbaa !0
  %158 = call fastcc i32 @wrong(double noundef %157, double noundef 2.000000e+01)
  %159 = icmp eq i32 %158, 0
  %160 = select i1 %159, i32 %144, i32 13
  br label %161

161:                                              ; preds = %156, %145
  %162 = phi i1 [ false, %145 ], [ %159, %156 ]
  %163 = phi i32 [ 13, %145 ], [ %160, %156 ]
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %45) #9
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %44) #9
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %43) #9
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %42) #9
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %41) #9
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %40) #9
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %39) #9
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %38) #9
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %37) #9
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %36) #9
  br i1 %162, label %164, label %196

164:                                              ; preds = %161
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %46) #9
  store double 3.000000e+00, ptr %46, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %47) #9
  store double 1.000000e+00, ptr %47, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %48) #9
  store double 2.000000e+00, ptr %48, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %49) #9
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %50) #9
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %50, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %51) #9
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %51, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %52) #9
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %52, ptr noundef nonnull align 16 dereferenceable(32) @__const.main.c.7, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %53) #9
  store double 0.000000e+00, ptr %53, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %54) #9
  store double 0.000000e+00, ptr %54, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %55) #9
  store double 0.000000e+00, ptr %55, align 8, !tbaa !0
  %165 = load i32, ptr @enzyme_width, align 4, !tbaa !4
  %166 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %167 = load i32, ptr @enzyme_const, align 4, !tbaa !4
  %168 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @own, i32 noundef %165, i32 noundef 2, i32 noundef %166, ptr noundef nonnull %46, ptr noundef nonnull %47, ptr noundef nonnull %48, i32 noundef %166, ptr noundef nonnull %49, ptr noundef nonnull %50, ptr noundef nonnull %51, i32 noundef %167, ptr noundef nonnull %52, i32 noundef %166, ptr noundef nonnull %53, ptr noundef nonnull %54, ptr noundef nonnull %55) #9
  %169 = load i32, ptr @enzyme_width, align 4, !tbaa !4
  %170 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %171 = load i32, ptr @enzyme_const, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @own, i32 noundef %169, i32 noundef 2, i32 noundef %170, ptr noundef nonnull %46, ptr noundef nonnull %47, ptr noundef nonnull %48, i32 noundef %170, ptr noundef nonnull %49, ptr noundef nonnull %50, ptr noundef nonnull %51, i32 noundef %171, ptr noundef nonnull %52, i32 noundef %170, ptr noundef nonnull %53, ptr noundef nonnull %54, ptr noundef nonnull %55, ptr noundef %168) #9
  %172 = load double, ptr %54, align 8, !tbaa !0
  %173 = call fastcc i32 @wrong(double noundef %172, double noundef 1.000000e+01)
  %174 = icmp eq i32 %173, 0
  br i1 %174, label %175, label %180

175:                                              ; preds = %164
  %176 = load double, ptr %55, align 8, !tbaa !0
  %177 = call fastcc i32 @wrong(double noundef %176, double noundef 2.000000e+01)
  %178 = icmp eq i32 %177, 0
  %179 = select i1 %178, i32 %163, i32 14
  br label %180

180:                                              ; preds = %175, %164
  %181 = phi i1 [ false, %164 ], [ %178, %175 ]
  %182 = phi i32 [ 14, %164 ], [ %179, %175 ]
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %55) #9
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %54) #9
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %53) #9
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %52) #9
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %51) #9
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %50) #9
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %49) #9
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %48) #9
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %47) #9
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %46) #9
  br i1 %181, label %183, label %196

183:                                              ; preds = %180
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %56) #9
  store double 3.000000e+00, ptr %56, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %57) #9
  store double 1.000000e+00, ptr %57, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %58) #9
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %58, ptr noundef nonnull align 16 dereferenceable(32) @__const.main.c.7, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %59) #9
  store double 0.000000e+00, ptr %59, align 8, !tbaa !0
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %60) #9
  store double 0.000000e+00, ptr %60, align 8, !tbaa !0
  %184 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %185 = load i32, ptr @enzyme_const, align 4, !tbaa !4
  %186 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @beside, i32 noundef %184, ptr noundef nonnull %56, ptr noundef nonnull %57, i32 noundef %184, ptr noundef nonnull @main.a, ptr noundef nonnull @main.da, i32 noundef %185, ptr noundef nonnull %58, i32 noundef %184, ptr noundef nonnull %59, ptr noundef nonnull %60) #9
  %187 = load i32, ptr @enzyme_dup, align 4, !tbaa !4
  %188 = load i32, ptr @enzyme_const, align 4, !tbaa !4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @beside, i32 noundef %187, ptr noundef nonnull %56, ptr noundef nonnull %57, i32 noundef %187, ptr noundef nonnull @main.a, ptr noundef nonnull @main.da, i32 noundef %188, ptr noundef nonnull %58, i32 noundef %187, ptr noundef nonnull %59, ptr noundef nonnull %60, ptr noundef %186) #9
  %189 = load double, ptr %60, align 8, !tbaa !0
  %190 = call fastcc i32 @wrong(double noundef %189, double noundef 4.400000e+01)
  %191 = icmp eq i32 %190, 0
  %192 = load ptr, ptr getelementptr inbounds (%struct.L, ptr @main.da, i64 0, i32 1), align 8
  %193 = icmp eq ptr %192, %57
  %194 = select i1 %193, i32 0, i32 16
  %195 = select i1 %191, i32 %194, i32 15
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %60) #9
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %59) #9
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %58) #9
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %57) #9
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %56) #9
  br label %196

196:                                              ; preds = %183, %180, %161, %142, %125, %108, %91, %74
  %197 = phi i32 [ %76, %74 ], [ %93, %91 ], [ %110, %108 ], [ %127, %125 ], [ %144, %142 ], [ %163, %161 ], [ %182, %180 ], [ %195, %183 ]
  ret i32 %197
}

declare void @llvm.lifetime.start.p0(i64 immarg, ptr nocapture) #1

declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg) #2

declare void @llvm.memcpy.p0.p0.i64(ptr noalias nocapture writeonly, ptr noalias nocapture readonly, i64, i1 immarg) #3

declare ptr @__enzyme_augmentfwd(ptr noundef, ...) #4

define internal void @given(ptr noalias nocapture noundef readonly %0, ptr noalias nocapture noundef %1, ptr noalias nocapture noundef readonly %2, ptr noalias nocapture noundef writeonly %3) #5 {
  %5 = load i32, ptr @n, align 4, !tbaa !4
  %6 = icmp sgt i32 %5, 0
  br i1 %6, label %7, label %10

7:                                                ; preds = %4
  %8 = load double, ptr %0, align 8, !tbaa !0
  %9 = zext i32 %5 to i64
  br label %14

10:                                               ; preds = %14, %4
  %11 = icmp sgt i32 %5, 0
  br i1 %11, label %12, label %22

12:                                               ; preds = %10
  %13 = zext i32 %5 to i64
  br label %29

14:                                               ; preds = %7, %14
  %15 = phi i64 [ 0, %7 ], [ %16, %14 ]
  %16 = add nuw nsw i64 %15, 1
  %17 = trunc i64 %16 to i32
  %18 = sitofp i32 %17 to double
  %19 = fmul double %8, %18
  %20 = getelementptr inbounds double, ptr %1, i64 %15
  store double %19, ptr %20, align 8, !tbaa !0
  %21 = icmp eq i64 %16, %9
  br i1 %21, label %10, label %14

22:                                               ; preds = %29, %10
  %23 = phi double [ 0.000000e+00, %10 ], [ %34, %29 ]
  %24 = shl nsw i32 %5, 3
  %25 = sext i32 %24 to i64
  tail call void @llvm.memcpy.p0.p0.i64(ptr align 8 %1, ptr align 8 %2, i64 %25, i1 false)
  %26 = icmp sgt i32 %5, 0
  br i1 %26, label %27, label %37

27:                                               ; preds = %22
  %28 = zext i32 %5 to i64
  br label %39

29:                                               ; preds = %12, %29
  %30 = phi i64 [ 0, %12 ], [ %35, %29 ]
  %31 = phi double [ 0.000000e+00, %12 ], [ %34, %29 ]
  %32 = getelementptr inbounds double, ptr %1, i64 %30
  %33 = load double, ptr %32, align 8, !tbaa !0
  %34 = fadd double %31, %33
  %35 = add nuw nsw i64 %30, 1
  %36 = icmp eq i64 %35, %13
  br i1 %36, label %22, label %29

37:                                               ; preds = %39, %22
  %38 = phi double [ %23, %22 ], [ %44, %39 ]
  store double %38, ptr %3, align 8, !tbaa !0
  ret void

39:                                               ; preds = %27, %39
  %40 = phi i64 [ 0, %27 ], [ %45, %39 ]
  %41 = phi double [ %23, %27 ], [ %44, %39 ]
  %42 = getelementptr inbounds double, ptr %1, i64 %40
  %43 = load double, ptr %42, align 8, !tbaa !0
  %44 = fadd double %41, %43
  %45 = add nuw nsw i64 %40, 1
  %46 = icmp eq i64 %45, %28
  br i1 %46, label %37, label %39
}

define internal fastcc i32 @wrong(double noundef %0, double noundef %1) unnamed_addr #6 {
  %3 = fsub double %0, %1
  %4 = fcmp ogt double %3, 1.000000e-09
  %5 = fcmp olt double %3, -1.000000e-09
  %6 = or i1 %4, %5
  %7 = zext i1 %6 to i32
  ret i32 %7
}

declare void @__enzyme_fwdsplit(ptr noundef, ...) #4

declare void @llvm.lifetime.end.p0(i64 immarg, ptr nocapture) #1

define internal void @moved(ptr noalias nocapture noundef readonly %0, ptr noalias nocapture noundef %1, ptr noalias nocapture noundef readonly %2, ptr noalias nocapture noundef writeonly %3) #5 {
  %5 = load i32, ptr @n, align 4, !tbaa !4
  %6 = icmp sgt i32 %5, 0
  br i1 %6, label %7, label %10

7:                                                ; preds = %4
  %8 = load double, ptr %0, align 8, !tbaa !0
  %9 = zext i32 %5 to i64
  br label %14

10:                                               ; preds = %14, %4
  %11 = icmp sgt i32 %5, 0
  br i1 %11, label %12, label %22

12:                                               ; preds = %10
  %13 = zext i32 %5 to i64
  br label %29

14:                                               ; preds = %7, %14
  %15 = phi i64 [ 0, %7 ], [ %16, %14 ]
  %16 = add nuw nsw i64 %15, 1
  %17 = trunc i64 %16 to i32
  %18 = sitofp i32 %17 to double
  %19 = fmul double %8, %18
  %20 = getelementptr inbounds double, ptr %1, i64 %15
  store double %19, ptr %20, align 8, !tbaa !0
  %21 = icmp eq i64 %16, %9
  br i1 %21, label %10, label %14

22:                                               ; preds = %29, %10
  %23 = phi double [ 0.000000e+00, %10 ], [ %34, %29 ]
  %24 = shl nsw i32 %5, 3
  %25 = sext i32 %24 to i64
  tail call void @llvm.memcpy.p0.p0.i64(ptr align 8 %1, ptr align 8 %2, i64 %25, i1 false)
  %26 = icmp sgt i32 %5, 0
  br i1 %26, label %27, label %37

27:                                               ; preds = %22
  %28 = zext i32 %5 to i64
  br label %39

29:                                               ; preds = %12, %29
  %30 = phi i64 [ 0, %12 ], [ %35, %29 ]
  %31 = phi double [ 0.000000e+00, %12 ], [ %34, %29 ]
  %32 = getelementptr inbounds double, ptr %1, i64 %30
  %33 = load double, ptr %32, align 8, !tbaa !0
  %34 = fadd double %31, %33
  %35 = add nuw nsw i64 %30, 1
  %36 = icmp eq i64 %35, %13
  br i1 %36, label %22, label %29

37:                                               ; preds = %39, %22
  %38 = phi double [ %23, %22 ], [ %44, %39 ]
  store double %38, ptr %3, align 8, !tbaa !0
  ret void

39:                                               ; preds = %27, %39
  %40 = phi i64 [ 0, %27 ], [ %45, %39 ]
  %41 = phi double [ %23, %27 ], [ %44, %39 ]
  %42 = getelementptr inbounds double, ptr %1, i64 %40
  %43 = load double, ptr %42, align 8, !tbaa !0
  %44 = fadd double %41, %43
  %45 = add nuw nsw i64 %40, 1
  %46 = icmp eq i64 %45, %28
  br i1 %46, label %37, label %39
}

define internal void @own(ptr noalias nocapture noundef readonly %0, ptr noalias nocapture readnone %1, ptr noalias nocapture noundef readonly %2, ptr noalias nocapture noundef writeonly %3) #0 {
  %5 = load i32, ptr @n, align 4, !tbaa !4
  %6 = shl nsw i32 %5, 3
  %7 = sext i32 %6 to i64
  %8 = tail call ptr @malloc(i64 noundef %7) #10
  %9 = icmp sgt i32 %5, 0
  br i1 %9, label %10, label %13

10:                                               ; preds = %4
  %11 = load double, ptr %0, align 8, !tbaa !0
  %12 = zext i32 %5 to i64
  br label %17

13:                                               ; preds = %17, %4
  %14 = icmp sgt i32 %5, 0
  br i1 %14, label %15, label %25

15:                                               ; preds = %13
  %16 = zext i32 %5 to i64
  br label %30

17:                                               ; preds = %10, %17
  %18 = phi i64 [ 0, %10 ], [ %19, %17 ]
  %19 = add nuw nsw i64 %18, 1
  %20 = trunc i64 %19 to i32
  %21 = sitofp i32 %20 to double
  %22 = fmul double %11, %21
  %23 = getelementptr inbounds double, ptr %8, i64 %18
  store double %22, ptr %23, align 8, !tbaa !0
  %24 = icmp eq i64 %19, %12
  br i1 %24, label %13, label %17

25:                                               ; preds = %30, %13
  %26 = phi double [ 0.000000e+00, %13 ], [ %35, %30 ]
  tail call void @llvm.memcpy.p0.p0.i64(ptr align 8 %8, ptr align 8 %2, i64 %7, i1 false)
  %27 = icmp sgt i32 %5, 0
  br i1 %27, label %28, label %38

28:                                               ; preds = %25
  %29 = zext i32 %5 to i64
  br label %40

30:                                               ; preds = %15, %30
  %31 = phi i64 [ 0, %15 ], [ %36, %30 ]
  %32 = phi double [ 0.000000e+00, %15 ], [ %35, %30 ]
  %33 = getelementptr inbounds double, ptr %8, i64 %31
  %34 = load double, ptr %33, align 8, !tbaa !0
  %35 = fadd double %32, %34
  %36 = add nuw nsw i64 %31, 1
  %37 = icmp eq i64 %36, %16
  br i1 %37, label %25, label %30

38:                                               ; preds = %40, %25
  %39 = phi double [ %26, %25 ], [ %45, %40 ]
  tail call void @free(ptr noundef %8)
  store double %39, ptr %3, align 8, !tbaa !0
  ret void

40:                                               ; preds = %28, %40
  %41 = phi i64 [ 0, %28 ], [ %46, %40 ]
  %42 = phi double [ %26, %28 ], [ %45, %40 ]
  %43 = getelementptr inbounds double, ptr %8, i64 %41
  %44 = load double, ptr %43, align 8, !tbaa !0
  %45 = fadd double %42, %44
  %46 = add nuw nsw i64 %41, 1
  %47 = icmp eq i64 %46, %29
  br i1 %47, label %38, label %40
}

define internal void @rounds(ptr noalias nocapture noundef readonly %0, ptr noalias nocapture readnone %1, ptr noalias nocapture noundef readonly %2, ptr noalias nocapture noundef writeonly %3) #0 {
  %5 = load i32, ptr @n, align 4, !tbaa !4
  %6 = icmp sgt i32 %5, 1
  br i1 %6, label %7, label %10

7:                                                ; preds = %4
  %8 = load double, ptr %0, align 8, !tbaa !0
  %9 = zext i32 %5 to i64
  br label %12

10:                                               ; preds = %31, %4
  %11 = phi double [ 0.000000e+00, %4 ], [ %39, %31 ]
  store double %11, ptr %3, align 8, !tbaa !0
  ret void

12:                                               ; preds = %7, %31
  %13 = phi i64 [ 1, %7 ], [ %32, %31 ]
  %14 = phi double [ 0.000000e+00, %7 ], [ %39, %31 ]
  %15 = shl nsw i64 %13, 3
  %16 = tail call ptr @malloc(i64 noundef %15) #10
  br label %17

17:                                               ; preds = %12, %17
  %18 = phi i64 [ 0, %12 ], [ %20, %17 ]
  %19 = getelementptr inbounds double, ptr %16, i64 %18
  store double %8, ptr %19, align 8, !tbaa !0
  %20 = add nuw nsw i64 %18, 1
  %21 = icmp eq i64 %20, %13
  br i1 %21, label %23, label %17

22:                                               ; preds = %23
  tail call void @llvm.memcpy.p0.p0.i64(ptr align 8 %16, ptr align 8 %2, i64 %15, i1 false)
  br label %34

23:                                               ; preds = %17, %23
  %24 = phi i64 [ %29, %23 ], [ 0, %17 ]
  %25 = phi double [ %28, %23 ], [ %14, %17 ]
  %26 = getelementptr inbounds double, ptr %16, i64 %24
  %27 = load double, ptr %26, align 8, !tbaa !0
  %28 = fadd double %25, %27
  %29 = add nuw nsw i64 %24, 1
  %30 = icmp eq i64 %29, %13
  br i1 %30, label %22, label %23

31:                                               ; preds = %34
  tail call void @free(ptr noundef %16)
  %32 = add nuw nsw i64 %13, 1
  %33 = icmp eq i64 %32, %9
  br i1 %33, label %10, label %12

34:                                               ; preds = %22, %34
  %35 = phi i64 [ 0, %22 ], [ %40, %34 ]
  %36 = phi double [ %28, %22 ], [ %39, %34 ]
  %37 = getelementptr inbounds double, ptr %16, i64 %35
  %38 = load double, ptr %37, align 8, !tbaa !0
  %39 = fadd double %36, %38
  %40 = add nuw nsw i64 %35, 1
  %41 = icmp eq i64 %40, %13
  br i1 %41, label %31, label %34
}

define internal void @active(ptr noalias nocapture noundef readonly %0, ptr noalias nocapture noundef %1, ptr noalias nocapture readnone %2, ptr noalias nocapture noundef writeonly %3) #5 {
  %5 = alloca [4 x double], align 16
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %5) #9
  %6 = load double, ptr %0, align 8, !tbaa !0
  %7 = fmul double %6, 2.000000e+00
  br label %14

8:                                                ; preds = %14
  %9 = load i32, ptr @n, align 4, !tbaa !4
  %10 = icmp sgt i32 %9, 0
  br i1 %10, label %11, label %19

11:                                               ; preds = %8
  %12 = load double, ptr %0, align 8, !tbaa !0
  %13 = zext i32 %9 to i64
  br label %23

14:                                               ; preds = %4, %14
  %15 = phi i64 [ 0, %4 ], [ %17, %14 ]
  %16 = getelementptr inbounds [4 x double], ptr %5, i64 0, i64 %15
  store double %7, ptr %16, align 8, !tbaa !0
  %17 = add nuw nsw i64 %15, 1
  %18 = icmp eq i64 %17, 4
  br i1 %18, label %8, label %14

19:                                               ; preds = %23, %8
  %20 = icmp sgt i32 %9, 0
  br i1 %20, label %21, label %31

21:                                               ; preds = %19
  %22 = zext i32 %9 to i64
  br label %38

23:                                               ; preds = %11, %23
  %24 = phi i64 [ 0, %11 ], [ %25, %23 ]
  %25 = add nuw nsw i64 %24, 1
  %26 = trunc i64 %25 to i32
  %27 = sitofp i32 %26 to double
  %28 = fmul double %12, %27
  %29 = getelementptr inbounds double, ptr %1, i64 %24
  store double %28, ptr %29, align 8, !tbaa !0
  %30 = icmp eq i64 %25, %13
  br i1 %30, label %19, label %23

31:                                               ; preds = %38, %19
  %32 = phi double [ 0.000000e+00, %19 ], [ %43, %38 ]
  %33 = shl nsw i32 %9, 3
  %34 = sext i32 %33 to i64
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %1, ptr nonnull align 16 %5, i64 %34, i1 false)
  %35 = icmp sgt i32 %9, 0
  br i1 %35, label %36, label %46

36:                                               ; preds = %31
  %37 = zext i32 %9 to i64
  br label %48

38:                                               ; preds = %21, %38
  %39 = phi i64 [ 0, %21 ], [ %44, %38 ]
  %40 = phi double [ 0.000000e+00, %21 ], [ %43, %38 ]
  %41 = getelementptr inbounds double, ptr %1, i64 %39
  %42 = load double, ptr %41, align 8, !tbaa !0
  %43 = fadd double %40, %42
  %44 = add nuw nsw i64 %39, 1
  %45 = icmp eq i64 %44, %22
  br i1 %45, label %31, label %38

46:                                               ; preds = %48, %31
  %47 = phi double [ %32, %31 ], [ %53, %48 ]
  store double %47, ptr %3, align 8, !tbaa !0
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %5) #9
  ret void

48:                                               ; preds = %36, %48
  %49 = phi i64 [ 0, %36 ], [ %54, %48 ]
  %50 = phi double [ %32, %36 ], [ %53, %48 ]
  %51 = getelementptr inbounds double, ptr %1, i64 %49
  %52 = load double, ptr %51, align 8, !tbaa !0
  %53 = fadd double %50, %52
  %54 = add nuw nsw i64 %49, 1
  %55 = icmp eq i64 %54, %37
  br i1 %55, label %46, label %48
}

define internal void @beside(ptr noalias noundef %0, ptr noalias nocapture noundef %1, ptr noalias nocapture noundef readonly %2, ptr noalias nocapture noundef writeonly %3) #5 {
  %5 = load i32, ptr @n, align 4, !tbaa !4
  %6 = icmp sgt i32 %5, 0
  br i1 %6, label %7, label %10

7:                                                ; preds = %4
  %8 = load double, ptr %0, align 8, !tbaa !0
  %9 = zext i32 %5 to i64
  br label %14

10:                                               ; preds = %14, %4
  %11 = icmp sgt i32 %5, 0
  br i1 %11, label %12, label %19

12:                                               ; preds = %10
  %13 = zext i32 %5 to i64
  br label %27

14:                                               ; preds = %7, %14
  %15 = phi i64 [ 0, %7 ], [ %17, %14 ]
  %16 = getelementptr inbounds [100 x double], ptr %1, i64 0, i64 %15
  store double %8, ptr %16, align 8, !tbaa !0
  %17 = add nuw nsw i64 %15, 1
  %18 = icmp eq i64 %17, %9
  br i1 %18, label %10, label %14

19:                                               ; preds = %27, %10
  %20 = phi double [ 0.000000e+00, %10 ], [ %32, %27 ]
  %21 = shl nsw i32 %5, 3
  %22 = sext i32 %21 to i64
  tail call void @llvm.memcpy.p0.p0.i64(ptr align 8 %1, ptr align 8 %2, i64 %22, i1 false)
  %23 = getelementptr inbounds %struct.L, ptr %1, i64 0, i32 1
  store ptr %0, ptr %23, align 8, !tbaa !6
  %24 = icmp sgt i32 %5, 0
  br i1 %24, label %25, label %35

25:                                               ; preds = %19
  %26 = zext i32 %5 to i64
  br label %39

27:                                               ; preds = %12, %27
  %28 = phi i64 [ 0, %12 ], [ %33, %27 ]
  %29 = phi double [ 0.000000e+00, %12 ], [ %32, %27 ]
  %30 = getelementptr inbounds [100 x double], ptr %1, i64 0, i64 %28
  %31 = load double, ptr %30, align 8, !tbaa !0
  %32 = fadd double %29, %31
  %33 = add nuw nsw i64 %28, 1
  %34 = icmp eq i64 %33, %13
  br i1 %34, label %19, label %27

35:                                               ; preds = %39, %19
  %36 = phi double [ %20, %19 ], [ %44, %39 ]
  %37 = load double, ptr %0, align 8, !tbaa !0
  %38 = fmul double %36, %37
  store double %38, ptr %3, align 8, !tbaa !0
  ret void

39:                                               ; preds = %25, %39
  %40 = phi i64 [ 0, %25 ], [ %45, %39 ]
  %41 = phi double [ %20, %25 ], [ %44, %39 ]
  %42 = getelementptr inbounds [100 x double], ptr %1, i64 0, i64 %40
  %43 = load double, ptr %42, align 8, !tbaa !0
  %44 = fadd double %41, %43
  %45 = add nuw nsw i64 %40, 1
  %46 = icmp eq i64 %45, %26
  br i1 %46, label %35, label %39
}

declare noalias noundef ptr @malloc(i64 noundef) #7

declare void @free(ptr allocptr nocapture noundef) #8

attributes #0 = { nounwind }
attributes #1 = { nofree nosync nounwind willreturn }
attributes #2 = { nofree nounwind willreturn }
attributes #3 = { nofree nounwind willreturn }
attributes #4 = { nounwind }
attributes #5 = { nofree nosync nounwind }
attributes #6 = { nofree noinline norecurse nosync nounwind willreturn }
attributes #7 = { nofree nounwind willreturn allockind("alloc,uninitialized") allocsize(0) "alloc-family"="malloc" }
attributes #8 = { nounwind willreturn allockind("free") "alloc-family"="malloc" }
attributes #9 = { nounwind }
attributes #10 = { allocsize(0) }

!0 = !{!1, !1, i64 0}
!1 = !{!"double", !2, i64 0}
!2 = !{!"omnipotent char", !3, i64 0}
!3 = !{!"Simple C/C++ TBAA"}
!4 = !{!5, !5, i64 0}
!5 = !{!"int", !2, i64 0}
!6 = !{!7, !8, i64 800}
!7 = !{!"L", !2, i64 0, !8, i64 800}
!8 = !{!"any pointer", !2, i64 0}
