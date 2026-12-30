; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -S -o %t && %lli %t; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %t -passes="default<O2>" -S -o %t.opt && %lli %t.opt; fi

; Split Forward mode for functions that allocate memory in a loop and use it
; there, not in a function that the loop calls (heap-run.ll). The second pass
; makes the shadow in each round, where the program makes the allocation.
; Made from this C program with clang -O1 -fno-vectorize -fno-slp-vectorize
; -fno-unroll-loops. clang had merged the two calls of free in @frees, which are
; two again here.
;
;   void* malloc(unsigned long); void free(void*); void* memset(void*, int, unsigned long);
;   extern int enzyme_dup; void* __enzyme_augmentfwd(void*, ...); void __enzyme_fwdsplit(void*, ...);
;   #define R restrict
;   int n = 4, two = 2;
;   /* The loop itself reads the memory. */
;   static void loop(double* R x, double* R o) { double s = 0; for (int k = 1; k < n; k++) { double* m = malloc(8 * k); for (int i = 0; i < k; i++) m[i] = *x * (i + 1); for (int i = 0; i < k; i++) s += m[i] * m[i]; free(m); } *o = s; }
;   /* A loop in a loop, both with memory of their own. */
;   static void nest(double* R x, double* R o) { double s = 0; for (int j = 1; j <= two; j++) { double* p = malloc(8 * j); for (int i = 0; i < j; i++) p[i] = *x * j; for (int k = 1; k < n; k++) { double* m = malloc(8 * k); for (int i = 0; i < k; i++) m[i] = p[i % j] * (i + 1); for (int i = 0; i < k; i++) s += m[i] * m[i]; free(m); } free(p); } *o = s; }
;   /* Only some rounds have memory. */
;   static void some(double* R x, double* R o) { double s = 0; for (int k = 1; k < n; k++) { if (k != two) { double* m = malloc(8 * k); for (int i = 0; i < k; i++) m[i] = *x * (i + 1); for (int i = 0; i < k; i++) s += m[i] * m[i]; free(m); } else s += *x * *x; } *o = s; }
;   /* It is freed in two places. */
;   static void frees(double* R x, double* R o) { double s = 0; for (int k = 1; k < n; k++) { double* m = malloc(8 * k); for (int i = 0; i < k; i++) m[i] = *x; if (k == two) { s += m[k - 1]; free(m); } else { s += m[k - 1] * m[0]; free(m); } } *o = s; }
;   /* Partly filled with zeros. */
;   static void zeros(double* R x, double* R o) { double s = 0; for (int k = 1; k < n; k++) { double* m = malloc(8 * k); memset(m, 0, 8 * k); m[0] = *x; for (int i = 0; i < k; i++) s += m[i] * m[i]; free(m); } *o = s; }
;   /* It holds a pointer to other memory. */
;   static void pointer(double* R x, double* R o) { double s = 0; for (int k = 1; k < n; k++) { double** p = malloc(8 * k); double* m = malloc(8 * k); for (int i = 0; i < k; i++) { m[i] = *x * (i + 1); p[i] = m + i; } for (int i = 0; i < k; i++) s += *p[i] * *p[i]; free(p); free(m); } *o = s; }
;   __attribute__((noinline)) static int wrong(double got, double want) { double e = got - want; return e > 1e-9 * want || -e > 1e-9 * want; }
;   #define TRY(f, X, O, D, code) { double x = X, dx = 1, o = 0, od = 0; void* t = __enzyme_augmentfwd((void*)f, enzyme_dup, &x, &dx, enzyme_dup, &o, &od); if (wrong(o, O)) return code; __enzyme_fwdsplit((void*)f, enzyme_dup, &x, &dx, enzyme_dup, &o, &od, t); if (wrong(od, D)) return code + 1; }
;   int main(void) {
;     TRY(loop, 3, 180, 120, 1)
;     TRY(nest, 3, 900, 600, 3)
;     TRY(some, 3, 144, 96, 5)
;     TRY(frees, 3, 21, 13, 7)
;     TRY(zeros, 3, 27, 18, 9)
;     TRY(pointer, 3, 180, 120, 11)
;     return 0;
;   }

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

@n = dso_local global i32 4, align 4
@two = dso_local global i32 2, align 4
@enzyme_dup = external global i32, align 4

; Function Attrs: nounwind uwtable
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
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %1) #8
  store double 3.000000e+00, ptr %1, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %2) #8
  store double 1.000000e+00, ptr %2, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %3) #8
  store double 0.000000e+00, ptr %3, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %4) #8
  store double 0.000000e+00, ptr %4, align 8
  %25 = load i32, ptr @enzyme_dup, align 4
  %26 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @loop, i32 noundef %25, ptr noundef nonnull %1, ptr noundef nonnull %2, i32 noundef %25, ptr noundef nonnull %3, ptr noundef nonnull %4) #8
  %27 = load double, ptr %3, align 8
  %28 = call fastcc i32 @wrong(double noundef %27, double noundef 1.800000e+02)
  %29 = icmp eq i32 %28, 0
  br i1 %29, label %30, label %36

30:                                               ; preds = %0
  %31 = load i32, ptr @enzyme_dup, align 4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @loop, i32 noundef %31, ptr noundef nonnull %1, ptr noundef nonnull %2, i32 noundef %31, ptr noundef nonnull %3, ptr noundef nonnull %4, ptr noundef %26) #8
  %32 = load double, ptr %4, align 8
  %33 = call fastcc i32 @wrong(double noundef %32, double noundef 1.200000e+02)
  %34 = icmp eq i32 %33, 0
  %35 = select i1 %34, i32 0, i32 2
  br label %36

36:                                               ; preds = %30, %0
  %37 = phi i1 [ false, %0 ], [ %34, %30 ]
  %38 = phi i32 [ 1, %0 ], [ %35, %30 ]
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %4) #8
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %3) #8
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %2) #8
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %1) #8
  br i1 %37, label %39, label %113

39:                                               ; preds = %36
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %5) #8
  store double 3.000000e+00, ptr %5, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %6) #8
  store double 1.000000e+00, ptr %6, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %7) #8
  store double 0.000000e+00, ptr %7, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %8) #8
  store double 0.000000e+00, ptr %8, align 8
  %40 = load i32, ptr @enzyme_dup, align 4
  %41 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @nest, i32 noundef %40, ptr noundef nonnull %5, ptr noundef nonnull %6, i32 noundef %40, ptr noundef nonnull %7, ptr noundef nonnull %8) #8
  %42 = load double, ptr %7, align 8
  %43 = call fastcc i32 @wrong(double noundef %42, double noundef 9.000000e+02)
  %44 = icmp eq i32 %43, 0
  br i1 %44, label %45, label %51

45:                                               ; preds = %39
  %46 = load i32, ptr @enzyme_dup, align 4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @nest, i32 noundef %46, ptr noundef nonnull %5, ptr noundef nonnull %6, i32 noundef %46, ptr noundef nonnull %7, ptr noundef nonnull %8, ptr noundef %41) #8
  %47 = load double, ptr %8, align 8
  %48 = call fastcc i32 @wrong(double noundef %47, double noundef 6.000000e+02)
  %49 = icmp eq i32 %48, 0
  %50 = select i1 %49, i32 %38, i32 4
  br label %51

51:                                               ; preds = %45, %39
  %52 = phi i1 [ false, %39 ], [ %49, %45 ]
  %53 = phi i32 [ 3, %39 ], [ %50, %45 ]
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %8) #8
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %7) #8
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %6) #8
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %5) #8
  br i1 %52, label %54, label %113

54:                                               ; preds = %51
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %9) #8
  store double 3.000000e+00, ptr %9, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %10) #8
  store double 1.000000e+00, ptr %10, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %11) #8
  store double 0.000000e+00, ptr %11, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %12) #8
  store double 0.000000e+00, ptr %12, align 8
  %55 = load i32, ptr @enzyme_dup, align 4
  %56 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @some, i32 noundef %55, ptr noundef nonnull %9, ptr noundef nonnull %10, i32 noundef %55, ptr noundef nonnull %11, ptr noundef nonnull %12) #8
  %57 = load double, ptr %11, align 8
  %58 = call fastcc i32 @wrong(double noundef %57, double noundef 1.440000e+02)
  %59 = icmp eq i32 %58, 0
  br i1 %59, label %60, label %66

60:                                               ; preds = %54
  %61 = load i32, ptr @enzyme_dup, align 4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @some, i32 noundef %61, ptr noundef nonnull %9, ptr noundef nonnull %10, i32 noundef %61, ptr noundef nonnull %11, ptr noundef nonnull %12, ptr noundef %56) #8
  %62 = load double, ptr %12, align 8
  %63 = call fastcc i32 @wrong(double noundef %62, double noundef 9.600000e+01)
  %64 = icmp eq i32 %63, 0
  %65 = select i1 %64, i32 %53, i32 6
  br label %66

66:                                               ; preds = %60, %54
  %67 = phi i1 [ false, %54 ], [ %64, %60 ]
  %68 = phi i32 [ 5, %54 ], [ %65, %60 ]
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %12) #8
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %11) #8
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %10) #8
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %9) #8
  br i1 %67, label %69, label %113

69:                                               ; preds = %66
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %13) #8
  store double 3.000000e+00, ptr %13, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %14) #8
  store double 1.000000e+00, ptr %14, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %15) #8
  store double 0.000000e+00, ptr %15, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %16) #8
  store double 0.000000e+00, ptr %16, align 8
  %70 = load i32, ptr @enzyme_dup, align 4
  %71 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @frees, i32 noundef %70, ptr noundef nonnull %13, ptr noundef nonnull %14, i32 noundef %70, ptr noundef nonnull %15, ptr noundef nonnull %16) #8
  %72 = load double, ptr %15, align 8
  %73 = call fastcc i32 @wrong(double noundef %72, double noundef 2.100000e+01)
  %74 = icmp eq i32 %73, 0
  br i1 %74, label %75, label %81

75:                                               ; preds = %69
  %76 = load i32, ptr @enzyme_dup, align 4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @frees, i32 noundef %76, ptr noundef nonnull %13, ptr noundef nonnull %14, i32 noundef %76, ptr noundef nonnull %15, ptr noundef nonnull %16, ptr noundef %71) #8
  %77 = load double, ptr %16, align 8
  %78 = call fastcc i32 @wrong(double noundef %77, double noundef 1.300000e+01)
  %79 = icmp eq i32 %78, 0
  %80 = select i1 %79, i32 %68, i32 8
  br label %81

81:                                               ; preds = %75, %69
  %82 = phi i1 [ false, %69 ], [ %79, %75 ]
  %83 = phi i32 [ 7, %69 ], [ %80, %75 ]
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %16) #8
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %15) #8
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %14) #8
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %13) #8
  br i1 %82, label %84, label %113

84:                                               ; preds = %81
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %17) #8
  store double 3.000000e+00, ptr %17, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %18) #8
  store double 1.000000e+00, ptr %18, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %19) #8
  store double 0.000000e+00, ptr %19, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %20) #8
  store double 0.000000e+00, ptr %20, align 8
  %85 = load i32, ptr @enzyme_dup, align 4
  %86 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @zeros, i32 noundef %85, ptr noundef nonnull %17, ptr noundef nonnull %18, i32 noundef %85, ptr noundef nonnull %19, ptr noundef nonnull %20) #8
  %87 = load double, ptr %19, align 8
  %88 = call fastcc i32 @wrong(double noundef %87, double noundef 2.700000e+01)
  %89 = icmp eq i32 %88, 0
  br i1 %89, label %90, label %96

90:                                               ; preds = %84
  %91 = load i32, ptr @enzyme_dup, align 4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @zeros, i32 noundef %91, ptr noundef nonnull %17, ptr noundef nonnull %18, i32 noundef %91, ptr noundef nonnull %19, ptr noundef nonnull %20, ptr noundef %86) #8
  %92 = load double, ptr %20, align 8
  %93 = call fastcc i32 @wrong(double noundef %92, double noundef 1.800000e+01)
  %94 = icmp eq i32 %93, 0
  %95 = select i1 %94, i32 %83, i32 10
  br label %96

96:                                               ; preds = %90, %84
  %97 = phi i1 [ false, %84 ], [ %94, %90 ]
  %98 = phi i32 [ 9, %84 ], [ %95, %90 ]
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %20) #8
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %19) #8
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %18) #8
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %17) #8
  br i1 %97, label %99, label %113

99:                                               ; preds = %96
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %21) #8
  store double 3.000000e+00, ptr %21, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %22) #8
  store double 1.000000e+00, ptr %22, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %23) #8
  store double 0.000000e+00, ptr %23, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %24) #8
  store double 0.000000e+00, ptr %24, align 8
  %100 = load i32, ptr @enzyme_dup, align 4
  %101 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @pointer, i32 noundef %100, ptr noundef nonnull %21, ptr noundef nonnull %22, i32 noundef %100, ptr noundef nonnull %23, ptr noundef nonnull %24) #8
  %102 = load double, ptr %23, align 8
  %103 = call fastcc i32 @wrong(double noundef %102, double noundef 1.800000e+02)
  %104 = icmp eq i32 %103, 0
  br i1 %104, label %105, label %111

105:                                              ; preds = %99
  %106 = load i32, ptr @enzyme_dup, align 4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @pointer, i32 noundef %106, ptr noundef nonnull %21, ptr noundef nonnull %22, i32 noundef %106, ptr noundef nonnull %23, ptr noundef nonnull %24, ptr noundef %101) #8
  %107 = load double, ptr %24, align 8
  %108 = call fastcc i32 @wrong(double noundef %107, double noundef 1.200000e+02)
  %109 = icmp eq i32 %108, 0
  %110 = select i1 %109, i32 0, i32 12
  br label %111

111:                                              ; preds = %105, %99
  %112 = phi i32 [ 11, %99 ], [ %110, %105 ]
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %24) #8
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %23) #8
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %22) #8
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %21) #8
  br label %113

113:                                              ; preds = %111, %96, %81, %66, %51, %36
  %114 = phi i32 [ %38, %36 ], [ %53, %51 ], [ %68, %66 ], [ %83, %81 ], [ %98, %96 ], [ %112, %111 ]
  ret i32 %114
}

; Function Attrs: argmemonly mustprogress nocallback nofree nosync nounwind willreturn
declare void @llvm.lifetime.start.p0(i64 immarg, ptr nocapture) #1

declare ptr @__enzyme_augmentfwd(ptr noundef, ...) #2

; Function Attrs: nounwind uwtable
define internal void @loop(ptr noalias nocapture noundef readonly %0, ptr noalias nocapture noundef writeonly %1) #0 {
  %3 = load i32, ptr @n, align 4
  %4 = icmp sgt i32 %3, 1
  br i1 %4, label %5, label %8

5:                                                ; preds = %2
  %6 = load double, ptr %0, align 8
  %7 = zext i32 %3 to i64
  br label %10

8:                                                ; preds = %23, %2
  %9 = phi double [ 0.000000e+00, %2 ], [ %31, %23 ]
  store double %9, ptr %1, align 8
  ret void

10:                                               ; preds = %5, %23
  %11 = phi i64 [ 1, %5 ], [ %24, %23 ]
  %12 = phi double [ 0.000000e+00, %5 ], [ %31, %23 ]
  %13 = shl nsw i64 %11, 3
  %14 = tail call ptr @malloc(i64 noundef %13) #9
  br label %15

15:                                               ; preds = %10, %15
  %16 = phi i64 [ 0, %10 ], [ %17, %15 ]
  %17 = add nuw nsw i64 %16, 1
  %18 = trunc i64 %17 to i32
  %19 = sitofp i32 %18 to double
  %20 = fmul double %6, %19
  %21 = getelementptr inbounds double, ptr %14, i64 %16
  store double %20, ptr %21, align 8
  %22 = icmp eq i64 %17, %11
  br i1 %22, label %26, label %15

23:                                               ; preds = %26
  tail call void @free(ptr noundef %14)
  %24 = add nuw nsw i64 %11, 1
  %25 = icmp eq i64 %24, %7
  br i1 %25, label %8, label %10

26:                                               ; preds = %15, %26
  %27 = phi i64 [ %32, %26 ], [ 0, %15 ]
  %28 = phi double [ %31, %26 ], [ %12, %15 ]
  %29 = getelementptr inbounds double, ptr %14, i64 %27
  %30 = load double, ptr %29, align 8
  %31 = tail call double @llvm.fmuladd.f64(double %30, double %30, double %28)
  %32 = add nuw nsw i64 %27, 1
  %33 = icmp eq i64 %32, %11
  br i1 %33, label %23, label %26
}

; Function Attrs: mustprogress nofree noinline norecurse nosync nounwind readnone willreturn uwtable
define internal fastcc i32 @wrong(double noundef %0, double noundef %1) unnamed_addr #3 {
  %3 = fsub double %0, %1
  %4 = fmul double %1, 1.000000e-09
  %5 = fcmp ogt double %3, %4
  %6 = fneg double %3
  %7 = fcmp olt double %4, %6
  %8 = or i1 %5, %7
  %9 = zext i1 %8 to i32
  ret i32 %9
}

declare void @__enzyme_fwdsplit(ptr noundef, ...) #2

; Function Attrs: argmemonly mustprogress nocallback nofree nosync nounwind willreturn
declare void @llvm.lifetime.end.p0(i64 immarg, ptr nocapture) #1

; Function Attrs: nounwind uwtable
define internal void @nest(ptr noalias nocapture noundef readonly %0, ptr noalias nocapture noundef writeonly %1) #0 {
  %3 = load i32, ptr @two, align 4
  %4 = icmp slt i32 %3, 1
  br i1 %4, label %12, label %5

5:                                                ; preds = %2
  %6 = load double, ptr %0, align 8
  %7 = load i32, ptr @n, align 4
  %8 = icmp sgt i32 %7, 1
  %9 = add i32 %3, 1
  %10 = zext i32 %9 to i64
  %11 = zext i32 %7 to i64
  br label %14

12:                                               ; preds = %30, %2
  %13 = phi double [ 0.000000e+00, %2 ], [ %31, %30 ]
  store double %13, ptr %1, align 8
  ret void

14:                                               ; preds = %5, %30
  %15 = phi i64 [ 1, %5 ], [ %32, %30 ]
  %16 = phi double [ 0.000000e+00, %5 ], [ %31, %30 ]
  %17 = shl nsw i64 %15, 3
  %18 = tail call ptr @malloc(i64 noundef %17) #9
  %19 = trunc i64 %15 to i32
  %20 = sitofp i32 %19 to double
  %21 = fmul double %6, %20
  br label %25

22:                                               ; preds = %25
  br i1 %8, label %23, label %30

23:                                               ; preds = %22
  %24 = trunc i64 %15 to i32
  br label %34

25:                                               ; preds = %14, %25
  %26 = phi i64 [ 0, %14 ], [ %28, %25 ]
  %27 = getelementptr inbounds double, ptr %18, i64 %26
  store double %21, ptr %27, align 8
  %28 = add nuw nsw i64 %26, 1
  %29 = icmp eq i64 %28, %15
  br i1 %29, label %22, label %25

30:                                               ; preds = %52, %22
  %31 = phi double [ %16, %22 ], [ %60, %52 ]
  tail call void @free(ptr noundef %18)
  %32 = add nuw nsw i64 %15, 1
  %33 = icmp eq i64 %32, %10
  br i1 %33, label %12, label %14

34:                                               ; preds = %23, %52
  %35 = phi i64 [ 1, %23 ], [ %53, %52 ]
  %36 = phi double [ %16, %23 ], [ %60, %52 ]
  %37 = shl nsw i64 %35, 3
  %38 = tail call ptr @malloc(i64 noundef %37) #9
  br label %39

39:                                               ; preds = %34, %39
  %40 = phi i64 [ 0, %34 ], [ %46, %39 ]
  %41 = trunc i64 %40 to i32
  %42 = urem i32 %41, %24
  %43 = zext i32 %42 to i64
  %44 = getelementptr inbounds double, ptr %18, i64 %43
  %45 = load double, ptr %44, align 8
  %46 = add nuw nsw i64 %40, 1
  %47 = trunc i64 %46 to i32
  %48 = sitofp i32 %47 to double
  %49 = fmul double %45, %48
  %50 = getelementptr inbounds double, ptr %38, i64 %40
  store double %49, ptr %50, align 8
  %51 = icmp eq i64 %46, %35
  br i1 %51, label %55, label %39

52:                                               ; preds = %55
  tail call void @free(ptr noundef %38)
  %53 = add nuw nsw i64 %35, 1
  %54 = icmp eq i64 %53, %11
  br i1 %54, label %30, label %34

55:                                               ; preds = %39, %55
  %56 = phi i64 [ %61, %55 ], [ 0, %39 ]
  %57 = phi double [ %60, %55 ], [ %36, %39 ]
  %58 = getelementptr inbounds double, ptr %38, i64 %56
  %59 = load double, ptr %58, align 8
  %60 = tail call double @llvm.fmuladd.f64(double %59, double %59, double %57)
  %61 = add nuw nsw i64 %56, 1
  %62 = icmp eq i64 %61, %35
  br i1 %62, label %52, label %55
}

; Function Attrs: nounwind uwtable
define internal void @some(ptr noalias nocapture noundef readonly %0, ptr noalias nocapture noundef writeonly %1) #0 {
  %3 = load i32, ptr @n, align 4
  %4 = icmp sgt i32 %3, 1
  br i1 %4, label %5, label %9

5:                                                ; preds = %2
  %6 = load i32, ptr @two, align 4
  %7 = zext i32 %6 to i64
  %8 = zext i32 %3 to i64
  br label %11

9:                                                ; preds = %40, %2
  %10 = phi double [ 0.000000e+00, %2 ], [ %41, %40 ]
  store double %10, ptr %1, align 8
  ret void

11:                                               ; preds = %5, %40
  %12 = phi i64 [ 1, %5 ], [ %42, %40 ]
  %13 = phi double [ 0.000000e+00, %5 ], [ %41, %40 ]
  %14 = icmp eq i64 %12, %7
  br i1 %14, label %37, label %15

15:                                               ; preds = %11
  %16 = shl i64 %12, 3
  %17 = and i64 %16, 4294967288
  %18 = tail call ptr @malloc(i64 noundef %17) #9
  %19 = load double, ptr %0, align 8
  br label %20

20:                                               ; preds = %15, %20
  %21 = phi i64 [ 0, %15 ], [ %22, %20 ]
  %22 = add nuw nsw i64 %21, 1
  %23 = trunc i64 %22 to i32
  %24 = sitofp i32 %23 to double
  %25 = fmul double %19, %24
  %26 = getelementptr inbounds double, ptr %18, i64 %21
  store double %25, ptr %26, align 8
  %27 = icmp eq i64 %22, %12
  br i1 %27, label %29, label %20

28:                                               ; preds = %29
  tail call void @free(ptr noundef %18)
  br label %40

29:                                               ; preds = %20, %29
  %30 = phi i64 [ %35, %29 ], [ 0, %20 ]
  %31 = phi double [ %34, %29 ], [ %13, %20 ]
  %32 = getelementptr inbounds double, ptr %18, i64 %30
  %33 = load double, ptr %32, align 8
  %34 = tail call double @llvm.fmuladd.f64(double %33, double %33, double %31)
  %35 = add nuw nsw i64 %30, 1
  %36 = icmp eq i64 %35, %12
  br i1 %36, label %28, label %29

37:                                               ; preds = %11
  %38 = load double, ptr %0, align 8
  %39 = tail call double @llvm.fmuladd.f64(double %38, double %38, double %13)
  br label %40

40:                                               ; preds = %28, %37
  %41 = phi double [ %34, %28 ], [ %39, %37 ]
  %42 = add nuw nsw i64 %12, 1
  %43 = icmp eq i64 %42, %8
  br i1 %43, label %9, label %11
}

; Function Attrs: nounwind uwtable
define internal void @frees(ptr noalias nocapture noundef readonly %0, ptr noalias nocapture noundef writeonly %1) #0 {
  %3 = load i32, ptr @n, align 4
  %4 = icmp sgt i32 %3, 1
  br i1 %4, label %5, label %10

5:                                                ; preds = %2
  %6 = load double, ptr %0, align 8
  %7 = load i32, ptr @two, align 4
  %8 = zext i32 %7 to i64
  %9 = zext i32 %3 to i64
  br label %12

10:                                               ; preds = %32, %2
  %11 = phi double [ 0.000000e+00, %2 ], [ %33, %32 ]
  store double %11, ptr %1, align 8
  ret void

12:                                               ; preds = %5, %32
  %13 = phi i64 [ 1, %5 ], [ %34, %32 ]
  %14 = phi double [ 0.000000e+00, %5 ], [ %33, %32 ]
  %15 = shl nsw i64 %13, 3
  %16 = tail call ptr @malloc(i64 noundef %15) #9
  br label %22

17:                                               ; preds = %22
  %18 = icmp eq i64 %13, %8
  %19 = add nsw i64 %13, -1
  %20 = getelementptr inbounds double, ptr %16, i64 %19
  %21 = load double, ptr %20, align 8
  br i1 %18, label %27, label %29

22:                                               ; preds = %12, %22
  %23 = phi i64 [ 0, %12 ], [ %25, %22 ]
  %24 = getelementptr inbounds double, ptr %16, i64 %23
  store double %6, ptr %24, align 8
  %25 = add nuw nsw i64 %23, 1
  %26 = icmp eq i64 %25, %13
  br i1 %26, label %17, label %22

27:                                               ; preds = %17
  %28 = fadd double %14, %21
  tail call void @free(ptr noundef %16)
  br label %32

29:                                               ; preds = %17
  %30 = load double, ptr %16, align 8
  %31 = tail call double @llvm.fmuladd.f64(double %21, double %30, double %14)
  tail call void @free(ptr noundef %16)
  br label %32

32:                                               ; preds = %29, %27
  %33 = phi double [ %28, %27 ], [ %31, %29 ]
  %34 = add nuw nsw i64 %13, 1
  %35 = icmp eq i64 %34, %9
  br i1 %35, label %10, label %12
}

; Function Attrs: nounwind uwtable
define internal void @zeros(ptr noalias nocapture noundef readonly %0, ptr noalias nocapture noundef writeonly %1) #0 {
  %3 = load i32, ptr @n, align 4
  %4 = icmp sgt i32 %3, 1
  br i1 %4, label %5, label %8

5:                                                ; preds = %2
  %6 = load double, ptr %0, align 8
  %7 = zext i32 %3 to i64
  br label %10

8:                                                ; preds = %15, %2
  %9 = phi double [ 0.000000e+00, %2 ], [ %23, %15 ]
  store double %9, ptr %1, align 8
  ret void

10:                                               ; preds = %5, %15
  %11 = phi i64 [ 1, %5 ], [ %16, %15 ]
  %12 = phi double [ 0.000000e+00, %5 ], [ %23, %15 ]
  %13 = shl nsw i64 %11, 3
  %14 = tail call ptr @malloc(i64 noundef %13) #9
  tail call void @llvm.memset.p0.i64(ptr align 8 %14, i8 0, i64 %13, i1 false)
  store double %6, ptr %14, align 8
  br label %18

15:                                               ; preds = %18
  tail call void @free(ptr noundef %14)
  %16 = add nuw nsw i64 %11, 1
  %17 = icmp eq i64 %16, %7
  br i1 %17, label %8, label %10

18:                                               ; preds = %10, %18
  %19 = phi i64 [ 0, %10 ], [ %24, %18 ]
  %20 = phi double [ %12, %10 ], [ %23, %18 ]
  %21 = getelementptr inbounds double, ptr %14, i64 %19
  %22 = load double, ptr %21, align 8
  %23 = tail call double @llvm.fmuladd.f64(double %22, double %22, double %20)
  %24 = add nuw nsw i64 %19, 1
  %25 = icmp eq i64 %24, %11
  br i1 %25, label %15, label %18
}

; Function Attrs: nounwind uwtable
define internal void @pointer(ptr noalias nocapture noundef readonly %0, ptr noalias nocapture noundef writeonly %1) #0 {
  %3 = load i32, ptr @n, align 4
  %4 = icmp sgt i32 %3, 1
  br i1 %4, label %5, label %8

5:                                                ; preds = %2
  %6 = load double, ptr %0, align 8
  %7 = zext i32 %3 to i64
  br label %10

8:                                                ; preds = %25, %2
  %9 = phi double [ 0.000000e+00, %2 ], [ %34, %25 ]
  store double %9, ptr %1, align 8
  ret void

10:                                               ; preds = %5, %25
  %11 = phi i64 [ 1, %5 ], [ %26, %25 ]
  %12 = phi double [ 0.000000e+00, %5 ], [ %34, %25 ]
  %13 = shl nsw i64 %11, 3
  %14 = tail call ptr @malloc(i64 noundef %13) #9
  %15 = tail call ptr @malloc(i64 noundef %13) #9
  br label %16

16:                                               ; preds = %10, %16
  %17 = phi i64 [ 0, %10 ], [ %18, %16 ]
  %18 = add nuw nsw i64 %17, 1
  %19 = trunc i64 %18 to i32
  %20 = sitofp i32 %19 to double
  %21 = fmul double %6, %20
  %22 = getelementptr inbounds double, ptr %15, i64 %17
  store double %21, ptr %22, align 8
  %23 = getelementptr inbounds ptr, ptr %14, i64 %17
  store ptr %22, ptr %23, align 8
  %24 = icmp eq i64 %18, %11
  br i1 %24, label %28, label %16

25:                                               ; preds = %28
  tail call void @free(ptr noundef %14)
  tail call void @free(ptr noundef %15)
  %26 = add nuw nsw i64 %11, 1
  %27 = icmp eq i64 %26, %7
  br i1 %27, label %8, label %10

28:                                               ; preds = %16, %28
  %29 = phi i64 [ %35, %28 ], [ 0, %16 ]
  %30 = phi double [ %34, %28 ], [ %12, %16 ]
  %31 = getelementptr inbounds ptr, ptr %14, i64 %29
  %32 = load ptr, ptr %31, align 8
  %33 = load double, ptr %32, align 8
  %34 = tail call double @llvm.fmuladd.f64(double %33, double %33, double %30)
  %35 = add nuw nsw i64 %29, 1
  %36 = icmp eq i64 %35, %11
  br i1 %36, label %25, label %28
}

; Function Attrs: inaccessiblememonly mustprogress nofree nounwind willreturn allockind("alloc,uninitialized") allocsize(0)
declare noalias noundef ptr @malloc(i64 noundef) #4

; Function Attrs: mustprogress nocallback nofree nosync nounwind readnone speculatable willreturn
declare double @llvm.fmuladd.f64(double, double, double) #5

; Function Attrs: inaccessiblemem_or_argmemonly mustprogress nounwind willreturn allockind("free")
declare void @free(ptr allocptr nocapture noundef) #6

; Function Attrs: argmemonly mustprogress nocallback nofree nounwind willreturn writeonly
declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg) #7

attributes #0 = { nounwind }
attributes #1 = { nofree nosync nounwind willreturn }
attributes #2 = { nounwind }
attributes #3 = { nofree noinline norecurse nosync nounwind willreturn }
attributes #4 = { nofree nounwind willreturn allockind("alloc,uninitialized") allocsize(0) "alloc-family"="malloc" }
attributes #5 = { nofree nosync nounwind willreturn }
attributes #6 = { nounwind willreturn allockind("free") "alloc-family"="malloc" }
attributes #7 = { nofree nounwind willreturn }
attributes #8 = { nounwind }
attributes #9 = { allocsize(0) }
