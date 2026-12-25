; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -S -o %t && %lli %t; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %t -passes="default<O2>" -S -o %t.opt && %lli %t.opt; fi

; Split Forward mode for functions that need memory for longer than one pass: a
; local variable, an allocation of the program in a block, a branch and a loop,
; and the values that a loop keeps. There is no reverse pass that could free it,
; so the second pass frees it where the program does, or before it returns. A
; tape of one pointer goes into the second pass as that pointer.
; Made from this C program with clang -O1:
;
;   void* malloc(unsigned long); void free(void*);
;   extern int enzyme_dup; void* __enzyme_augmentfwd(void*, ...); void __enzyme_fwdsplit(void*, ...);
;   #define NI __attribute__((noinline)) static
;   #define R restrict
;   NI void sq(const double* R x, double* R y) { *y = *x * *x; }
;   NI double sum(const double* p, int n) { double s = 0; for (int i = 0; i < n; i++) s += p[i] * p[i]; return s; }
;   /* A local variable, which Enzyme moves to the heap. */
;   static void local(double* R x, double* R o) { double m; sq(x, &m); double v = m * *x; sq(&v, o); }
;   /* One with two returns after it. */
;   static void returns(double* R x, double* R o) { double m[2]; m[1] = 3 * *x; sq(x, m); if (*x > 1) { *o = sum(m, 2); return; } *o = m[0] * m[1]; }
;   /* Memory of the program. */
;   static void heap(double* R x, double* R o) { double* m = malloc(8); sq(x, m); double v = *m * *x; free(m); sq(&v, o); }
;   static void branch(double* R x, double* R o) { double s = *x; if (*x > 1) { double* m = malloc(16); m[0] = *x; m[1] = s * s; s += sum(m, 2); free(m); } *o = s * s; }
;   static void loops(double* R x, double* R o) { double s = 0; for (int k = 1; k < 4; k++) { double* m = malloc(8 * k); for (int i = 0; i < k; i++) m[i] = *x * (i + 1); s += sum(m, k); free(m); } *o = s; }
;   /* The cache of a loop is all of the tape. */
;   static void cache(double* R x, double* R o) { double s = *x; for (int i = 0; i < 4; i++) s = s * s * 0.5; *o = s; }
;   /* Caches of a loop in a loop, and of one whose length is not known before. */
;   static void nest(double* R x, double* R o) { double s = *x; for (int j = 0; j < 3; j++) for (int i = 0; i <= j; i++) s = s * s * 0.5; *o = s; }
;   static void until(double* R x, double* R o) { double s = *x; while (s < 1000) s = s * s; *o = s; }
;   NI int wrong(double got, double want) { double e = got - want; return e > 1e-9 * want || -e > 1e-9 * want; }
;   #define TRY(f, X, O, D, code) { double x = X, dx = 1, o = 0, od = 0; void* t = __enzyme_augmentfwd((void*)f, enzyme_dup, &x, &dx, enzyme_dup, &o, &od); if (wrong(o, O)) return code; __enzyme_fwdsplit((void*)f, enzyme_dup, &x, &dx, enzyme_dup, &o, &od, t); if (wrong(od, D)) return code + 1; }
;   int main(void) {
;     TRY(local, 2, 64, 192, 1)
;     TRY(returns, 2, 52, 68, 3)
;     TRY(returns, 0.5, 0.375, 2.25, 5)
;     TRY(heap, 2, 64, 192, 7)
;     TRY(branch, 2, 484, 1628, 9)
;     TRY(branch, 0.5, 0.25, 1, 11)
;     TRY(loops, 2, 80, 80, 13)
;     TRY(cache, 2, 2, 16, 15)
;     TRY(nest, 2, 2, 64, 17)
;     TRY(until, 2, 65536, 524288, 19)
;     return 0;
;   }

@enzyme_dup = external global i32, align 4

define i32 @main() #0 {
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
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %1) #12
  store double 2.000000e+00, ptr %1, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %2) #12
  store double 1.000000e+00, ptr %2, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %3) #12
  store double 0.000000e+00, ptr %3, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %4) #12
  store double 0.000000e+00, ptr %4, align 8
  %41 = load i32, ptr @enzyme_dup, align 4
  %42 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @local, i32 noundef %41, ptr noundef nonnull %1, ptr noundef nonnull %2, i32 noundef %41, ptr noundef nonnull %3, ptr noundef nonnull %4) #12
  %43 = load double, ptr %3, align 8
  %44 = call fastcc i32 @wrong(double noundef %43, double noundef 6.400000e+01)
  %45 = icmp eq i32 %44, 0
  br i1 %45, label %46, label %52

46:
  %47 = load i32, ptr @enzyme_dup, align 4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @local, i32 noundef %47, ptr noundef nonnull %1, ptr noundef nonnull %2, i32 noundef %47, ptr noundef nonnull %3, ptr noundef nonnull %4, ptr noundef %42) #12
  %48 = load double, ptr %4, align 8
  %49 = call fastcc i32 @wrong(double noundef %48, double noundef 1.920000e+02)
  %50 = icmp eq i32 %49, 0
  %51 = select i1 %50, i32 0, i32 2
  br label %52

52:
  %53 = phi i1 [ false, %0 ], [ %50, %46 ]
  %54 = phi i32 [ 1, %0 ], [ %51, %46 ]
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %4) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %3) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %2) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %1) #12
  br i1 %53, label %55, label %189

55:
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %5) #12
  store double 2.000000e+00, ptr %5, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %6) #12
  store double 1.000000e+00, ptr %6, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %7) #12
  store double 0.000000e+00, ptr %7, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %8) #12
  store double 0.000000e+00, ptr %8, align 8
  %56 = load i32, ptr @enzyme_dup, align 4
  %57 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @returns, i32 noundef %56, ptr noundef nonnull %5, ptr noundef nonnull %6, i32 noundef %56, ptr noundef nonnull %7, ptr noundef nonnull %8) #12
  %58 = load double, ptr %7, align 8
  %59 = call fastcc i32 @wrong(double noundef %58, double noundef 5.200000e+01)
  %60 = icmp eq i32 %59, 0
  br i1 %60, label %61, label %67

61:
  %62 = load i32, ptr @enzyme_dup, align 4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @returns, i32 noundef %62, ptr noundef nonnull %5, ptr noundef nonnull %6, i32 noundef %62, ptr noundef nonnull %7, ptr noundef nonnull %8, ptr noundef %57) #12
  %63 = load double, ptr %8, align 8
  %64 = call fastcc i32 @wrong(double noundef %63, double noundef 6.800000e+01)
  %65 = icmp eq i32 %64, 0
  %66 = select i1 %65, i32 %54, i32 4
  br label %67

67:
  %68 = phi i1 [ false, %55 ], [ %65, %61 ]
  %69 = phi i32 [ 3, %55 ], [ %66, %61 ]
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %8) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %7) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %6) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %5) #12
  br i1 %68, label %70, label %189

70:
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %9) #12
  store double 5.000000e-01, ptr %9, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %10) #12
  store double 1.000000e+00, ptr %10, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %11) #12
  store double 0.000000e+00, ptr %11, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %12) #12
  store double 0.000000e+00, ptr %12, align 8
  %71 = load i32, ptr @enzyme_dup, align 4
  %72 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @returns, i32 noundef %71, ptr noundef nonnull %9, ptr noundef nonnull %10, i32 noundef %71, ptr noundef nonnull %11, ptr noundef nonnull %12) #12
  %73 = load double, ptr %11, align 8
  %74 = call fastcc i32 @wrong(double noundef %73, double noundef 3.750000e-01)
  %75 = icmp eq i32 %74, 0
  br i1 %75, label %76, label %82

76:
  %77 = load i32, ptr @enzyme_dup, align 4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @returns, i32 noundef %77, ptr noundef nonnull %9, ptr noundef nonnull %10, i32 noundef %77, ptr noundef nonnull %11, ptr noundef nonnull %12, ptr noundef %72) #12
  %78 = load double, ptr %12, align 8
  %79 = call fastcc i32 @wrong(double noundef %78, double noundef 2.250000e+00)
  %80 = icmp eq i32 %79, 0
  %81 = select i1 %80, i32 %69, i32 6
  br label %82

82:
  %83 = phi i1 [ false, %70 ], [ %80, %76 ]
  %84 = phi i32 [ 5, %70 ], [ %81, %76 ]
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %12) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %11) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %10) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %9) #12
  br i1 %83, label %85, label %189

85:
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %13) #12
  store double 2.000000e+00, ptr %13, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %14) #12
  store double 1.000000e+00, ptr %14, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %15) #12
  store double 0.000000e+00, ptr %15, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %16) #12
  store double 0.000000e+00, ptr %16, align 8
  %86 = load i32, ptr @enzyme_dup, align 4
  %87 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @heap, i32 noundef %86, ptr noundef nonnull %13, ptr noundef nonnull %14, i32 noundef %86, ptr noundef nonnull %15, ptr noundef nonnull %16) #12
  %88 = load double, ptr %15, align 8
  %89 = call fastcc i32 @wrong(double noundef %88, double noundef 6.400000e+01)
  %90 = icmp eq i32 %89, 0
  br i1 %90, label %91, label %97

91:
  %92 = load i32, ptr @enzyme_dup, align 4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @heap, i32 noundef %92, ptr noundef nonnull %13, ptr noundef nonnull %14, i32 noundef %92, ptr noundef nonnull %15, ptr noundef nonnull %16, ptr noundef %87) #12
  %93 = load double, ptr %16, align 8
  %94 = call fastcc i32 @wrong(double noundef %93, double noundef 1.920000e+02)
  %95 = icmp eq i32 %94, 0
  %96 = select i1 %95, i32 %84, i32 8
  br label %97

97:
  %98 = phi i1 [ false, %85 ], [ %95, %91 ]
  %99 = phi i32 [ 7, %85 ], [ %96, %91 ]
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %16) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %15) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %14) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %13) #12
  br i1 %98, label %100, label %189

100:
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %17) #12
  store double 2.000000e+00, ptr %17, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %18) #12
  store double 1.000000e+00, ptr %18, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %19) #12
  store double 0.000000e+00, ptr %19, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %20) #12
  store double 0.000000e+00, ptr %20, align 8
  %101 = load i32, ptr @enzyme_dup, align 4
  %102 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @branch, i32 noundef %101, ptr noundef nonnull %17, ptr noundef nonnull %18, i32 noundef %101, ptr noundef nonnull %19, ptr noundef nonnull %20) #12
  %103 = load double, ptr %19, align 8
  %104 = call fastcc i32 @wrong(double noundef %103, double noundef 4.840000e+02)
  %105 = icmp eq i32 %104, 0
  br i1 %105, label %106, label %112

106:
  %107 = load i32, ptr @enzyme_dup, align 4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @branch, i32 noundef %107, ptr noundef nonnull %17, ptr noundef nonnull %18, i32 noundef %107, ptr noundef nonnull %19, ptr noundef nonnull %20, ptr noundef %102) #12
  %108 = load double, ptr %20, align 8
  %109 = call fastcc i32 @wrong(double noundef %108, double noundef 1.628000e+03)
  %110 = icmp eq i32 %109, 0
  %111 = select i1 %110, i32 %99, i32 10
  br label %112

112:
  %113 = phi i1 [ false, %100 ], [ %110, %106 ]
  %114 = phi i32 [ 9, %100 ], [ %111, %106 ]
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %20) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %19) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %18) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %17) #12
  br i1 %113, label %115, label %189

115:
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %21) #12
  store double 5.000000e-01, ptr %21, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %22) #12
  store double 1.000000e+00, ptr %22, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %23) #12
  store double 0.000000e+00, ptr %23, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %24) #12
  store double 0.000000e+00, ptr %24, align 8
  %116 = load i32, ptr @enzyme_dup, align 4
  %117 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @branch, i32 noundef %116, ptr noundef nonnull %21, ptr noundef nonnull %22, i32 noundef %116, ptr noundef nonnull %23, ptr noundef nonnull %24) #12
  %118 = load double, ptr %23, align 8
  %119 = call fastcc i32 @wrong(double noundef %118, double noundef 2.500000e-01)
  %120 = icmp eq i32 %119, 0
  br i1 %120, label %121, label %127

121:
  %122 = load i32, ptr @enzyme_dup, align 4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @branch, i32 noundef %122, ptr noundef nonnull %21, ptr noundef nonnull %22, i32 noundef %122, ptr noundef nonnull %23, ptr noundef nonnull %24, ptr noundef %117) #12
  %123 = load double, ptr %24, align 8
  %124 = call fastcc i32 @wrong(double noundef %123, double noundef 1.000000e+00)
  %125 = icmp eq i32 %124, 0
  %126 = select i1 %125, i32 %114, i32 12
  br label %127

127:
  %128 = phi i1 [ false, %115 ], [ %125, %121 ]
  %129 = phi i32 [ 11, %115 ], [ %126, %121 ]
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %24) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %23) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %22) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %21) #12
  br i1 %128, label %130, label %189

130:
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %25) #12
  store double 2.000000e+00, ptr %25, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %26) #12
  store double 1.000000e+00, ptr %26, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %27) #12
  store double 0.000000e+00, ptr %27, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %28) #12
  store double 0.000000e+00, ptr %28, align 8
  %131 = load i32, ptr @enzyme_dup, align 4
  %132 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @loops, i32 noundef %131, ptr noundef nonnull %25, ptr noundef nonnull %26, i32 noundef %131, ptr noundef nonnull %27, ptr noundef nonnull %28) #12
  %133 = load double, ptr %27, align 8
  %134 = call fastcc i32 @wrong(double noundef %133, double noundef 8.000000e+01)
  %135 = icmp eq i32 %134, 0
  br i1 %135, label %136, label %142

136:
  %137 = load i32, ptr @enzyme_dup, align 4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @loops, i32 noundef %137, ptr noundef nonnull %25, ptr noundef nonnull %26, i32 noundef %137, ptr noundef nonnull %27, ptr noundef nonnull %28, ptr noundef %132) #12
  %138 = load double, ptr %28, align 8
  %139 = call fastcc i32 @wrong(double noundef %138, double noundef 8.000000e+01)
  %140 = icmp eq i32 %139, 0
  %141 = select i1 %140, i32 %129, i32 14
  br label %142

142:
  %143 = phi i1 [ false, %130 ], [ %140, %136 ]
  %144 = phi i32 [ 13, %130 ], [ %141, %136 ]
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %28) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %27) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %26) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %25) #12
  br i1 %143, label %145, label %189

145:
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %29) #12
  store double 2.000000e+00, ptr %29, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %30) #12
  store double 1.000000e+00, ptr %30, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %31) #12
  store double 0.000000e+00, ptr %31, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %32) #12
  store double 0.000000e+00, ptr %32, align 8
  %146 = load i32, ptr @enzyme_dup, align 4
  %147 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @cache, i32 noundef %146, ptr noundef nonnull %29, ptr noundef nonnull %30, i32 noundef %146, ptr noundef nonnull %31, ptr noundef nonnull %32) #12
  %148 = load double, ptr %31, align 8
  %149 = call fastcc i32 @wrong(double noundef %148, double noundef 2.000000e+00)
  %150 = icmp eq i32 %149, 0
  br i1 %150, label %151, label %157

151:
  %152 = load i32, ptr @enzyme_dup, align 4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @cache, i32 noundef %152, ptr noundef nonnull %29, ptr noundef nonnull %30, i32 noundef %152, ptr noundef nonnull %31, ptr noundef nonnull %32, ptr noundef %147) #12
  %153 = load double, ptr %32, align 8
  %154 = call fastcc i32 @wrong(double noundef %153, double noundef 1.600000e+01)
  %155 = icmp eq i32 %154, 0
  %156 = select i1 %155, i32 %144, i32 16
  br label %157

157:
  %158 = phi i1 [ false, %145 ], [ %155, %151 ]
  %159 = phi i32 [ 15, %145 ], [ %156, %151 ]
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %32) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %31) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %30) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %29) #12
  br i1 %158, label %160, label %189

160:
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %33) #12
  store double 2.000000e+00, ptr %33, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %34) #12
  store double 1.000000e+00, ptr %34, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %35) #12
  store double 0.000000e+00, ptr %35, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %36) #12
  store double 0.000000e+00, ptr %36, align 8
  %161 = load i32, ptr @enzyme_dup, align 4
  %162 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @nest, i32 noundef %161, ptr noundef nonnull %33, ptr noundef nonnull %34, i32 noundef %161, ptr noundef nonnull %35, ptr noundef nonnull %36) #12
  %163 = load double, ptr %35, align 8
  %164 = call fastcc i32 @wrong(double noundef %163, double noundef 2.000000e+00)
  %165 = icmp eq i32 %164, 0
  br i1 %165, label %166, label %172

166:
  %167 = load i32, ptr @enzyme_dup, align 4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @nest, i32 noundef %167, ptr noundef nonnull %33, ptr noundef nonnull %34, i32 noundef %167, ptr noundef nonnull %35, ptr noundef nonnull %36, ptr noundef %162) #12
  %168 = load double, ptr %36, align 8
  %169 = call fastcc i32 @wrong(double noundef %168, double noundef 6.400000e+01)
  %170 = icmp eq i32 %169, 0
  %171 = select i1 %170, i32 %159, i32 18
  br label %172

172:
  %173 = phi i1 [ false, %160 ], [ %170, %166 ]
  %174 = phi i32 [ 17, %160 ], [ %171, %166 ]
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %36) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %35) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %34) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %33) #12
  br i1 %173, label %175, label %189

175:
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %37) #12
  store double 2.000000e+00, ptr %37, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %38) #12
  store double 1.000000e+00, ptr %38, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %39) #12
  store double 0.000000e+00, ptr %39, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %40) #12
  store double 0.000000e+00, ptr %40, align 8
  %176 = load i32, ptr @enzyme_dup, align 4
  %177 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr noundef nonnull @until, i32 noundef %176, ptr noundef nonnull %37, ptr noundef nonnull %38, i32 noundef %176, ptr noundef nonnull %39, ptr noundef nonnull %40) #12
  %178 = load double, ptr %39, align 8
  %179 = call fastcc i32 @wrong(double noundef %178, double noundef 6.553600e+04)
  %180 = icmp eq i32 %179, 0
  br i1 %180, label %181, label %187

181:
  %182 = load i32, ptr @enzyme_dup, align 4
  call void (ptr, ...) @__enzyme_fwdsplit(ptr noundef nonnull @until, i32 noundef %182, ptr noundef nonnull %37, ptr noundef nonnull %38, i32 noundef %182, ptr noundef nonnull %39, ptr noundef nonnull %40, ptr noundef %177) #12
  %183 = load double, ptr %40, align 8
  %184 = call fastcc i32 @wrong(double noundef %183, double noundef 5.242880e+05)
  %185 = icmp eq i32 %184, 0
  %186 = select i1 %185, i32 0, i32 20
  br label %187

187:
  %188 = phi i32 [ 19, %175 ], [ %186, %181 ]
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %40) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %39) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %38) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %37) #12
  br label %189

189:
  %190 = phi i32 [ %54, %52 ], [ %69, %67 ], [ %84, %82 ], [ %99, %97 ], [ %114, %112 ], [ %129, %127 ], [ %144, %142 ], [ %159, %157 ], [ %174, %172 ], [ %188, %187 ]
  ret i32 %190
}

declare void @llvm.lifetime.start.p0(i64 immarg, ptr nocapture) #1

declare ptr @__enzyme_augmentfwd(ptr noundef, ...) #2

define internal void @local(ptr noalias nocapture noundef readonly %0, ptr noalias nocapture noundef writeonly %1) #3 {
  %3 = alloca double, align 8
  %4 = alloca double, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %3) #12
  call fastcc void @sq(ptr noundef %0, ptr noundef nonnull %3)
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %4) #12
  %5 = load double, ptr %3, align 8
  %6 = load double, ptr %0, align 8
  %7 = fmul double %5, %6
  store double %7, ptr %4, align 8
  call fastcc void @sq(ptr noundef nonnull %4, ptr noundef %1)
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %4) #12
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %3) #12
  ret void
}

define internal fastcc i32 @wrong(double noundef %0, double noundef %1) unnamed_addr #4 {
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

declare void @llvm.lifetime.end.p0(i64 immarg, ptr nocapture) #1

define internal void @returns(ptr noalias nocapture noundef readonly %0, ptr noalias nocapture noundef writeonly %1) #5 {
  %3 = alloca [2 x double], align 16
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %3) #12
  %4 = load double, ptr %0, align 8
  %5 = fmul double %4, 3.000000e+00
  %6 = getelementptr inbounds [2 x double], ptr %3, i64 0, i64 1
  store double %5, ptr %6, align 8
  call fastcc void @sq(ptr noundef nonnull %0, ptr noundef nonnull %3)
  %7 = fcmp ogt double %4, 1.000000e+00
  br i1 %7, label %8, label %10

8:
  %9 = call fastcc double @sum(ptr noundef nonnull %3, i32 noundef 2)
  br label %14

10:
  %11 = load double, ptr %3, align 16
  %12 = load double, ptr %6, align 8
  %13 = fmul double %11, %12
  br label %14

14:
  %15 = phi double [ %13, %10 ], [ %9, %8 ]
  store double %15, ptr %1, align 8
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %3) #12
  ret void
}

define internal void @heap(ptr noalias nocapture noundef readonly %0, ptr noalias nocapture noundef writeonly %1) #6 {
  %3 = alloca double, align 8
  %4 = tail call dereferenceable_or_null(8) ptr @malloc(i64 noundef 8) #13
  tail call fastcc void @sq(ptr noundef %0, ptr noundef %4)
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %3) #12
  %5 = load double, ptr %4, align 8
  %6 = load double, ptr %0, align 8
  %7 = fmul double %5, %6
  store double %7, ptr %3, align 8
  tail call void @free(ptr noundef %4)
  call fastcc void @sq(ptr noundef nonnull %3, ptr noundef %1)
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %3) #12
  ret void
}

define internal void @branch(ptr noalias nocapture noundef readonly %0, ptr noalias nocapture noundef writeonly %1) #0 {
  %3 = load double, ptr %0, align 8
  %4 = fcmp ogt double %3, 1.000000e+00
  br i1 %4, label %5, label %11

5:
  %6 = tail call dereferenceable_or_null(16) ptr @malloc(i64 noundef 16) #13
  store double %3, ptr %6, align 8
  %7 = fmul double %3, %3
  %8 = getelementptr inbounds double, ptr %6, i64 1
  store double %7, ptr %8, align 8
  %9 = tail call fastcc double @sum(ptr noundef nonnull %6, i32 noundef 2)
  %10 = fadd double %3, %9
  tail call void @free(ptr noundef %6)
  br label %11

11:
  %12 = phi double [ %10, %5 ], [ %3, %2 ]
  %13 = fmul double %12, %12
  store double %13, ptr %1, align 8
  ret void
}

define internal void @loops(ptr noalias nocapture noundef readonly %0, ptr noalias nocapture noundef writeonly %1) #0 {
  %3 = load double, ptr %0, align 8
  br label %5

4:
  store double %13, ptr %1, align 8
  ret void

5:
  %6 = phi i64 [ 1, %2 ], [ %14, %10 ]
  %7 = phi double [ 0.000000e+00, %2 ], [ %13, %10 ]
  %8 = shl nsw i64 %6, 3
  %9 = tail call ptr @malloc(i64 noundef %8) #13
  br label %16

10:
  %11 = trunc i64 %6 to i32
  %12 = tail call fastcc double @sum(ptr noundef %9, i32 noundef %11)
  %13 = fadd double %7, %12
  tail call void @free(ptr noundef %9)
  %14 = add nuw nsw i64 %6, 1
  %15 = icmp eq i64 %14, 4
  br i1 %15, label %4, label %5

16:
  %17 = phi i64 [ 0, %5 ], [ %18, %16 ]
  %18 = add nuw nsw i64 %17, 1
  %19 = trunc i64 %18 to i32
  %20 = sitofp i32 %19 to double
  %21 = fmul double %3, %20
  %22 = getelementptr inbounds double, ptr %9, i64 %17
  store double %21, ptr %22, align 8
  %23 = icmp eq i64 %18, %6
  br i1 %23, label %10, label %16
}

define internal void @cache(ptr noalias nocapture noundef readonly %0, ptr noalias nocapture noundef writeonly %1) #7 {
  %3 = load double, ptr %0, align 8
  br label %5

4:
  store double %9, ptr %1, align 8
  ret void

5:
  %6 = phi i32 [ 0, %2 ], [ %10, %5 ]
  %7 = phi double [ %3, %2 ], [ %9, %5 ]
  %8 = fmul double %7, %7
  %9 = fmul double %8, 5.000000e-01
  %10 = add nuw nsw i32 %6, 1
  %11 = icmp eq i32 %10, 4
  br i1 %11, label %4, label %5
}

define internal void @nest(ptr noalias nocapture noundef readonly %0, ptr noalias nocapture noundef writeonly %1) #7 {
  %3 = load double, ptr %0, align 8
  br label %4

4:
  %5 = phi i32 [ 1, %2 ], [ %9, %8 ]
  %6 = phi double [ %3, %2 ], [ %15, %8 ]
  br label %11

7:
  store double %15, ptr %1, align 8
  ret void

8:
  %9 = add nuw nsw i32 %5, 1
  %10 = icmp eq i32 %9, 4
  br i1 %10, label %7, label %4

11:
  %12 = phi i32 [ 0, %4 ], [ %16, %11 ]
  %13 = phi double [ %6, %4 ], [ %15, %11 ]
  %14 = fmul double %13, %13
  %15 = fmul double %14, 5.000000e-01
  %16 = add nuw nsw i32 %12, 1
  %17 = icmp eq i32 %16, %5
  br i1 %17, label %8, label %11
}

define internal void @until(ptr noalias nocapture noundef readonly %0, ptr noalias nocapture noundef writeonly %1) #7 {
  %3 = load double, ptr %0, align 8
  %4 = fcmp olt double %3, 1.000000e+03
  br i1 %4, label %5, label %9

5:
  %6 = phi double [ %7, %5 ], [ %3, %2 ]
  %7 = fmul double %6, %6
  %8 = fcmp olt double %7, 1.000000e+03
  br i1 %8, label %5, label %9

9:
  %10 = phi double [ %3, %2 ], [ %7, %5 ]
  store double %10, ptr %1, align 8
  ret void
}

define internal fastcc void @sq(ptr noalias nocapture noundef readonly %0, ptr noalias nocapture noundef writeonly %1) unnamed_addr #8 {
  %3 = load double, ptr %0, align 8
  %4 = fmul double %3, %3
  store double %4, ptr %1, align 8
  ret void
}

define internal fastcc double @sum(ptr nocapture noundef readonly %0, i32 noundef %1) unnamed_addr #9 {
  %3 = icmp sgt i32 %1, 0
  br i1 %3, label %4, label %6

4:
  %5 = zext i32 %1 to i64
  br label %8

6:
  %7 = phi double [ 0.000000e+00, %2 ], [ %14, %8 ]
  ret double %7

8:
  %9 = phi i64 [ 0, %4 ], [ %15, %8 ]
  %10 = phi double [ 0.000000e+00, %4 ], [ %14, %8 ]
  %11 = getelementptr inbounds double, ptr %0, i64 %9
  %12 = load double, ptr %11, align 8
  %13 = fmul double %12, %12
  %14 = fadd double %10, %13
  %15 = add nuw nsw i64 %9, 1
  %16 = icmp eq i64 %15, %5
  br i1 %16, label %6, label %8
}

declare noalias noundef ptr @malloc(i64 noundef) #10

declare void @free(ptr allocptr nocapture noundef) #11

attributes #0 = { nounwind }
attributes #1 = { nofree nosync nounwind willreturn }
attributes #2 = { nounwind }
attributes #3 = { nofree nosync nounwind willreturn }
attributes #4 = { nofree noinline norecurse nosync nounwind willreturn }
attributes #5 = { nofree nosync nounwind }
attributes #6 = { nounwind willreturn }
attributes #7 = { nofree norecurse nosync nounwind }
attributes #8 = { nofree noinline norecurse nosync nounwind willreturn }
attributes #9 = { nofree noinline norecurse nosync nounwind }
attributes #10 = { nofree nounwind willreturn allockind("alloc,uninitialized") allocsize(0) "alloc-family"="malloc" }
attributes #11 = { nounwind willreturn allockind("free") "alloc-family"="malloc" }
attributes #12 = { nounwind }
attributes #13 = { allocsize(0) }
