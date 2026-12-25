; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S -o %t && %lli %t; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %t -passes="default<O2>" -S -o %t.opt && %lli %t.opt; fi

; Forward rules that return the value and the derivative in one <2 x float>, as
; the C ABI of x86-64 does for a struct of two floats.
; Made from this C program with clang -O1:
;
;   extern int enzyme_dup, enzyme_const; void __enzyme_fwddiff(void*, ...); float __enzyme_fwddiff1(void*, int, float, float);
;   #define NI __attribute__((noinline)) static
;   struct ff { float v, d; };
;   /* The C ABI of x86-64 returns the two floats as one <2 x float>. */
;   NI float sq(float x) { return x * x; }
;   NI struct ff sq_f(float x, float dx) { struct ff r = {x * x, 2 * x * dx}; return r; }
;   __attribute__((used)) void* __enzyme_register_derivative_sq[2] = {sq, sq_f};
;   NI float mul(float x, float y) { return x * y; }
;   NI struct ff mul_f(float x, float dx, float y, float dy) { struct ff r = {x * y, x * dy + y * dx}; return r; }
;   __attribute__((used)) void* __enzyme_register_derivative_mul[2] = {mul, mul_f};
;   /* The value and the derivative are used; then only the derivative; then one argument is constant. */
;   static void f(const double* restrict q, double* restrict o) { for (int i = 0; i < 3; i++) o[i] = sq((float)q[i]) * q[i]; }
;   static float g(float x) { return sq(x); }
;   static void h(const float* restrict x, const float* restrict y, float* restrict o) { *o = mul(*x, *y); }
;   int main(void) {
;     double q[3] = {2, 3, 5}, d[3] = {1, 10, 100}, o[3] = {0, 0, 0}, od[3] = {0, 0, 0};
;     __enzyme_fwddiff((void*)f, enzyme_dup, q, d, enzyme_dup, o, od);
;     if (!(o[0] == 8 && o[1] == 27 && o[2] == 125 && od[0] == 12 && od[1] == 270 && od[2] == 7500)) return 1;
;     if (__enzyme_fwddiff1((void*)g, enzyme_dup, 3.0f, 2.0f) != 12) return 2;
;     float x = 3, dx = 2, y = 5, r = 0, dr = 0;
;     __enzyme_fwddiff((void*)h, enzyme_dup, &x, &dx, enzyme_const, &y, enzyme_dup, &r, &dr);
;     if (!(r == 15 && dr == 10)) return 3;
;     return 0;
;   }

@__enzyme_register_derivative_sq = global [2 x ptr] [ptr @sq, ptr @sq_f], align 16
@__enzyme_register_derivative_mul = global [2 x ptr] [ptr @mul, ptr @mul_f], align 16
@__const.main.q = private unnamed_addr constant [3 x double] [double 2.000000e+00, double 3.000000e+00, double 5.000000e+00], align 16
@__const.main.d = private unnamed_addr constant [3 x double] [double 1.000000e+00, double 1.000000e+01, double 1.000000e+02], align 16
@enzyme_dup = external global i32, align 4
@enzyme_const = external global i32, align 4
@llvm.compiler.used = appending global [2 x ptr] [ptr @__enzyme_register_derivative_mul, ptr @__enzyme_register_derivative_sq], section "llvm.metadata"

define internal float @sq(float noundef %0) #0 {
  %2 = fmul float %0, %0
  ret float %2
}

define internal <2 x float> @sq_f(float noundef %0, float noundef %1) #1 {
  %3 = fmul float %0, %0
  %4 = insertelement <2 x float> undef, float %3, i64 0
  %5 = fmul float %0, 2.000000e+00
  %6 = fmul float %5, %1
  %7 = insertelement <2 x float> %4, float %6, i64 1
  ret <2 x float> %7
}

define internal float @mul(float noundef %0, float noundef %1) #0 {
  %3 = fmul float %0, %1
  ret float %3
}

define internal <2 x float> @mul_f(float noundef %0, float noundef %1, float noundef %2, float noundef %3) #1 {
  %5 = fmul float %0, %2
  %6 = insertelement <2 x float> undef, float %5, i64 0
  %7 = fmul float %0, %3
  %8 = fmul float %1, %2
  %9 = fadd float %8, %7
  %10 = insertelement <2 x float> %6, float %9, i64 1
  ret <2 x float> %10
}

define i32 @main() #2 {
  %1 = alloca [3 x double], align 16
  %2 = alloca [3 x double], align 16
  %3 = alloca [3 x double], align 16
  %4 = alloca [3 x double], align 16
  %5 = alloca float, align 4
  %6 = alloca float, align 4
  %7 = alloca float, align 4
  %8 = alloca float, align 4
  %9 = alloca float, align 4
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %1) #10
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %1, ptr noundef nonnull align 16 dereferenceable(24) @__const.main.q, i64 24, i1 false)
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %2) #10
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %2, ptr noundef nonnull align 16 dereferenceable(24) @__const.main.d, i64 24, i1 false)
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %3) #10
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %3, i8 0, i64 24, i1 false)
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %4) #10
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %4, i8 0, i64 24, i1 false)
  %10 = load i32, ptr @enzyme_dup, align 4
  call void (ptr, ...) @__enzyme_fwddiff(ptr noundef nonnull @f, i32 noundef %10, ptr noundef nonnull %1, ptr noundef nonnull %2, i32 noundef %10, ptr noundef nonnull %3, ptr noundef nonnull %4) #10
  %11 = load double, ptr %3, align 16
  %12 = fcmp oeq double %11, 8.000000e+00
  %13 = getelementptr inbounds [3 x double], ptr %3, i64 0, i64 1
  %14 = load double, ptr %13, align 8
  %15 = fcmp oeq double %14, 2.700000e+01
  %16 = select i1 %12, i1 %15, i1 false
  %17 = getelementptr inbounds [3 x double], ptr %3, i64 0, i64 2
  %18 = load double, ptr %17, align 16
  %19 = fcmp oeq double %18, 1.250000e+02
  %20 = select i1 %16, i1 %19, i1 false
  %21 = load double, ptr %4, align 16
  %22 = fcmp oeq double %21, 1.200000e+01
  %23 = select i1 %20, i1 %22, i1 false
  %24 = getelementptr inbounds [3 x double], ptr %4, i64 0, i64 1
  %25 = load double, ptr %24, align 8
  %26 = fcmp oeq double %25, 2.700000e+02
  %27 = select i1 %23, i1 %26, i1 false
  %28 = getelementptr inbounds [3 x double], ptr %4, i64 0, i64 2
  %29 = load double, ptr %28, align 16
  %30 = fcmp oeq double %29, 7.500000e+03
  %31 = select i1 %27, i1 %30, i1 false
  br i1 %31, label %32, label %45

32:
  %33 = load i32, ptr @enzyme_dup, align 4
  %34 = call float @__enzyme_fwddiff1(ptr noundef nonnull @g, i32 noundef %33, float noundef 3.000000e+00, float noundef 2.000000e+00) #10
  %35 = fcmp une float %34, 1.200000e+01
  br i1 %35, label %45, label %36

36:
  call void @llvm.lifetime.start.p0(i64 4, ptr nonnull %5) #10
  store float 3.000000e+00, ptr %5, align 4
  call void @llvm.lifetime.start.p0(i64 4, ptr nonnull %6) #10
  store float 2.000000e+00, ptr %6, align 4
  call void @llvm.lifetime.start.p0(i64 4, ptr nonnull %7) #10
  store float 5.000000e+00, ptr %7, align 4
  call void @llvm.lifetime.start.p0(i64 4, ptr nonnull %8) #10
  store float 0.000000e+00, ptr %8, align 4
  call void @llvm.lifetime.start.p0(i64 4, ptr nonnull %9) #10
  store float 0.000000e+00, ptr %9, align 4
  %37 = load i32, ptr @enzyme_dup, align 4
  %38 = load i32, ptr @enzyme_const, align 4
  call void (ptr, ...) @__enzyme_fwddiff(ptr noundef nonnull @h, i32 noundef %37, ptr noundef nonnull %5, ptr noundef nonnull %6, i32 noundef %38, ptr noundef nonnull %7, i32 noundef %37, ptr noundef nonnull %8, ptr noundef nonnull %9) #10
  %39 = load float, ptr %8, align 4
  %40 = fcmp oeq float %39, 1.500000e+01
  %41 = load float, ptr %9, align 4
  %42 = fcmp oeq float %41, 1.000000e+01
  %43 = select i1 %40, i1 %42, i1 false
  %44 = select i1 %43, i32 0, i32 3
  call void @llvm.lifetime.end.p0(i64 4, ptr nonnull %9) #10
  call void @llvm.lifetime.end.p0(i64 4, ptr nonnull %8) #10
  call void @llvm.lifetime.end.p0(i64 4, ptr nonnull %7) #10
  call void @llvm.lifetime.end.p0(i64 4, ptr nonnull %6) #10
  call void @llvm.lifetime.end.p0(i64 4, ptr nonnull %5) #10
  br label %45

45:
  %46 = phi i32 [ %44, %36 ], [ 1, %0 ], [ 2, %32 ]
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %4) #10
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %3) #10
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %2) #10
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %1) #10
  ret i32 %46
}

declare void @llvm.lifetime.start.p0(i64 immarg, ptr nocapture) #3

declare void @llvm.memcpy.p0.p0.i64(ptr noalias nocapture writeonly, ptr noalias nocapture readonly, i64, i1 immarg) #4

declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg) #5

declare void @__enzyme_fwddiff(ptr noundef, ...) #6

define internal void @f(ptr noalias nocapture noundef readonly %0, ptr noalias nocapture noundef writeonly %1) #7 {
  br label %4

3:
  ret void

4:
  %5 = phi i64 [ 0, %2 ], [ %13, %4 ]
  %6 = getelementptr inbounds double, ptr %0, i64 %5
  %7 = load double, ptr %6, align 8
  %8 = fptrunc double %7 to float
  %9 = tail call float @sq(float noundef %8)
  %10 = fpext float %9 to double
  %11 = fmul double %7, %10
  %12 = getelementptr inbounds double, ptr %1, i64 %5
  store double %11, ptr %12, align 8
  %13 = add nuw nsw i64 %5, 1
  %14 = icmp eq i64 %13, 3
  br i1 %14, label %3, label %4
}

declare float @__enzyme_fwddiff1(ptr noundef, i32 noundef, float noundef, float noundef) #6

define internal float @g(float noundef %0) #8 {
  %2 = tail call float @sq(float noundef %0)
  ret float %2
}

define internal void @h(ptr noalias nocapture noundef readonly %0, ptr noalias nocapture noundef readonly %1, ptr noalias nocapture noundef writeonly %2) #9 {
  %4 = load float, ptr %0, align 4
  %5 = load float, ptr %1, align 4
  %6 = tail call float @mul(float noundef %4, float noundef %5)
  store float %6, ptr %2, align 4
  ret void
}

declare void @llvm.lifetime.end.p0(i64 immarg, ptr nocapture) #3

attributes #0 = { nofree noinline norecurse nosync nounwind willreturn }
attributes #1 = { nofree noinline norecurse nosync nounwind willreturn }
attributes #2 = { nounwind }
attributes #3 = { nofree nosync nounwind willreturn }
attributes #4 = { nofree nounwind willreturn }
attributes #5 = { nofree nounwind willreturn }
attributes #6 = { nounwind }
attributes #7 = { nofree norecurse nosync nounwind }
attributes #8 = { nofree norecurse nosync nounwind willreturn }
attributes #9 = { nofree norecurse nosync nounwind willreturn }
attributes #10 = { nounwind }
