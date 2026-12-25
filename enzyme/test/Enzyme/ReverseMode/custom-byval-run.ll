; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S -o %t && %lli %t; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %t -passes="default<O2>" -S -o %t.opt && %lli %t.opt; fi

; Rules for functions that take a struct through a pointer with `byval`, as the
; C ABI does for one of more than 16 bytes. The function that Enzyme calls the
; rule from must take and pass it on the same way: without that, it copied the
; pointer as if it were the struct.
; Made from this C program with clang -O1:
;
;   extern int enzyme_dup, enzyme_const; void __enzyme_autodiff(void*, ...);
;   #define NI __attribute__((noinline)) static
;   struct big { double v[4]; };
;   /* A struct that is passed by value and has a shadow. */
;   NI void sum4(struct big b, double* restrict y) { *y = b.v[0] * b.v[1] + b.v[2] * b.v[3]; }
;   NI void sum4_a(struct big b, struct big* db, double* restrict y, double* dy) { *y = b.v[0] * b.v[1] + b.v[2] * b.v[3]; }
;   NI void sum4_r(struct big b, struct big* db, double* y, double* dy) { double c = *dy; *dy = 0; db->v[0] += c * b.v[1]; db->v[1] += c * b.v[0]; db->v[2] += c * b.v[3]; db->v[3] += c * b.v[2]; }
;   __attribute__((used)) void* __enzyme_register_gradient_sum4[3] = {sum4, sum4_a, sum4_r};
;   /* Another struct by value that is constant, and a number between the two. */
;   NI void dotk(struct big b, double k, struct big w, double* restrict y) { *y = k * (b.v[0] * w.v[0] + b.v[1] * w.v[1] + b.v[2] * w.v[2] + b.v[3] * w.v[3]); }
;   NI void dotk_a(struct big b, struct big* db, double k, struct big w, struct big* dw, double* restrict y, double* dy) { *y = k * (b.v[0] * w.v[0] + b.v[1] * w.v[1] + b.v[2] * w.v[2] + b.v[3] * w.v[3]); }
;   NI double dotk_r(struct big b, struct big* db, double k, struct big w, struct big* dw, double* y, double* dy) { double c = *dy; *dy = 0; db->v[0] += c * k * w.v[0]; db->v[1] += c * k * w.v[1]; db->v[2] += c * k * w.v[2]; db->v[3] += c * k * w.v[3]; return 0; }
;   __attribute__((used)) void* __enzyme_register_gradient_dotk[3] = {dotk, dotk_a, dotk_r};
;   static void f(const double* restrict q, double* restrict o) { struct big b = {{q[0], q[1], q[2], q[0]}}; sum4(b, o); }
;   static void g(const double* restrict q, const double* restrict c, double* restrict o) { struct big b = {{q[0], q[1], q[2], q[0]}}, w = {{c[0], c[1], c[2], c[3]}}; dotk(b, 2.0, w, o); }
;   int main(void) {
;     double q[3] = {2, 3, 5}, c[4] = {1, 2, 3, 4}, d[3] = {0, 0, 0}, e[3] = {0, 0, 0}, o = 0, od = 1, p = 0, pd = 1;
;     __enzyme_autodiff((void*)f, enzyme_dup, q, d, enzyme_dup, &o, &od);
;     __enzyme_autodiff((void*)g, enzyme_dup, q, e, enzyme_const, c, enzyme_dup, &p, &pd);
;     if (!(o == 16 && d[0] == 8 && d[1] == 2 && d[2] == 2)) return 1;
;     if (!(p == 62 && e[0] == 10 && e[1] == 4 && e[2] == 6)) return 2;
;     return 0;
;   }

%struct.big = type { [4 x double] }

@__enzyme_register_gradient_sum4 = global [3 x ptr] [ptr @sum4, ptr @sum4_a, ptr @sum4_r], align 16
@__enzyme_register_gradient_dotk = global [3 x ptr] [ptr @dotk, ptr @dotk_a, ptr @dotk_r], align 16
@__const.main.q = private unnamed_addr constant [3 x double] [double 2.000000e+00, double 3.000000e+00, double 5.000000e+00], align 16
@__const.main.c = private unnamed_addr constant [4 x double] [double 1.000000e+00, double 2.000000e+00, double 3.000000e+00, double 4.000000e+00], align 16
@enzyme_dup = external global i32, align 4
@enzyme_const = external global i32, align 4
@llvm.compiler.used = appending global [2 x ptr] [ptr @__enzyme_register_gradient_dotk, ptr @__enzyme_register_gradient_sum4], section "llvm.metadata"

define internal void @sum4(ptr nocapture noundef readonly byval(%struct.big) align 8 %0, ptr noalias nocapture noundef writeonly %1) #0 {
  %3 = load double, ptr %0, align 8
  %4 = getelementptr inbounds [4 x double], ptr %0, i64 0, i64 1
  %5 = load double, ptr %4, align 8
  %6 = fmul double %3, %5
  %7 = getelementptr inbounds [4 x double], ptr %0, i64 0, i64 2
  %8 = load double, ptr %7, align 8
  %9 = getelementptr inbounds [4 x double], ptr %0, i64 0, i64 3
  %10 = load double, ptr %9, align 8
  %11 = fmul double %8, %10
  %12 = fadd double %6, %11
  store double %12, ptr %1, align 8
  ret void
}

define internal void @sum4_a(ptr nocapture noundef readonly byval(%struct.big) align 8 %0, ptr nocapture readnone %1, ptr noalias nocapture noundef writeonly %2, ptr nocapture readnone %3) #0 {
  %5 = load double, ptr %0, align 8
  %6 = getelementptr inbounds [4 x double], ptr %0, i64 0, i64 1
  %7 = load double, ptr %6, align 8
  %8 = fmul double %5, %7
  %9 = getelementptr inbounds [4 x double], ptr %0, i64 0, i64 2
  %10 = load double, ptr %9, align 8
  %11 = getelementptr inbounds [4 x double], ptr %0, i64 0, i64 3
  %12 = load double, ptr %11, align 8
  %13 = fmul double %10, %12
  %14 = fadd double %8, %13
  store double %14, ptr %2, align 8
  ret void
}

define internal void @sum4_r(ptr nocapture noundef readonly byval(%struct.big) align 8 %0, ptr nocapture noundef %1, ptr nocapture readnone %2, ptr nocapture noundef %3) #0 {
  %5 = load double, ptr %3, align 8
  store double 0.000000e+00, ptr %3, align 8
  %6 = getelementptr inbounds [4 x double], ptr %0, i64 0, i64 1
  %7 = load double, ptr %6, align 8
  %8 = fmul double %5, %7
  %9 = load double, ptr %1, align 8
  %10 = fadd double %9, %8
  store double %10, ptr %1, align 8
  %11 = load double, ptr %0, align 8
  %12 = fmul double %5, %11
  %13 = getelementptr inbounds [4 x double], ptr %1, i64 0, i64 1
  %14 = load double, ptr %13, align 8
  %15 = fadd double %14, %12
  store double %15, ptr %13, align 8
  %16 = getelementptr inbounds [4 x double], ptr %0, i64 0, i64 3
  %17 = load double, ptr %16, align 8
  %18 = fmul double %5, %17
  %19 = getelementptr inbounds [4 x double], ptr %1, i64 0, i64 2
  %20 = load double, ptr %19, align 8
  %21 = fadd double %20, %18
  store double %21, ptr %19, align 8
  %22 = getelementptr inbounds [4 x double], ptr %0, i64 0, i64 2
  %23 = load double, ptr %22, align 8
  %24 = fmul double %5, %23
  %25 = getelementptr inbounds [4 x double], ptr %1, i64 0, i64 3
  %26 = load double, ptr %25, align 8
  %27 = fadd double %26, %24
  store double %27, ptr %25, align 8
  ret void
}

define internal void @dotk(ptr nocapture noundef readonly byval(%struct.big) align 8 %0, double noundef %1, ptr nocapture noundef readonly byval(%struct.big) align 8 %2, ptr noalias nocapture noundef writeonly %3) #0 {
  %5 = load double, ptr %0, align 8
  %6 = load double, ptr %2, align 8
  %7 = fmul double %5, %6
  %8 = getelementptr inbounds [4 x double], ptr %0, i64 0, i64 1
  %9 = load double, ptr %8, align 8
  %10 = getelementptr inbounds [4 x double], ptr %2, i64 0, i64 1
  %11 = load double, ptr %10, align 8
  %12 = fmul double %9, %11
  %13 = fadd double %7, %12
  %14 = getelementptr inbounds [4 x double], ptr %0, i64 0, i64 2
  %15 = load double, ptr %14, align 8
  %16 = getelementptr inbounds [4 x double], ptr %2, i64 0, i64 2
  %17 = load double, ptr %16, align 8
  %18 = fmul double %15, %17
  %19 = fadd double %13, %18
  %20 = getelementptr inbounds [4 x double], ptr %0, i64 0, i64 3
  %21 = load double, ptr %20, align 8
  %22 = getelementptr inbounds [4 x double], ptr %2, i64 0, i64 3
  %23 = load double, ptr %22, align 8
  %24 = fmul double %21, %23
  %25 = fadd double %19, %24
  %26 = fmul double %25, %1
  store double %26, ptr %3, align 8
  ret void
}

define internal void @dotk_a(ptr nocapture noundef readonly byval(%struct.big) align 8 %0, ptr nocapture readnone %1, double noundef %2, ptr nocapture noundef readonly byval(%struct.big) align 8 %3, ptr nocapture readnone %4, ptr noalias nocapture noundef writeonly %5, ptr nocapture readnone %6) #0 {
  %8 = load double, ptr %0, align 8
  %9 = load double, ptr %3, align 8
  %10 = fmul double %8, %9
  %11 = getelementptr inbounds [4 x double], ptr %0, i64 0, i64 1
  %12 = load double, ptr %11, align 8
  %13 = getelementptr inbounds [4 x double], ptr %3, i64 0, i64 1
  %14 = load double, ptr %13, align 8
  %15 = fmul double %12, %14
  %16 = fadd double %10, %15
  %17 = getelementptr inbounds [4 x double], ptr %0, i64 0, i64 2
  %18 = load double, ptr %17, align 8
  %19 = getelementptr inbounds [4 x double], ptr %3, i64 0, i64 2
  %20 = load double, ptr %19, align 8
  %21 = fmul double %18, %20
  %22 = fadd double %16, %21
  %23 = getelementptr inbounds [4 x double], ptr %0, i64 0, i64 3
  %24 = load double, ptr %23, align 8
  %25 = getelementptr inbounds [4 x double], ptr %3, i64 0, i64 3
  %26 = load double, ptr %25, align 8
  %27 = fmul double %24, %26
  %28 = fadd double %22, %27
  %29 = fmul double %28, %2
  store double %29, ptr %5, align 8
  ret void
}

define internal double @dotk_r(ptr nocapture noundef readnone byval(%struct.big) align 8 %0, ptr nocapture noundef %1, double noundef %2, ptr nocapture noundef readonly byval(%struct.big) align 8 %3, ptr nocapture readnone %4, ptr nocapture readnone %5, ptr nocapture noundef %6) #0 {
  %8 = load double, ptr %6, align 8
  store double 0.000000e+00, ptr %6, align 8
  %9 = fmul double %8, %2
  %10 = load double, ptr %3, align 8
  %11 = fmul double %9, %10
  %12 = load double, ptr %1, align 8
  %13 = fadd double %12, %11
  store double %13, ptr %1, align 8
  %14 = getelementptr inbounds [4 x double], ptr %3, i64 0, i64 1
  %15 = load double, ptr %14, align 8
  %16 = fmul double %9, %15
  %17 = getelementptr inbounds [4 x double], ptr %1, i64 0, i64 1
  %18 = load double, ptr %17, align 8
  %19 = fadd double %18, %16
  store double %19, ptr %17, align 8
  %20 = getelementptr inbounds [4 x double], ptr %3, i64 0, i64 2
  %21 = load double, ptr %20, align 8
  %22 = fmul double %9, %21
  %23 = getelementptr inbounds [4 x double], ptr %1, i64 0, i64 2
  %24 = load double, ptr %23, align 8
  %25 = fadd double %24, %22
  store double %25, ptr %23, align 8
  %26 = getelementptr inbounds [4 x double], ptr %3, i64 0, i64 3
  %27 = load double, ptr %26, align 8
  %28 = fmul double %9, %27
  %29 = getelementptr inbounds [4 x double], ptr %1, i64 0, i64 3
  %30 = load double, ptr %29, align 8
  %31 = fadd double %30, %28
  store double %31, ptr %29, align 8
  ret double 0.000000e+00
}

define i32 @main() #1 {
  %1 = alloca [3 x double], align 16
  %2 = alloca [4 x double], align 16
  %3 = alloca [3 x double], align 16
  %4 = alloca [3 x double], align 16
  %5 = alloca double, align 8
  %6 = alloca double, align 8
  %7 = alloca double, align 8
  %8 = alloca double, align 8
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %1) #7
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %1, ptr noundef nonnull align 16 dereferenceable(24) @__const.main.q, i64 24, i1 false)
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %2) #7
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %2, ptr noundef nonnull align 16 dereferenceable(32) @__const.main.c, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %3) #7
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %3, i8 0, i64 24, i1 false)
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %4) #7
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %4, i8 0, i64 24, i1 false)
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %5) #7
  store double 0.000000e+00, ptr %5, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %6) #7
  store double 1.000000e+00, ptr %6, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %7) #7
  store double 0.000000e+00, ptr %7, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %8) #7
  store double 1.000000e+00, ptr %8, align 8
  %9 = load i32, ptr @enzyme_dup, align 4
  call void (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @f, i32 noundef %9, ptr noundef nonnull %1, ptr noundef nonnull %3, i32 noundef %9, ptr noundef nonnull %5, ptr noundef nonnull %6) #7
  %10 = load i32, ptr @enzyme_dup, align 4
  %11 = load i32, ptr @enzyme_const, align 4
  call void (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @g, i32 noundef %10, ptr noundef nonnull %1, ptr noundef nonnull %4, i32 noundef %11, ptr noundef nonnull %2, i32 noundef %10, ptr noundef nonnull %7, ptr noundef nonnull %8) #7
  %12 = load double, ptr %5, align 8
  %13 = fcmp oeq double %12, 1.600000e+01
  %14 = load double, ptr %3, align 16
  %15 = fcmp oeq double %14, 8.000000e+00
  %16 = select i1 %13, i1 %15, i1 false
  %17 = getelementptr inbounds [3 x double], ptr %3, i64 0, i64 1
  %18 = load double, ptr %17, align 8
  %19 = fcmp oeq double %18, 2.000000e+00
  %20 = select i1 %16, i1 %19, i1 false
  %21 = getelementptr inbounds [3 x double], ptr %3, i64 0, i64 2
  %22 = load double, ptr %21, align 16
  %23 = fcmp oeq double %22, 2.000000e+00
  %24 = select i1 %20, i1 %23, i1 false
  br i1 %24, label %25, label %40

25:
  %26 = load double, ptr %7, align 8
  %27 = fcmp oeq double %26, 6.200000e+01
  %28 = load double, ptr %4, align 16
  %29 = fcmp oeq double %28, 1.000000e+01
  %30 = select i1 %27, i1 %29, i1 false
  %31 = getelementptr inbounds [3 x double], ptr %4, i64 0, i64 1
  %32 = load double, ptr %31, align 8
  %33 = fcmp oeq double %32, 4.000000e+00
  %34 = select i1 %30, i1 %33, i1 false
  %35 = getelementptr inbounds [3 x double], ptr %4, i64 0, i64 2
  %36 = load double, ptr %35, align 16
  %37 = fcmp oeq double %36, 6.000000e+00
  %38 = select i1 %34, i1 %37, i1 false
  %39 = select i1 %38, i32 0, i32 2
  br label %40

40:
  %41 = phi i32 [ 1, %0 ], [ %39, %25 ]
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %8) #7
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %7) #7
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %6) #7
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %5) #7
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %4) #7
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %3) #7
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %2) #7
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %1) #7
  ret i32 %41
}

declare void @llvm.lifetime.start.p0(i64 immarg, ptr nocapture) #2

declare void @llvm.memcpy.p0.p0.i64(ptr noalias nocapture writeonly, ptr noalias nocapture readonly, i64, i1 immarg) #3

declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg) #4

declare void @__enzyme_autodiff(ptr noundef, ...) #5

define internal void @f(ptr noalias nocapture noundef readonly %0, ptr noalias nocapture noundef writeonly %1) #6 {
  %3 = alloca %struct.big, align 8
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %3) #7
  %4 = load double, ptr %0, align 8
  store double %4, ptr %3, align 8
  %5 = getelementptr inbounds double, ptr %3, i64 1
  %6 = getelementptr inbounds double, ptr %0, i64 1
  %7 = load double, ptr %6, align 8
  store double %7, ptr %5, align 8
  %8 = getelementptr inbounds double, ptr %3, i64 2
  %9 = getelementptr inbounds double, ptr %0, i64 2
  %10 = load double, ptr %9, align 8
  store double %10, ptr %8, align 8
  %11 = getelementptr inbounds double, ptr %3, i64 3
  store double %4, ptr %11, align 8
  tail call void @sum4(ptr noundef nonnull byval(%struct.big) align 8 %3, ptr noundef %1)
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %3) #7
  ret void
}

define internal void @g(ptr noalias nocapture noundef readonly %0, ptr noalias nocapture noundef readonly %1, ptr noalias nocapture noundef writeonly %2) #6 {
  %4 = alloca %struct.big, align 8
  %5 = alloca %struct.big, align 8
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %4) #7
  %6 = load double, ptr %0, align 8
  store double %6, ptr %4, align 8
  %7 = getelementptr inbounds double, ptr %4, i64 1
  %8 = getelementptr inbounds double, ptr %0, i64 1
  %9 = load double, ptr %8, align 8
  store double %9, ptr %7, align 8
  %10 = getelementptr inbounds double, ptr %4, i64 2
  %11 = getelementptr inbounds double, ptr %0, i64 2
  %12 = load double, ptr %11, align 8
  store double %12, ptr %10, align 8
  %13 = getelementptr inbounds double, ptr %4, i64 3
  store double %6, ptr %13, align 8
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %5) #7
  %14 = load double, ptr %1, align 8
  store double %14, ptr %5, align 8
  %15 = getelementptr inbounds double, ptr %5, i64 1
  %16 = getelementptr inbounds double, ptr %1, i64 1
  %17 = load double, ptr %16, align 8
  store double %17, ptr %15, align 8
  %18 = getelementptr inbounds double, ptr %5, i64 2
  %19 = getelementptr inbounds double, ptr %1, i64 2
  %20 = load double, ptr %19, align 8
  store double %20, ptr %18, align 8
  %21 = getelementptr inbounds double, ptr %5, i64 3
  %22 = getelementptr inbounds double, ptr %1, i64 3
  %23 = load double, ptr %22, align 8
  store double %23, ptr %21, align 8
  tail call void @dotk(ptr noundef nonnull byval(%struct.big) align 8 %4, double noundef 2.000000e+00, ptr noundef nonnull byval(%struct.big) align 8 %5, ptr noundef %2)
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %5) #7
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %4) #7
  ret void
}

declare void @llvm.lifetime.end.p0(i64 immarg, ptr nocapture) #2

attributes #0 = { nofree noinline norecurse nosync nounwind willreturn }
attributes #1 = { nounwind }
attributes #2 = { nofree nosync nounwind willreturn }
attributes #3 = { nofree nounwind willreturn }
attributes #4 = { nofree nounwind willreturn }
attributes #5 = { nounwind }
attributes #6 = { nofree nosync nounwind willreturn }
attributes #7 = { nounwind }
