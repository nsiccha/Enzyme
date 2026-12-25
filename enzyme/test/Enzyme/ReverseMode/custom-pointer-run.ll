; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S -o %t && %lli %t; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %t -passes="default<O2>" -S -o %t.opt && %lli %t.opt; fi

; Functions with a rule that are called through a pointer. The caller expects of
; any function that the augmented pass returns a pointer for the tape first and
; that the reverse pass takes it last. These rules have no tape, a number, two
; numbers or a struct by value, which the loop has overwritten when the reverse
; pass runs.
; Made from this C program with clang -O1:
;
;   extern int enzyme_dup; void __enzyme_autodiff(void*, ...);
;   #define NI __attribute__((noinline)) static
;   #define RULE __attribute__((used)) void*
;   #define R restrict
;   struct big { double v[4]; }; struct two { double a, b; };
;   /* No tape and no value. */
;   NI void none(const double* R x, double* R y) { *y = *x * *x; }
;   NI void none_a(const double* R x, double* dx, double* R y, double* dy) { *y = *x * *x; }
;   NI void none_r(const double* x, double* dx, double* y, double* dy) { double c = *dy; *dy = 0; *dx += 2 * *x * c; }
;   RULE __enzyme_register_gradient_none[3] = {none, none_a, none_r};
;   /* A number as the tape. */
;   NI void number(const double* R x, double* R y) { *y = *x * *x; }
;   NI double number_a(const double* R x, double* dx, double* R y, double* dy) { *y = *x * *x; return 2 * *x; }
;   NI void number_r(const double* x, double* dx, double* y, double* dy, double t) { double c = *dy; *dy = 0; *dx += t * c; }
;   RULE __enzyme_register_gradient_number[3] = {number, number_a, number_r};
;   /* Two numbers as the tape. */
;   NI void pair(const double* R x, double* R y) { *y = *x * *x; }
;   NI struct two pair_a(const double* R x, double* dx, double* R y, double* dy) { struct two t = {*x, 2}; *y = *x * *x; return t; }
;   NI void pair_r(const double* x, double* dx, double* y, double* dy, struct two t) { double c = *dy; *dy = 0; *dx += t.a * t.b * c; }
;   RULE __enzyme_register_gradient_pair[3] = {pair, pair_a, pair_r};
;   /* A struct by value, which the caller has overwritten when the reverse runs. */
;   NI void large(struct big b, double* R y) { *y = b.v[0] * b.v[1]; }
;   NI void large_a(struct big b, struct big* db, double* R y, double* dy) { *y = b.v[0] * b.v[1]; }
;   NI void large_r(struct big b, struct big* db, double* y, double* dy) { double c = *dy; *dy = 0; db->v[0] += c * b.v[1]; db->v[1] += c * b.v[0]; }
;   RULE __enzyme_register_gradient_large[3] = {large, large_a, large_r};
;   /* Numbers in, a value out. */
;   NI double value(double x, double y) { return x * y; }
;   NI double value_a(double x, double y) { return x * y; }
;   NI struct two value_r(double x, double y, double c) { struct two r = {c * y, c * x}; return r; }
;   RULE __enzyme_register_gradient_value[3] = {value, value_a, value_r};
;   typedef void (*fn)(const double* R, double* R);
;   fn volatile pick[3] = {none, number, pair}; void (*volatile picklarge)(struct big, double* R) = large; double (*volatile pickvalue)(double, double) = value;
;   static void f0(const double* R q, double* R o) { fn p = pick[0]; for (int i = 0; i < 3; i++) p(q + i, o + i); }
;   static void f1(const double* R q, double* R o) { fn p = pick[1]; for (int i = 0; i < 3; i++) p(q + i, o + i); }
;   static void f2(const double* R q, double* R o) { fn p = pick[2]; for (int i = 0; i < 3; i++) p(q + i, o + i); }
;   static void f3(const double* R q, double* R o) { void (*p)(struct big, double* R) = picklarge; for (int i = 0; i < 3; i++) { struct big b = {{q[i], q[i], 1, 2}}; p(b, o + i); } }
;   static void f4(const double* R q, double* R o) { double (*p)(double, double) = pickvalue; for (int i = 0; i < 3; i++) o[i] = p(q[i], q[i]); }
;   NI int wrong(const double* o, const double* d) { return !(o[0] == 4 && o[1] == 9 && o[2] == 25 && d[0] == 4 && d[1] == 60 && d[2] == 1000); }
;   #define TRY(f, code) { double q[3] = {2, 3, 5}, o[3] = {0, 0, 0}, d[3] = {0, 0, 0}, od[3] = {1, 10, 100}; __enzyme_autodiff((void*)f, enzyme_dup, q, d, enzyme_dup, o, od); if (wrong(o, d)) return code; }
;   int main(void) { TRY(f0, 1) TRY(f1, 2) TRY(f2, 3) TRY(f3, 4) TRY(f4, 5) return 0; }

%struct.big = type { [4 x double] }

@__enzyme_register_gradient_none = global [3 x ptr] [ptr @none, ptr @none_a, ptr @none_r], align 16
@__enzyme_register_gradient_number = global [3 x ptr] [ptr @number, ptr @number_a, ptr @number_r], align 16
@__enzyme_register_gradient_pair = global [3 x ptr] [ptr @pair, ptr @pair_a, ptr @pair_r], align 16
@__enzyme_register_gradient_large = global [3 x ptr] [ptr @large, ptr @large_a, ptr @large_r], align 16
@__enzyme_register_gradient_value = global [3 x ptr] [ptr @value, ptr @value_a, ptr @value_r], align 16
@pick = global [3 x ptr] [ptr @none, ptr @number, ptr @pair], align 16
@picklarge = global ptr @large, align 8
@pickvalue = global ptr @value, align 8
@enzyme_dup = external global i32, align 4
@__const.main.q.7 = private unnamed_addr constant [3 x double] [double 2.000000e+00, double 3.000000e+00, double 5.000000e+00], align 16
@__const.main.od.8 = private unnamed_addr constant [3 x double] [double 1.000000e+00, double 1.000000e+01, double 1.000000e+02], align 16
@llvm.compiler.used = appending global [5 x ptr] [ptr @__enzyme_register_gradient_large, ptr @__enzyme_register_gradient_none, ptr @__enzyme_register_gradient_number, ptr @__enzyme_register_gradient_pair, ptr @__enzyme_register_gradient_value], section "llvm.metadata"

define internal void @none(ptr noalias nocapture noundef readonly %0, ptr noalias nocapture noundef writeonly %1) #0 {
  %3 = load double, ptr %0, align 8
  %4 = fmul double %3, %3
  store double %4, ptr %1, align 8
  ret void
}

define internal void @none_a(ptr noalias nocapture noundef readonly %0, ptr nocapture readnone %1, ptr noalias nocapture noundef writeonly %2, ptr nocapture readnone %3) #0 {
  %5 = load double, ptr %0, align 8
  %6 = fmul double %5, %5
  store double %6, ptr %2, align 8
  ret void
}

define internal void @none_r(ptr nocapture noundef readonly %0, ptr nocapture noundef %1, ptr nocapture readnone %2, ptr nocapture noundef %3) #0 {
  %5 = load double, ptr %3, align 8
  store double 0.000000e+00, ptr %3, align 8
  %6 = load double, ptr %0, align 8
  %7 = fmul double %6, 2.000000e+00
  %8 = fmul double %5, %7
  %9 = load double, ptr %1, align 8
  %10 = fadd double %9, %8
  store double %10, ptr %1, align 8
  ret void
}

define internal void @number(ptr noalias nocapture noundef readonly %0, ptr noalias nocapture noundef writeonly %1) #0 {
  %3 = load double, ptr %0, align 8
  %4 = fmul double %3, %3
  store double %4, ptr %1, align 8
  ret void
}

define internal double @number_a(ptr noalias nocapture noundef readonly %0, ptr nocapture readnone %1, ptr noalias nocapture noundef writeonly %2, ptr nocapture readnone %3) #0 {
  %5 = load double, ptr %0, align 8
  %6 = fmul double %5, %5
  store double %6, ptr %2, align 8
  %7 = fmul double %5, 2.000000e+00
  ret double %7
}

define internal void @number_r(ptr nocapture readnone %0, ptr nocapture noundef %1, ptr nocapture readnone %2, ptr nocapture noundef %3, double noundef %4) #0 {
  %6 = load double, ptr %3, align 8
  store double 0.000000e+00, ptr %3, align 8
  %7 = fmul double %6, %4
  %8 = load double, ptr %1, align 8
  %9 = fadd double %7, %8
  store double %9, ptr %1, align 8
  ret void
}

define internal void @pair(ptr noalias nocapture noundef readonly %0, ptr noalias nocapture noundef writeonly %1) #0 {
  %3 = load double, ptr %0, align 8
  %4 = fmul double %3, %3
  store double %4, ptr %1, align 8
  ret void
}

define internal { double, double } @pair_a(ptr noalias nocapture noundef readonly %0, ptr nocapture readnone %1, ptr noalias nocapture noundef writeonly %2, ptr nocapture readnone %3) #0 {
  %5 = load double, ptr %0, align 8
  %6 = fmul double %5, %5
  store double %6, ptr %2, align 8
  %7 = insertvalue { double, double } poison, double %5, 0
  %8 = insertvalue { double, double } %7, double 2.000000e+00, 1
  ret { double, double } %8
}

define internal void @pair_r(ptr nocapture readnone %0, ptr nocapture noundef %1, ptr nocapture readnone %2, ptr nocapture noundef %3, double %4, double %5) #0 {
  %7 = load double, ptr %3, align 8
  store double 0.000000e+00, ptr %3, align 8
  %8 = fmul double %4, %5
  %9 = fmul double %8, %7
  %10 = load double, ptr %1, align 8
  %11 = fadd double %9, %10
  store double %11, ptr %1, align 8
  ret void
}

define internal void @large(ptr nocapture noundef readonly byval(%struct.big) align 8 %0, ptr noalias nocapture noundef writeonly %1) #0 {
  %3 = load double, ptr %0, align 8
  %4 = getelementptr inbounds [4 x double], ptr %0, i64 0, i64 1
  %5 = load double, ptr %4, align 8
  %6 = fmul double %3, %5
  store double %6, ptr %1, align 8
  ret void
}

define internal void @large_a(ptr nocapture noundef readonly byval(%struct.big) align 8 %0, ptr nocapture readnone %1, ptr noalias nocapture noundef writeonly %2, ptr nocapture readnone %3) #0 {
  %5 = load double, ptr %0, align 8
  %6 = getelementptr inbounds [4 x double], ptr %0, i64 0, i64 1
  %7 = load double, ptr %6, align 8
  %8 = fmul double %5, %7
  store double %8, ptr %2, align 8
  ret void
}

define internal void @large_r(ptr nocapture noundef readonly byval(%struct.big) align 8 %0, ptr nocapture noundef %1, ptr nocapture readnone %2, ptr nocapture noundef %3) #0 {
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
  ret void
}

define internal double @value(double noundef %0, double noundef %1) #1 {
  %3 = fmul double %0, %1
  ret double %3
}

define internal double @value_a(double noundef %0, double noundef %1) #1 {
  %3 = fmul double %0, %1
  ret double %3
}

define internal { double, double } @value_r(double noundef %0, double noundef %1, double noundef %2) #1 {
  %4 = fmul double %1, %2
  %5 = fmul double %0, %2
  %6 = insertvalue { double, double } poison, double %4, 0
  %7 = insertvalue { double, double } %6, double %5, 1
  ret { double, double } %7
}

define i32 @main() #2 {
  %1 = alloca [3 x double], align 16
  %2 = alloca [3 x double], align 16
  %3 = alloca [3 x double], align 16
  %4 = alloca [3 x double], align 16
  %5 = alloca [3 x double], align 16
  %6 = alloca [3 x double], align 16
  %7 = alloca [3 x double], align 16
  %8 = alloca [3 x double], align 16
  %9 = alloca [3 x double], align 16
  %10 = alloca [3 x double], align 16
  %11 = alloca [3 x double], align 16
  %12 = alloca [3 x double], align 16
  %13 = alloca [3 x double], align 16
  %14 = alloca [3 x double], align 16
  %15 = alloca [3 x double], align 16
  %16 = alloca [3 x double], align 16
  %17 = alloca [3 x double], align 16
  %18 = alloca [3 x double], align 16
  %19 = alloca [3 x double], align 16
  %20 = alloca [3 x double], align 16
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %1) #8
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %1, ptr noundef nonnull align 16 dereferenceable(24) @__const.main.q.7, i64 24, i1 false)
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %2) #8
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %2, i8 0, i64 24, i1 false)
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %3) #8
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %3, i8 0, i64 24, i1 false)
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %4) #8
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %4, ptr noundef nonnull align 16 dereferenceable(24) @__const.main.od.8, i64 24, i1 false)
  %21 = load i32, ptr @enzyme_dup, align 4
  call void (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @f0, i32 noundef %21, ptr noundef nonnull %1, ptr noundef nonnull %3, i32 noundef %21, ptr noundef nonnull %2, ptr noundef nonnull %4) #8
  %22 = call fastcc i32 @wrong(ptr noundef nonnull %2, ptr noundef nonnull %3)
  %23 = icmp ne i32 %22, 0
  %24 = zext i1 %23 to i32
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %4) #8
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %3) #8
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %2) #8
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %1) #8
  br i1 %23, label %45, label %25

25:
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %5) #8
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %5, ptr noundef nonnull align 16 dereferenceable(24) @__const.main.q.7, i64 24, i1 false)
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %6) #8
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %6, i8 0, i64 24, i1 false)
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %7) #8
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %7, i8 0, i64 24, i1 false)
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %8) #8
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %8, ptr noundef nonnull align 16 dereferenceable(24) @__const.main.od.8, i64 24, i1 false)
  %26 = load i32, ptr @enzyme_dup, align 4
  call void (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @f1, i32 noundef %26, ptr noundef nonnull %5, ptr noundef nonnull %7, i32 noundef %26, ptr noundef nonnull %6, ptr noundef nonnull %8) #8
  %27 = call fastcc i32 @wrong(ptr noundef nonnull %6, ptr noundef nonnull %7)
  %28 = icmp eq i32 %27, 0
  %29 = select i1 %28, i32 %24, i32 2
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %8) #8
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %7) #8
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %6) #8
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %5) #8
  br i1 %28, label %30, label %45

30:
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %9) #8
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %9, ptr noundef nonnull align 16 dereferenceable(24) @__const.main.q.7, i64 24, i1 false)
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %10) #8
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %10, i8 0, i64 24, i1 false)
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %11) #8
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %11, i8 0, i64 24, i1 false)
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %12) #8
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %12, ptr noundef nonnull align 16 dereferenceable(24) @__const.main.od.8, i64 24, i1 false)
  %31 = load i32, ptr @enzyme_dup, align 4
  call void (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @f2, i32 noundef %31, ptr noundef nonnull %9, ptr noundef nonnull %11, i32 noundef %31, ptr noundef nonnull %10, ptr noundef nonnull %12) #8
  %32 = call fastcc i32 @wrong(ptr noundef nonnull %10, ptr noundef nonnull %11)
  %33 = icmp eq i32 %32, 0
  %34 = select i1 %33, i32 %29, i32 3
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %12) #8
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %11) #8
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %10) #8
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %9) #8
  br i1 %33, label %35, label %45

35:
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %13) #8
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %13, ptr noundef nonnull align 16 dereferenceable(24) @__const.main.q.7, i64 24, i1 false)
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %14) #8
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %14, i8 0, i64 24, i1 false)
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %15) #8
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %15, i8 0, i64 24, i1 false)
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %16) #8
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %16, ptr noundef nonnull align 16 dereferenceable(24) @__const.main.od.8, i64 24, i1 false)
  %36 = load i32, ptr @enzyme_dup, align 4
  call void (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @f3, i32 noundef %36, ptr noundef nonnull %13, ptr noundef nonnull %15, i32 noundef %36, ptr noundef nonnull %14, ptr noundef nonnull %16) #8
  %37 = call fastcc i32 @wrong(ptr noundef nonnull %14, ptr noundef nonnull %15)
  %38 = icmp eq i32 %37, 0
  %39 = select i1 %38, i32 %34, i32 4
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %16) #8
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %15) #8
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %14) #8
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %13) #8
  br i1 %38, label %40, label %45

40:
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %17) #8
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %17, ptr noundef nonnull align 16 dereferenceable(24) @__const.main.q.7, i64 24, i1 false)
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %18) #8
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %18, i8 0, i64 24, i1 false)
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %19) #8
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %19, i8 0, i64 24, i1 false)
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %20) #8
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %20, ptr noundef nonnull align 16 dereferenceable(24) @__const.main.od.8, i64 24, i1 false)
  %41 = load i32, ptr @enzyme_dup, align 4
  call void (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @f4, i32 noundef %41, ptr noundef nonnull %17, ptr noundef nonnull %19, i32 noundef %41, ptr noundef nonnull %18, ptr noundef nonnull %20) #8
  %42 = call fastcc i32 @wrong(ptr noundef nonnull %18, ptr noundef nonnull %19)
  %43 = icmp eq i32 %42, 0
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %20) #8
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %19) #8
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %18) #8
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %17) #8
  %44 = select i1 %43, i32 0, i32 5
  br label %45

45:
  %46 = phi i32 [ %24, %0 ], [ %29, %25 ], [ %34, %30 ], [ %39, %35 ], [ %44, %40 ]
  ret i32 %46
}

declare void @llvm.lifetime.start.p0(i64 immarg, ptr nocapture) #3

declare void @llvm.memcpy.p0.p0.i64(ptr noalias nocapture writeonly, ptr noalias nocapture readonly, i64, i1 immarg) #4

declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg) #5

declare void @__enzyme_autodiff(ptr noundef, ...) #6

define internal void @f0(ptr noalias noundef %0, ptr noalias noundef %1) #2 {
  %3 = load volatile ptr, ptr @pick, align 16
  br label %5

4:
  ret void

5:
  %6 = phi i64 [ 0, %2 ], [ %9, %5 ]
  %7 = getelementptr inbounds double, ptr %0, i64 %6
  %8 = getelementptr inbounds double, ptr %1, i64 %6
  tail call void %3(ptr noundef %7, ptr noundef %8) #8
  %9 = add nuw nsw i64 %6, 1
  %10 = icmp eq i64 %9, 3
  br i1 %10, label %4, label %5
}

define internal fastcc i32 @wrong(ptr nocapture noundef readonly %0, ptr nocapture noundef readonly %1) unnamed_addr #7 {
  %3 = load double, ptr %0, align 8
  %4 = fcmp oeq double %3, 4.000000e+00
  br i1 %4, label %5, label %25

5:
  %6 = getelementptr inbounds double, ptr %0, i64 1
  %7 = load double, ptr %6, align 8
  %8 = fcmp oeq double %7, 9.000000e+00
  br i1 %8, label %9, label %25

9:
  %10 = getelementptr inbounds double, ptr %0, i64 2
  %11 = load double, ptr %10, align 8
  %12 = fcmp oeq double %11, 2.500000e+01
  br i1 %12, label %13, label %25

13:
  %14 = load double, ptr %1, align 8
  %15 = fcmp oeq double %14, 4.000000e+00
  br i1 %15, label %16, label %25

16:
  %17 = getelementptr inbounds double, ptr %1, i64 1
  %18 = load double, ptr %17, align 8
  %19 = fcmp oeq double %18, 6.000000e+01
  br i1 %19, label %20, label %25

20:
  %21 = getelementptr inbounds double, ptr %1, i64 2
  %22 = load double, ptr %21, align 8
  %23 = fcmp une double %22, 1.000000e+03
  %24 = zext i1 %23 to i32
  br label %25

25:
  %26 = phi i32 [ 1, %16 ], [ 1, %13 ], [ 1, %9 ], [ 1, %5 ], [ 1, %2 ], [ %24, %20 ]
  ret i32 %26
}

declare void @llvm.lifetime.end.p0(i64 immarg, ptr nocapture) #3

define internal void @f1(ptr noalias noundef %0, ptr noalias noundef %1) #2 {
  %3 = load volatile ptr, ptr getelementptr inbounds ([3 x ptr], ptr @pick, i64 0, i64 1), align 8
  br label %5

4:
  ret void

5:
  %6 = phi i64 [ 0, %2 ], [ %9, %5 ]
  %7 = getelementptr inbounds double, ptr %0, i64 %6
  %8 = getelementptr inbounds double, ptr %1, i64 %6
  tail call void %3(ptr noundef %7, ptr noundef %8) #8
  %9 = add nuw nsw i64 %6, 1
  %10 = icmp eq i64 %9, 3
  br i1 %10, label %4, label %5
}

define internal void @f2(ptr noalias noundef %0, ptr noalias noundef %1) #2 {
  %3 = load volatile ptr, ptr getelementptr inbounds ([3 x ptr], ptr @pick, i64 0, i64 2), align 16
  br label %5

4:
  ret void

5:
  %6 = phi i64 [ 0, %2 ], [ %9, %5 ]
  %7 = getelementptr inbounds double, ptr %0, i64 %6
  %8 = getelementptr inbounds double, ptr %1, i64 %6
  tail call void %3(ptr noundef %7, ptr noundef %8) #8
  %9 = add nuw nsw i64 %6, 1
  %10 = icmp eq i64 %9, 3
  br i1 %10, label %4, label %5
}

define internal void @f3(ptr noalias nocapture noundef readonly %0, ptr noalias noundef %1) #2 {
  %3 = alloca %struct.big, align 8
  %4 = load volatile ptr, ptr @picklarge, align 8
  %5 = getelementptr inbounds double, ptr %3, i64 1
  %6 = getelementptr inbounds double, ptr %3, i64 2
  %7 = getelementptr inbounds double, ptr %3, i64 3
  br label %9

8:
  ret void

9:
  %10 = phi i64 [ 0, %2 ], [ %14, %9 ]
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %3) #8
  %11 = getelementptr inbounds double, ptr %0, i64 %10
  %12 = load double, ptr %11, align 8
  store double %12, ptr %3, align 8
  store double %12, ptr %5, align 8
  store double 1.000000e+00, ptr %6, align 8
  store double 2.000000e+00, ptr %7, align 8
  %13 = getelementptr inbounds double, ptr %1, i64 %10
  tail call void %4(ptr noundef nonnull byval(%struct.big) align 8 %3, ptr noundef %13) #8
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %3) #8
  %14 = add nuw nsw i64 %10, 1
  %15 = icmp eq i64 %14, 3
  br i1 %15, label %8, label %9
}

define internal void @f4(ptr noalias nocapture noundef readonly %0, ptr noalias nocapture noundef writeonly %1) #2 {
  %3 = load volatile ptr, ptr @pickvalue, align 8
  br label %5

4:
  ret void

5:
  %6 = phi i64 [ 0, %2 ], [ %11, %5 ]
  %7 = getelementptr inbounds double, ptr %0, i64 %6
  %8 = load double, ptr %7, align 8
  %9 = tail call double %3(double noundef %8, double noundef %8) #8
  %10 = getelementptr inbounds double, ptr %1, i64 %6
  store double %9, ptr %10, align 8
  %11 = add nuw nsw i64 %6, 1
  %12 = icmp eq i64 %11, 3
  br i1 %12, label %4, label %5
}

attributes #0 = { nofree noinline norecurse nosync nounwind willreturn }
attributes #1 = { nofree noinline norecurse nosync nounwind willreturn }
attributes #2 = { nounwind }
attributes #3 = { nofree nosync nounwind willreturn }
attributes #4 = { nofree nounwind willreturn }
attributes #5 = { nofree nounwind willreturn }
attributes #6 = { nounwind }
attributes #7 = { nofree noinline norecurse nosync nounwind willreturn }
attributes #8 = { nounwind }
