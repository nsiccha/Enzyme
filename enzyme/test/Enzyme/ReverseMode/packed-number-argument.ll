; RUN: if [ %llvmver -ge 16 ]; then %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S %s -o %t && %lli %t; fi

; C passes a struct { float v; int n; } in one integer. The derivative of the
; number has to reach the caller, also through a second function that only
; passes the integer on. The program returns how many of the gradients are wrong.
target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-linux-gnu"

declare double @__enzyme_autodiff(...)

@x = internal global [2 x double] [double 3.000000e+00, double 5.000000e+00]
@dx = internal global [2 x double] zeroinitializer

; v * n * x[1]
define internal double @use(i64 %h, ptr %x) noinline {
entry:
  %x1 = getelementptr double, ptr %x, i64 1
  %w = load double, ptr %x1, align 8
  %t = trunc i64 %h to i32
  %f = bitcast i32 %t to float
  %v = fpext float %f to double
  %s = lshr i64 %h, 32
  %i = trunc i64 %s to i32
  %n = sitofp i32 %i to double
  %r0 = fmul double %v, %n
  %r = fmul double %r0, %w
  ret double %r
}

define internal double @onward(i64 %h, ptr %x) noinline {
entry:
  %r = call double @use(i64 %h, ptr %x)
  ret double %r
}

; The struct is { x[0] * x[0], x[0] > 0 }.
define internal double @direct(ptr %x) {
entry:
  %v = load double, ptr %x, align 8
  %f = fptrunc double %v to float
  %m = fmul float %f, %f
  %b = bitcast float %m to i32
  %z = zext i32 %b to i64
  %c = fcmp ogt double %v, 0.000000e+00
  %n = zext i1 %c to i32
  %nz = zext i32 %n to i64
  %ns = shl nuw i64 %nz, 32
  %o = or i64 %ns, %z
  %r = call double @use(i64 %o, ptr %x)
  ret double %r
}

define internal double @twice(ptr %x) {
entry:
  %v = load double, ptr %x, align 8
  %f = fptrunc double %v to float
  %m = fmul float %f, %f
  %b = bitcast float %m to i32
  %z = zext i32 %b to i64
  %c = fcmp ogt double %v, 0.000000e+00
  %n = zext i1 %c to i32
  %nz = zext i32 %n to i64
  %ns = shl nuw i64 %nz, 32
  %o = or i64 %ns, %z
  %r = call double @onward(i64 %o, ptr %x)
  ret double %r
}

; Whether the gradient differs from { 30, 9 }. Clears it.
define internal i32 @wrong() noinline {
entry:
  %p1 = getelementptr double, ptr @dx, i64 1
  %g0 = load double, ptr @dx, align 8
  %g1 = load double, ptr %p1, align 8
  store [2 x double] zeroinitializer, ptr @dx, align 8
  %w0 = fcmp une double %g0, 3.000000e+01
  %w1 = fcmp une double %g1, 9.000000e+00
  %w = or i1 %w0, %w1
  %r = zext i1 %w to i32
  ret i32 %r
}

define i32 @main() {
entry:
  %d = call double (...) @__enzyme_autodiff(ptr @direct, ptr @x, ptr @dx)
  %wd = call i32 @wrong()
  %t = call double (...) @__enzyme_autodiff(ptr @twice, ptr @x, ptr @dx)
  %wt = call i32 @wrong()
  %r = add i32 %wd, %wt
  ret i32 %r
}
