; RUN: if [ %llvmver -ge 16 ]; then %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S %s -o %t && %lli %t; fi

; A function with a custom rule gets the bits of a number in an integer. The rule
; decides which derivatives there are: here only the one by the second argument.
; The program returns 1 if the gradient differs from it.
target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-linux-gnu"

declare double @__enzyme_autodiff(...)

@x = internal global [2 x double] [double 3.000000e+00, double 5.000000e+00]
@dx = internal global [2 x double] zeroinitializer

define internal i64 @mkfi(ptr %x) noinline {
entry:
  %v = load double, ptr %x, align 8
  %f = fptrunc double %v to float
  %b = bitcast float %f to i32
  %z = zext i32 %b to i64
  %c = fcmp ogt double %v, 0.0
  %n0 = zext i1 %c to i64
  %n = shl i64 %n0, 33
  %o = or i64 %n, %z
  ret i64 %o
}

define internal double @g(i64 %h, ptr %x) noinline !enzyme_augment !9 !enzyme_gradient !10 {
entry:
  %t = trunc i64 %h to i32
  %fl = bitcast i32 %t to float
  %e = fpext float %fl to double
  %x1 = getelementptr double, ptr %x, i64 1
  %w = load double, ptr %x1, align 8
  %r = fmul double %w, %e
  ret double %r
}

define internal { ptr, double } @g_aug(i64 %h, i64 %dh, ptr %x, ptr %dx) noinline {
entry:
  %r = call double @g(i64 %h, ptr %x)
  %a = insertvalue { ptr, double } undef, ptr null, 0
  %b = insertvalue { ptr, double } %a, double %r, 1
  ret { ptr, double } %b
}

define internal void @g_rev(i64 %h, i64 %dh, ptr %x, ptr %dx, double %d, ptr %tape) noinline {
entry:
  %t = trunc i64 %h to i32
  %fl = bitcast i32 %t to float
  %e = fpext float %fl to double
  %q = getelementptr double, ptr %dx, i64 1
  %o = load double, ptr %q, align 8
  %m = fmul double %e, %d
  %s = fadd double %o, %m
  store double %s, ptr %q, align 8
  ret void
}

!9 = !{ptr @g_aug}
!10 = !{ptr @g_rev}


define double @f(ptr %x) {
entry:
  %h = call i64 @mkfi(ptr %x)
  %r = call double @g(i64 %h, ptr %x)
  ret double %r
}

define i32 @main() {
entry:
  %d = call double (...) @__enzyme_autodiff(ptr @f, ptr @x, ptr @dx)
  %p1 = getelementptr double, ptr @dx, i64 1
  %g0 = load double, ptr @dx, align 8
  %g1 = load double, ptr %p1, align 8
  %w0 = fcmp une double %g0, 0.000000e+00
  %w1 = fcmp une double %g1, 3.000000e+00
  %w = or i1 %w0, %w1
  %r = zext i1 %w to i32
  ret i32 %r
}
