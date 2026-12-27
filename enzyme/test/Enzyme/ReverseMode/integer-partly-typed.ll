; RUN: if [ %llvmver -ge 16 ]; then %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S %s -o %t && %lli %t; fi

; The only use of an integer that has a type is that of one half. A sum or a shift
; of it, which is stored beside a number, is an integer all the same.
; Only if the upper half turns out to hold a number, it is not
; (packed-number-uses.ll). The program returns how many gradients are wrong.
target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-linux-gnu"

declare double @__enzyme_autodiff(...)
declare noalias ptr @malloc(i64)

@x = internal global { double, double, i64 } { double 3.000000e+00, double 5.000000e+00, i64 8589934594 }
; The integer holds 2 and the bits of 1.0f.
@y = internal global { double, double, i64 } { double 3.000000e+00, double 5.000000e+00, i64 4575657221408423938 }
@dx = internal global { double, double, i64 } zeroinitializer

; x[0] * n * x[1], where each half of the integer holds n
define double @sum(ptr %x) {
entry:
  %x1p = getelementptr double, ptr %x, i64 1
  %cp = getelementptr double, ptr %x, i64 2
  %x0 = load double, ptr %x, align 8
  %x1 = load double, ptr %x1p, align 8
  %n = load i64, ptr %cp, align 8
  %t = trunc i64 %n to i32
  %e = sitofp i32 %t to double
  %k = add i64 %n, 1
  %m = call ptr @malloc(i64 16)
  %mp = getelementptr i8, ptr %m, i64 8
  store double %x0, ptr %m, align 8
  store i64 %k, ptr %mp, align 8
  %d = load double, ptr %m, align 8
  %r0 = fmul double %d, %e
  %r = fmul double %r0, %x1
  ret double %r
}

define double @shift(ptr %x) {
entry:
  %x1p = getelementptr double, ptr %x, i64 1
  %cp = getelementptr double, ptr %x, i64 2
  %x0 = load double, ptr %x, align 8
  %x1 = load double, ptr %x1p, align 8
  %n = load i64, ptr %cp, align 8
  %t = trunc i64 %n to i32
  %e = sitofp i32 %t to double
  %k = lshr i64 %n, 8
  %m = call ptr @malloc(i64 16)
  %mp = getelementptr i8, ptr %m, i64 8
  store double %x0, ptr %m, align 8
  store i64 %k, ptr %mp, align 8
  %d = load double, ptr %m, align 8
  %r0 = fmul double %d, %e
  %r = fmul double %r0, %x1
  ret double %r
}

define double @upper(ptr %x) {
entry:
  %x1p = getelementptr double, ptr %x, i64 1
  %cp = getelementptr double, ptr %x, i64 2
  %x0 = load double, ptr %x, align 8
  %x1 = load double, ptr %x1p, align 8
  %n = load i64, ptr %cp, align 8
  %h = lshr i64 %n, 32
  %t = trunc i64 %h to i32
  %e = sitofp i32 %t to double
  %k = add i64 %h, 1
  %m = call ptr @malloc(i64 16)
  %mp = getelementptr i8, ptr %m, i64 8
  store double %x0, ptr %m, align 8
  store i64 %k, ptr %mp, align 8
  %d = load double, ptr %m, align 8
  %r0 = fmul double %d, %e
  %r = fmul double %r0, %x1
  ret double %r
}

; int(c) * v * x[0] * x[1], where the integer { c, v } is hashed as a whole
define double @hash(ptr %x) {
entry:
  %x1p = getelementptr double, ptr %x, i64 1
  %cp = getelementptr double, ptr %x, i64 2
  %vp = getelementptr float, ptr %cp, i64 1
  %x0 = load double, ptr %x, align 8
  %x1 = load double, ptr %x1p, align 8
  %c = load i32, ptr %cp, align 8
  %e = sitofp i32 %c to double
  %v = load float, ptr %vp, align 4
  %w = fpext float %v to double
  %n = load i64, ptr %cp, align 8
  %k = mul i64 %n, 7046029254386353131
  %m = call ptr @malloc(i64 16)
  %mp = getelementptr i8, ptr %m, i64 8
  store double %x0, ptr %m, align 8
  store i64 %k, ptr %mp, align 8
  %d = load double, ptr %m, align 8
  %r0 = fmul double %d, %e
  %r1 = fmul double %r0, %w
  %r = fmul double %r1, %x1
  ret double %r
}

; int(c) * v * x[0] * x[1], where the bits of v are widened, or 0, and c is added
define double @key(ptr %x) {
entry:
  %x1p = getelementptr double, ptr %x, i64 1
  %cp = getelementptr double, ptr %x, i64 2
  %vp = getelementptr float, ptr %cp, i64 1
  %x0 = load double, ptr %x, align 8
  %x1 = load double, ptr %x1p, align 8
  %c = load i32, ptr %cp, align 8
  %e = sitofp i32 %c to double
  %v = load float, ptr %vp, align 4
  %w = fpext float %v to double
  %b = bitcast float %v to i32
  %z = zext i32 %b to i64
  %a = zext i32 %c to i64
  %p = icmp eq i32 %c, 0
  br i1 %p, label %none, label %sum

none:
  br label %sum

sum:
  %h = phi i64 [ %z, %entry ], [ 0, %none ]
  %k = add i64 %h, %a
  %m = call ptr @malloc(i64 8)
  store i64 %k, ptr %m, align 8, !tbaa !0
  %r0 = fmul double %x0, %e
  %r1 = fmul double %r0, %w
  %r = fmul double %r1, %x1
  ret double %r
}

; Whether the gradient differs from { 10, 6 }. Clears it.
define internal i32 @wrong() noinline {
entry:
  %p1 = getelementptr double, ptr @dx, i64 1
  %g0 = load double, ptr @dx, align 8
  %g1 = load double, ptr %p1, align 8
  store { double, double, i64 } zeroinitializer, ptr @dx, align 8
  %w0 = fcmp une double %g0, 1.000000e+01
  %w1 = fcmp une double %g1, 6.000000e+00
  %w = or i1 %w0, %w1
  %r = zext i1 %w to i32
  ret i32 %r
}

define i32 @main() {
entry:
  %a = call double (...) @__enzyme_autodiff(ptr @sum, ptr @x, ptr @dx)
  %wa = call i32 @wrong()
  %b = call double (...) @__enzyme_autodiff(ptr @shift, ptr @x, ptr @dx)
  %wb = call i32 @wrong()
  %c = call double (...) @__enzyme_autodiff(ptr @upper, ptr @x, ptr @dx)
  %wc = call i32 @wrong()
  %h = call double (...) @__enzyme_autodiff(ptr @hash, ptr @y, ptr @dx)
  %wh = call i32 @wrong()
  %k = call double (...) @__enzyme_autodiff(ptr @key, ptr @y, ptr @dx)
  %wk = call i32 @wrong()
  %wab = add i32 %wa, %wb
  %wch = add i32 %wc, %wh
  %w4 = add i32 %wab, %wch
  %r = add i32 %w4, %wk
  ret i32 %r
}

!0 = !{!1, !1, i64 0}
!1 = !{!"long", !2, i64 0}
!2 = !{!"omnipotent char", !3, i64 0}
!3 = !{!"Simple C/C++ TBAA"}
