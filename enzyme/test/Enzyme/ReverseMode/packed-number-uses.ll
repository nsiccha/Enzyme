; RUN: if [ %llvmver -ge 16 ]; then %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S %s -o %t && %lli %t; fi

; An integer that a function returns holds the count and the number of a C
; struct { int n; float v; }. An index computed from the count does not make the
; number an integer, and a masked store of both hands the adjoint of the number
; back. The program returns how many of the gradients are wrong.
target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-linux-gnu"

declare double @__enzyme_autodiff(...)
declare void @llvm.masked.store.v2i32.p0(<2 x i32>, ptr, i32, <2 x i1>)

@x = internal global [3 x float] [float 3.000000e+00, float 5.000000e+00, float 1.000000e+00]
@dx = internal global [3 x float] zeroinitializer

; { x[2] > 0, x[0] * x[0] }
define internal i64 @pack(ptr %x) noinline {
entry:
  %i = getelementptr float, ptr %x, i64 2
  %w = load float, ptr %i, align 4
  %c = fcmp ogt float %w, 0.000000e+00
  %v = load float, ptr %x, align 4
  %m = fmul float %v, %v
  %b = bitcast float %m to i32
  %z = zext i32 %b to i64
  %s = shl nuw i64 %z, 32
  %n = zext i1 %c to i64
  %o = or i64 %s, %n
  ret i64 %o
}

; x[1]
define double @index(ptr %x) {
entry:
  %h = call i64 @pack(ptr %x)
  %s = shl i64 %h, 32
  %n = ashr exact i64 %s, 32
  %p = getelementptr inbounds float, ptr %x, i64 %n
  %v = load float, ptr %p, align 4
  %r = fpext float %v to double
  ret double %r
}

; x[0] * x[0]
define double @masked(ptr %x) {
entry:
  %a = alloca <2 x i32>, align 8
  %h = call i64 @pack(ptr %x)
  %both = bitcast i64 %h to <2 x i32>
  call void @llvm.masked.store.v2i32.p0(<2 x i32> %both, ptr %a, i32 4, <2 x i1> <i1 true, i1 true>)
  %p = getelementptr inbounds i8, ptr %a, i64 4
  %v = load float, ptr %p, align 4
  %r = fpext float %v to double
  ret double %r
}

; Whether the gradient differs from { %d0, %d1, 0 }. Clears it.
define internal i32 @wrong(float %d0, float %d1) noinline {
entry:
  %p1 = getelementptr float, ptr @dx, i64 1
  %p2 = getelementptr float, ptr @dx, i64 2
  %g0 = load float, ptr @dx, align 4
  %g1 = load float, ptr %p1, align 4
  %g2 = load float, ptr %p2, align 4
  store [3 x float] zeroinitializer, ptr @dx, align 4
  %w0 = fcmp une float %g0, %d0
  %w1 = fcmp une float %g1, %d1
  %w2 = fcmp une float %g2, 0.000000e+00
  %w3 = or i1 %w0, %w1
  %w = or i1 %w3, %w2
  %r = zext i1 %w to i32
  ret i32 %r
}

define i32 @main() {
entry:
  %i = call double (...) @__enzyme_autodiff(ptr @index, ptr @x, ptr @dx)
  %wi = call i32 @wrong(float 0.000000e+00, float 1.000000e+00)
  %m = call double (...) @__enzyme_autodiff(ptr @masked, ptr @x, ptr @dx)
  %wm = call i32 @wrong(float 6.000000e+00, float 0.000000e+00)
  %r = add i32 %wi, %wm
  ret i32 %r
}
