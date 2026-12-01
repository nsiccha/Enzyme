; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S | %lli - | FileCheck %s --check-prefix=EXEC; fi

; A custom rule registered from C (__enzyme_register_gradient_<f>) and called
; with constant arguments is wrapped by Enzyme: the custom augmented forward
; pass and the custom reverse pass get each constant argument as active (a
; pointer or integer with its primal as the shadow, a double with its gradient
; dropped). @fill below is called with a constant pointer (%k), a constant
; integer (%n) and a constant double (%s).
;
; - @direct calls @fill in the function Enzyme differentiates (combined mode).
; - @model returns a status that @wrapper reads and writes its result through
;   %out, so Enzyme differentiates the call of @model in @wrapper as an
;   augmented forward pass and a separate reverse pass (split mode). The reverse pass of @model reads back the wrapped
;   augmentation of @fill, whose recorded activities are the wrapped ones, not
;   the call's constants. That used to fail an assertion in
;   recursivelyHandleSubfunction (argsInverted[i] == DUP_NONEED).
;
; Each gradient @fill_grad adds is 100 times the derivative, so the printed
; results show that the registered pass ran.

@__enzyme_register_gradient_fill = global [3 x ptr] [ptr @fill, ptr @fill_aug, ptr @fill_grad]

@fmt = private unnamed_addr constant [22 x i8] c"%f %f %f %f %f %f %f\0A\00"

; y[i] = s * x[i] * k[i] for i < n (n >= 1)
define void @fill(ptr %x, i64 %n, ptr %k, double %s, ptr %y) #0 {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i1, %loop ]
  %xp = getelementptr inbounds double, ptr %x, i64 %i
  %kp = getelementptr inbounds double, ptr %k, i64 %i
  %yp = getelementptr inbounds double, ptr %y, i64 %i
  %xv = load double, ptr %xp
  %kv = load double, ptr %kp
  %m = fmul double %xv, %kv
  %v = fmul double %m, %s
  store double %v, ptr %yp
  %i1 = add nuw i64 %i, 1
  %c = icmp ult i64 %i1, %n
  br i1 %c, label %loop, label %exit

exit:
  ret void
}

; Computes y and returns a copy of x as the tape.
define internal ptr @fill_aug(ptr %x, ptr %dx, i64 %n, i64 %dn, ptr %k, ptr %dk, double %s, ptr %y, ptr %dy) {
  call void @fill(ptr %x, i64 %n, ptr %k, double %s, ptr %y)
  %bytes = mul i64 %n, 8
  %t = call ptr @malloc(i64 %bytes)
  call void @llvm.memcpy.p0.p0.i64(ptr %t, ptr %x, i64 %bytes, i1 false)
  ret ptr %t
}

; dx[i] += 100 dy[i] s k[i] where x is active, dk[i] += 100 dy[i] s x[i] where
; k is active, and returns 100 sum dy[i] x[i] k[i] as the gradient of s.
define internal { double } @fill_grad(ptr %x, ptr %dx, i64 %n, i64 %dn, ptr %k, ptr %dk, double %s, ptr %y, ptr %dy, ptr %tape) {
entry:
  %xact = icmp ne ptr %dx, %x
  %kact = icmp ne ptr %dk, %k
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i1, %next ]
  %ds = phi double [ 0.000000e+00, %entry ], [ %ds1, %next ]
  %txp = getelementptr inbounds double, ptr %tape, i64 %i
  %kp = getelementptr inbounds double, ptr %k, i64 %i
  %dyp = getelementptr inbounds double, ptr %dy, i64 %i
  %tx = load double, ptr %txp
  %kv = load double, ptr %kp
  %g0 = load double, ptr %dyp
  %g = fmul double %g0, 1.000000e+02
  %gs = fmul double %g, %s
  br i1 %xact, label %addx, label %checkk

addx:
  %dxp = getelementptr inbounds double, ptr %dx, i64 %i
  %dxv = load double, ptr %dxp
  %cx = fmul double %gs, %kv
  %dxn = fadd double %dxv, %cx
  store double %dxn, ptr %dxp
  br label %checkk

checkk:
  br i1 %kact, label %addk, label %next

addk:
  %dkp = getelementptr inbounds double, ptr %dk, i64 %i
  %dkv = load double, ptr %dkp
  %ck = fmul double %gs, %tx
  %dkn = fadd double %dkv, %ck
  store double %dkn, ptr %dkp
  br label %next

next:
  %gx = fmul double %g, %tx
  %cs = fmul double %gx, %kv
  %ds1 = fadd double %ds, %cs
  store double 0.000000e+00, ptr %dyp
  %i1 = add nuw i64 %i, 1
  %c = icmp ult i64 %i1, %n
  br i1 %c, label %loop, label %exit

exit:
  call void @free(ptr %tape)
  %r = insertvalue { double } undef, double %ds1, 0
  ret { double } %r
}

; sum over i of y[i]^2
define double @sumsq(ptr %y, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i1, %loop ]
  %acc = phi double [ 0.000000e+00, %entry ], [ %acc1, %loop ]
  %yp = getelementptr inbounds double, ptr %y, i64 %i
  %yv = load double, ptr %yp
  %sq = fmul double %yv, %yv
  %acc1 = fadd double %acc, %sq
  %i1 = add nuw i64 %i, 1
  %c = icmp ult i64 %i1, %n
  br i1 %c, label %loop, label %exit

exit:
  ret double %acc1
}

define double @direct(ptr %x, i64 %n, ptr %k, double %s) {
  %bytes = mul i64 %n, 8
  %y = call ptr @malloc(i64 %bytes)
  call void @fill(ptr %x, i64 %n, ptr %k, double %s, ptr %y)
  %r = call double @sumsq(ptr %y, i64 %n)
  call void @free(ptr %y)
  ret double %r
}

; Returns a status and writes the result through %out, like a C export.
define i32 @model(ptr %x, i64 %n, ptr %k, double %s, ptr %out) #0 {
  %bytes = mul i64 %n, 8
  %y = call ptr @malloc(i64 %bytes)
  call void @fill(ptr %x, i64 %n, ptr %k, double %s, ptr %y)
  %r = call double @sumsq(ptr %y, i64 %n)
  call void @free(ptr %y)
  store double %r, ptr %out
  ret i32 0
}

define double @wrapper(ptr %x, i64 %n, ptr %k, double %s) {
  %out = alloca double
  store double 0.000000e+00, ptr %out
  %st = call i32 @model(ptr %x, i64 %n, ptr %k, double %s, ptr %out)
  %v = load double, ptr %out
  %ok = icmp eq i32 %st, 0
  %r = select i1 %ok, double %v, double 1.000000e+300
  ret double %r
}

declare ptr @malloc(i64)
declare void @free(ptr)
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
declare void @__enzyme_autodiff(...)
declare i32 @printf(ptr, ...)

define i32 @main() {
  %x = alloca [3 x double]
  %k = alloca [3 x double]
  %dx1 = alloca [3 x double]
  %dx2 = alloca [3 x double]
  %x1 = getelementptr inbounds double, ptr %x, i64 1
  %x2 = getelementptr inbounds double, ptr %x, i64 2
  %k1 = getelementptr inbounds double, ptr %k, i64 1
  %k2 = getelementptr inbounds double, ptr %k, i64 2
  store double 1.500000e+00, ptr %x
  store double -5.000000e-01, ptr %x1
  store double 2.000000e+00, ptr %x2
  store double 7.000000e-01, ptr %k
  store double 1.100000e+00, ptr %k1
  store double -3.000000e-01, ptr %k2
  call void @llvm.memset.p0.i64(ptr %dx1, i8 0, i64 24, i1 false)
  call void @llvm.memset.p0.i64(ptr %dx2, i8 0, i64 24, i1 false)
  call void (...) @__enzyme_autodiff(ptr @direct, metadata !"enzyme_dup", ptr %x, ptr %dx1, metadata !"enzyme_const", i64 3, metadata !"enzyme_const", ptr %k, metadata !"enzyme_const", double 2.000000e+00)
  call void (...) @__enzyme_autodiff(ptr @wrapper, metadata !"enzyme_dup", ptr %x, ptr %dx2, metadata !"enzyme_const", i64 3, metadata !"enzyme_const", ptr %k, metadata !"enzyme_const", double 2.000000e+00)
  %a0 = load double, ptr %dx1
  %a1p = getelementptr inbounds double, ptr %dx1, i64 1
  %a1 = load double, ptr %a1p
  %a2p = getelementptr inbounds double, ptr %dx1, i64 2
  %a2 = load double, ptr %a2p
  %b0 = load double, ptr %dx2
  %b1p = getelementptr inbounds double, ptr %dx2, i64 1
  %b1 = load double, ptr %b1p
  %b2p = getelementptr inbounds double, ptr %dx2, i64 2
  %b2 = load double, ptr %b2p
  %kc = load double, ptr %k
  %p = call i32 (ptr, ...) @printf(ptr @fmt, double %a0, double %a1, double %a2, double %b0, double %b1, double %b2, double %kc)
  ret i32 0
}

declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)

attributes #0 = { noinline }

; d/dx[i] of sum (s x[i] k[i])^2 is 2 s^2 x[i] k[i]^2; at s = 2,
; x = (1.5, -0.5, 2), k = (0.7, 1.1, -0.3) the registered gradient is
; 100 times that: 588, -484, 144, in both modes. k stays unchanged.
; EXEC: 588.000000 -484.000000 144.000000 588.000000 -484.000000 144.000000 0.700000

; The reverse pass of @model calls the wrapped custom reverse pass.
; CHECK: define internal {{.*}} @fixgradient_fill(
