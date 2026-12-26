; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify" -S | %lli - | FileCheck %s --check-prefix=EXEC; fi

; Rules registered from C for one shadow (__enzyme_register_gradient_<f>), used
; for several shadows at once (enzyme_width). Enzyme calls each pass once per
; shadow:
;
; - @sq: y = x^2 through pointers. The augmented pass returns a heap tape, so
;   each shadow has its own, which its reverse pass frees. The reverse pass
;   compares the shadow with the input, to see whether the input is constant.
; - @mul: y = a x, with a by value: the reverse pass returns one gradient of a
;   per shadow.
; - @prod: a b, all by value. The derivative of the result comes as an array.

@__enzyme_register_gradient_sq = global [3 x ptr] [ptr @sq, ptr @sq_aug, ptr @sq_rev]
@__enzyme_register_gradient_mul = global [3 x ptr] [ptr @mul, ptr @mul_aug, ptr @mul_rev]
@__enzyme_register_gradient_prod = global [3 x ptr] [ptr @prod, ptr @prod_aug, ptr @prod_rev]

@K = constant double 7.000000e+00
@fmt = private unnamed_addr constant [34 x i8] c"%s %g %g %g | %g %g | %g %g | %g\0A\00"
@ncombined = private unnamed_addr constant [9 x i8] c"combined\00"
@nsplit = private unnamed_addr constant [6 x i8] c"split\00"

define internal void @sq(ptr %s, ptr %out) {
entry:
  %x = load double, ptr %s
  %y = fmul double %x, %x
  store double %y, ptr %out
  ret void
}

define internal ptr @sq_aug(ptr noalias %s, ptr %ds, ptr noalias %out, ptr %dout) {
entry:
  %x = load double, ptr %s
  %y = fmul double %x, %x
  store double %y, ptr %out
  %tape = call noalias ptr @malloc(i64 8)
  store double %x, ptr %tape
  ret ptr %tape
}

define internal void @sq_rev(ptr %s, ptr %ds, ptr %out, ptr %dout, ptr %tape) {
entry:
  %c = load double, ptr %dout
  store double 0.000000e+00, ptr %dout
  %const = icmp eq ptr %ds, %s
  br i1 %const, label %exit, label %active

active:
  %x = load double, ptr %tape
  %x2 = fmul double %x, 2.000000e+00
  %g = fmul double %x2, %c
  %d = load double, ptr %ds
  %d1 = fadd double %d, %g
  store double %d1, ptr %ds
  br label %exit

exit:
  call void @free(ptr %tape)
  ret void
}

define internal void @mul(double %a, ptr %s, ptr %out) {
entry:
  %x = load double, ptr %s
  %y = fmul double %a, %x
  store double %y, ptr %out
  ret void
}

define internal void @mul_aug(double %a, ptr noalias %s, ptr %ds, ptr noalias %out, ptr %dout) {
entry:
  %x = load double, ptr %s
  %y = fmul double %a, %x
  store double %y, ptr %out
  ret void
}

define internal double @mul_rev(double %a, ptr %s, ptr %ds, ptr %out, ptr %dout) {
entry:
  %c = load double, ptr %dout
  store double 0.000000e+00, ptr %dout
  %g = fmul double %a, %c
  %d = load double, ptr %ds
  %d1 = fadd double %d, %g
  store double %d1, ptr %ds
  %x = load double, ptr %s
  %ga = fmul double %x, %c
  ret double %ga
}

define internal double @prod(double %a, double %b) {
entry:
  %y = fmul double %a, %b
  ret double %y
}

define internal double @prod_aug(double %a, double %b) {
entry:
  %y = fmul double %a, %b
  ret double %y
}

define internal { double, double } @prod_rev(double %a, double %b, double %d) {
entry:
  %ga = fmul double %b, %d
  %gb = fmul double %a, %d
  %r0 = insertvalue { double, double } undef, double %ga, 0
  %r1 = insertvalue { double, double } %r0, double %gb, 1
  ret { double, double } %r1
}

; o = [x0^2, 3 x1, x0 x1]: both passes run in the reverse pass.
define internal void @combined(ptr %q, ptr %o) {
entry:
  %q1 = getelementptr inbounds double, ptr %q, i64 1
  %o1 = getelementptr inbounds double, ptr %o, i64 1
  %o2 = getelementptr inbounds double, ptr %o, i64 2
  %x = load double, ptr %q
  call void @sq(ptr %q, ptr %o)
  call void @sq(ptr @K, ptr %o1)
  call void @mul(double 3.000000e+00, ptr %q1, ptr %o1)
  call void @mul(double %x, ptr %q1, ptr %o2)
  ret void
}

; o = [x0^2, 3 x1, x0 x1 + 5 x1]
define internal void @inner(ptr %q, ptr %o) noinline {
entry:
  %q1 = getelementptr inbounds double, ptr %q, i64 1
  %o1 = getelementptr inbounds double, ptr %o, i64 1
  %o2 = getelementptr inbounds double, ptr %o, i64 2
  %x = load double, ptr %q
  %y = load double, ptr %q1
  call void @sq(ptr %q, ptr %o)
  call void @mul(double 3.000000e+00, ptr %q1, ptr %o1)
  %p = call double @prod(double %x, double %y)
  %p5 = call double @prod(double %y, double 5.000000e+00)
  %s = fadd double %p, %p5
  store double %s, ptr %o2
  ret void
}

; The squares of what @inner computes, so that it is split into two passes.
define internal void @split(ptr %q, ptr %o) {
entry:
  %t = alloca [3 x double]
  call void @inner(ptr %q, ptr %t)
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i1, %loop ]
  %tp = getelementptr inbounds double, ptr %t, i64 %i
  %v = load double, ptr %tp
  %v2 = fmul double %v, %v
  %op = getelementptr inbounds double, ptr %o, i64 %i
  store double %v2, ptr %op
  %i1 = add nuw i64 %i, 1
  %done = icmp eq i64 %i1, 3
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

define i32 @main() {
entry:
  %q = alloca [2 x double]
  %o = alloca [3 x double]
  %a = alloca [2 x double]
  %b = alloca [2 x double]
  %c = alloca [2 x double]
  %oa = alloca [3 x double]
  %ob = alloca [3 x double]
  %oc = alloca [3 x double]
  store [2 x double] [double 2.000000e+00, double 3.000000e+00], ptr %q

  store [2 x double] zeroinitializer, ptr %a
  store [2 x double] zeroinitializer, ptr %b
  store [3 x double] [double 1.000000e+00, double 0.000000e+00, double 0.000000e+00], ptr %oa
  store [3 x double] [double 0.000000e+00, double 1.000000e+00, double 1.000000e+01], ptr %ob
  call void (...) @__enzyme_autodiff(ptr @combined, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr %q, ptr %a, ptr %b, metadata !"enzyme_dup", ptr %o, ptr %oa, ptr %ob)
  call void @show(ptr @ncombined, ptr %o, ptr %a, ptr %b, double 0.000000e+00)

  store [2 x double] zeroinitializer, ptr %a
  store [2 x double] zeroinitializer, ptr %b
  store [2 x double] zeroinitializer, ptr %c
  store [3 x double] [double 1.000000e+00, double 0.000000e+00, double 0.000000e+00], ptr %oa
  store [3 x double] [double 0.000000e+00, double 1.000000e+00, double 0.000000e+00], ptr %ob
  store [3 x double] [double 0.000000e+00, double 0.000000e+00, double 1.000000e+00], ptr %oc
  call void (...) @__enzyme_autodiff(ptr @split, metadata !"enzyme_width", i64 3, metadata !"enzyme_dup", ptr %q, ptr %a, ptr %b, ptr %c, metadata !"enzyme_dup", ptr %o, ptr %oa, ptr %ob, ptr %oc)
  %c0 = load double, ptr %c
  %c1p = getelementptr inbounds double, ptr %c, i64 1
  %c1 = load double, ptr %c1p
  %c1k = fmul double %c1, 1.000000e+03
  %cs = fadd double %c0, %c1k
  call void @show(ptr @nsplit, ptr %o, ptr %a, ptr %b, double %cs)
  ret i32 0
}

define internal void @show(ptr %name, ptr %o, ptr %a, ptr %b, double %c) {
entry:
  %o1p = getelementptr inbounds double, ptr %o, i64 1
  %o2p = getelementptr inbounds double, ptr %o, i64 2
  %a1p = getelementptr inbounds double, ptr %a, i64 1
  %b1p = getelementptr inbounds double, ptr %b, i64 1
  %o0 = load double, ptr %o
  %o1 = load double, ptr %o1p
  %o2 = load double, ptr %o2p
  %a0 = load double, ptr %a
  %a1 = load double, ptr %a1p
  %b0 = load double, ptr %b
  %b1 = load double, ptr %b1p
  %r = call i32 (ptr, ...) @printf(ptr @fmt, ptr %name, double %o0, double %o1, double %o2, double %a0, double %a1, double %b0, double %b1, double %c)
  ret void
}

declare noalias ptr @malloc(i64)
declare void @free(ptr)
declare i32 @printf(ptr, ...)
declare void @__enzyme_autodiff(...)

; The original result is that of the first call; the tape is one per shadow.
; CHECK: define internal [2 x ptr] @batchaugment_sq{{[.0-9]*}}(ptr{{.*}} %0, [2 x ptr] %1, ptr{{.*}} %2, [2 x ptr] %3)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[s0:.+]] = extractvalue [2 x ptr] %1, 0
; CHECK-NEXT:   %[[o0:.+]] = extractvalue [2 x ptr] %3, 0
; CHECK-NEXT:   %[[t0:.+]] = call ptr @sq_aug(ptr{{.*}} %0, ptr{{.*}} %[[s0]], ptr{{.*}} %2, ptr{{.*}} %[[o0]])
; CHECK-NEXT:   %[[i0:.+]] = insertvalue [2 x ptr] undef, ptr %[[t0]], 0
; CHECK-NEXT:   %[[s1:.+]] = extractvalue [2 x ptr] %1, 1
; CHECK-NEXT:   %[[o1:.+]] = extractvalue [2 x ptr] %3, 1
; CHECK-NEXT:   %[[t1:.+]] = call ptr @sq_aug(ptr{{.*}} %0, ptr{{.*}} %[[s1]], ptr{{.*}} %2, ptr{{.*}} %[[o1]])
; CHECK-NEXT:   %[[i1:.+]] = insertvalue [2 x ptr] %[[i0]], ptr %[[t1]], 1
; CHECK-NEXT:   ret [2 x ptr] %[[i1]]
; CHECK-NEXT: }

; EXEC: combined 4 9 6 | 4 0 | 30 23 | 0
; EXEC-NEXT: split 16 81 441 | 32 0 | 0 54 | 294126
