; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S | %lli - | FileCheck %s --check-prefix=EXEC; fi

; Custom rules registered from C (__enzyme_register_gradient_<f>) for functions
; returning void, whose custom augmented forward pass returns a struct of
; values as the tape and whose custom reverse pass takes that struct as its
; last parameter. The C ABI returns such a struct in one form and passes it in
; another, holding the same bytes in memory:
;
; - @t2s: two doubles, returned as { double, double } and passed as two double
;   parameters (x86-64). The primal returns void, so the returned struct is the
;   tape, not {tape, primal}.
; - @t3b: three doubles, returned through an sret pointer and passed as a byval
;   pointer (x86-64).
; - @t2a: two doubles, returned as the struct and passed as [2 x double]
;   (AArch64).
; - @t5p: five doubles, returned through an sret pointer and passed through a
;   plain pointer to a copy (AArch64, x86-64 Windows).
;
; Each rule computes y = sum_k c[k] u^(k+1) and keeps the powers of u as its
; tape; its reverse pass adds 100 dy u^(k+1) to dc[k], so the printed results
; show that the registered pass ran with the tape the forward pass returned.
; The callers call each rule in a loop, so the tapes are cached, and pass u as
; enzyme_const, so Enzyme wraps the rules for a constant argument; @t3b is also
; called with every argument active.

%struct.t3 = type { [3 x double] }
%struct.t2a = type { [2 x double] }
%struct.t5 = type { [5 x double] }

@__enzyme_register_gradient_t2s = global [3 x ptr] [ptr @t2s, ptr @t2s_aug, ptr @t2s_grad]
@__enzyme_register_gradient_t3b = global [3 x ptr] [ptr @t3b, ptr @t3b_aug, ptr @t3b_grad]
@__enzyme_register_gradient_t2a = global [3 x ptr] [ptr @t2a, ptr @t2a_aug, ptr @t2a_grad]
@__enzyme_register_gradient_t5p = global [3 x ptr] [ptr @t5p, ptr @t5p_aug, ptr @t5p_grad]

@fmt2 = private unnamed_addr constant [10 x i8] c"%s %f %f\0A\00"
@fmt3 = private unnamed_addr constant [13 x i8] c"%s %f %f %f\0A\00"
@fmt5 = private unnamed_addr constant [19 x i8] c"%s %f %f %f %f %f\0A\00"
@n2s = private unnamed_addr constant [4 x i8] c"t2s\00"
@n3b = private unnamed_addr constant [4 x i8] c"t3b\00"
@n3ba = private unnamed_addr constant [11 x i8] c"t3b-active\00"
@n2a = private unnamed_addr constant [4 x i8] c"t2a\00"
@n5p = private unnamed_addr constant [4 x i8] c"t5p\00"

; *y = sum_{k < K} c[k] u^(k+1), and p[k] = u^(k+1) (K >= 1).
define internal void @poly(ptr %c, ptr %u, ptr %y, i64 %K, ptr %p) {
entry:
  %v = load double, ptr %u
  br label %loop

loop:
  %k = phi i64 [ 0, %entry ], [ %k1, %loop ]
  %pw = phi double [ 1.000000e+00, %entry ], [ %pw1, %loop ]
  %s = phi double [ 0.000000e+00, %entry ], [ %s1, %loop ]
  %pw1 = fmul double %pw, %v
  %cp = getelementptr inbounds double, ptr %c, i64 %k
  %cv = load double, ptr %cp
  %t = fmul double %cv, %pw1
  %s1 = fadd double %s, %t
  %pp = getelementptr inbounds double, ptr %p, i64 %k
  store double %pw1, ptr %pp
  %k1 = add nuw i64 %k, 1
  %done = icmp eq i64 %k1, %K
  br i1 %done, label %exit, label %loop

exit:
  store double %s1, ptr %y
  ret void
}

; dc[k] += 100 *dy p[k] for k < K, then *dy = 0.
define internal void @accum(ptr %dc, ptr %dy, ptr %p, i64 %K) {
entry:
  %g0 = load double, ptr %dy
  %g = fmul double %g0, 1.000000e+02
  br label %loop

loop:
  %k = phi i64 [ 0, %entry ], [ %k1, %loop ]
  %pp = getelementptr inbounds double, ptr %p, i64 %k
  %pv = load double, ptr %pp
  %dcp = getelementptr inbounds double, ptr %dc, i64 %k
  %d = load double, ptr %dcp
  %m = fmul double %g, %pv
  %d1 = fadd double %d, %m
  store double %d1, ptr %dcp
  %k1 = add nuw i64 %k, 1
  %done = icmp eq i64 %k1, %K
  br i1 %done, label %exit, label %loop

exit:
  store double 0.000000e+00, ptr %dy
  ret void
}

; Two doubles: returned as { double, double }, passed as two doubles.
define void @t2s(ptr %c, ptr %u, ptr %y) #0 {
  %p = alloca [2 x double]
  call void @poly(ptr %c, ptr %u, ptr %y, i64 2, ptr %p)
  ret void
}

define internal { double, double } @t2s_aug(ptr %c, ptr %dc, ptr %u, ptr %du, ptr %y, ptr %dy) {
  %p = alloca { double, double }
  call void @poly(ptr %c, ptr %u, ptr %y, i64 2, ptr %p)
  %t = load { double, double }, ptr %p
  ret { double, double } %t
}

define internal void @t2s_grad(ptr %c, ptr %dc, ptr %u, ptr %du, ptr %y, ptr %dy, double %t0, double %t1) {
  %p = alloca [2 x double]
  store double %t0, ptr %p
  %p1 = getelementptr inbounds double, ptr %p, i64 1
  store double %t1, ptr %p1
  call void @accum(ptr %dc, ptr %dy, ptr %p, i64 2)
  ret void
}

; Three doubles: returned through sret, passed byval.
define void @t3b(ptr %c, ptr %u, ptr %y) #0 {
  %p = alloca [3 x double]
  call void @poly(ptr %c, ptr %u, ptr %y, i64 3, ptr %p)
  ret void
}

define internal void @t3b_aug(ptr sret(%struct.t3) align 8 %t, ptr %c, ptr %dc, ptr %u, ptr %du, ptr %y, ptr %dy) {
  call void @poly(ptr %c, ptr %u, ptr %y, i64 3, ptr %t)
  ret void
}

define internal void @t3b_grad(ptr %c, ptr %dc, ptr %u, ptr %du, ptr %y, ptr %dy, ptr noundef readonly byval(%struct.t3) align 8 %t) {
  call void @accum(ptr %dc, ptr %dy, ptr %t, i64 3)
  ret void
}

; Two doubles: returned as the struct, passed as [2 x double].
define void @t2a(ptr %c, ptr %u, ptr %y) #0 {
  %p = alloca [2 x double]
  call void @poly(ptr %c, ptr %u, ptr %y, i64 2, ptr %p)
  ret void
}

define internal %struct.t2a @t2a_aug(ptr %c, ptr %dc, ptr %u, ptr %du, ptr %y, ptr %dy) {
  %p = alloca %struct.t2a
  call void @poly(ptr %c, ptr %u, ptr %y, i64 2, ptr %p)
  %t = load %struct.t2a, ptr %p
  ret %struct.t2a %t
}

define internal void @t2a_grad(ptr %c, ptr %dc, ptr %u, ptr %du, ptr %y, ptr %dy, [2 x double] %t) {
  %p = alloca [2 x double]
  store [2 x double] %t, ptr %p
  call void @accum(ptr %dc, ptr %dy, ptr %p, i64 2)
  ret void
}

; Five doubles: returned through sret, passed through a plain pointer.
define void @t5p(ptr %c, ptr %u, ptr %y) #0 {
  %p = alloca [5 x double]
  call void @poly(ptr %c, ptr %u, ptr %y, i64 5, ptr %p)
  ret void
}

define internal void @t5p_aug(ptr sret(%struct.t5) align 8 %t, ptr %c, ptr %dc, ptr %u, ptr %du, ptr %y, ptr %dy) {
  call void @poly(ptr %c, ptr %u, ptr %y, i64 5, ptr %t)
  ret void
}

define internal void @t5p_grad(ptr %c, ptr %dc, ptr %u, ptr %du, ptr %y, ptr %dy, ptr %t) {
  call void @accum(ptr %dc, ptr %dy, ptr %t, i64 5)
  ret void
}

; *res = sum_{i < n} f(c, &us[i]) for each rule f (n >= 1).
define void @model_t2s(ptr %c, ptr %us, i64 %n, ptr %res) {
entry:
  %r = alloca double
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i1, %loop ]
  %acc = phi double [ 0.000000e+00, %entry ], [ %acc1, %loop ]
  %up = getelementptr inbounds double, ptr %us, i64 %i
  call void @t2s(ptr %c, ptr %up, ptr %r)
  %rv = load double, ptr %r
  %acc1 = fadd double %acc, %rv
  %i1 = add nuw i64 %i, 1
  %done = icmp eq i64 %i1, %n
  br i1 %done, label %exit, label %loop

exit:
  store double %acc1, ptr %res
  ret void
}

define void @model_t3b(ptr %c, ptr %us, i64 %n, ptr %res) {
entry:
  %r = alloca double
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i1, %loop ]
  %acc = phi double [ 0.000000e+00, %entry ], [ %acc1, %loop ]
  %up = getelementptr inbounds double, ptr %us, i64 %i
  call void @t3b(ptr %c, ptr %up, ptr %r)
  %rv = load double, ptr %r
  %acc1 = fadd double %acc, %rv
  %i1 = add nuw i64 %i, 1
  %done = icmp eq i64 %i1, %n
  br i1 %done, label %exit, label %loop

exit:
  store double %acc1, ptr %res
  ret void
}

define void @model_t2a(ptr %c, ptr %us, i64 %n, ptr %res) {
entry:
  %r = alloca double
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i1, %loop ]
  %acc = phi double [ 0.000000e+00, %entry ], [ %acc1, %loop ]
  %up = getelementptr inbounds double, ptr %us, i64 %i
  call void @t2a(ptr %c, ptr %up, ptr %r)
  %rv = load double, ptr %r
  %acc1 = fadd double %acc, %rv
  %i1 = add nuw i64 %i, 1
  %done = icmp eq i64 %i1, %n
  br i1 %done, label %exit, label %loop

exit:
  store double %acc1, ptr %res
  ret void
}

define void @model_t5p(ptr %c, ptr %us, i64 %n, ptr %res) {
entry:
  %r = alloca double
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i1, %loop ]
  %acc = phi double [ 0.000000e+00, %entry ], [ %acc1, %loop ]
  %up = getelementptr inbounds double, ptr %us, i64 %i
  call void @t5p(ptr %c, ptr %up, ptr %r)
  %rv = load double, ptr %r
  %acc1 = fadd double %acc, %rv
  %i1 = add nuw i64 %i, 1
  %done = icmp eq i64 %i1, %n
  br i1 %done, label %exit, label %loop

exit:
  store double %acc1, ptr %res
  ret void
}

declare void @__enzyme_autodiff(...)
declare i32 @printf(ptr, ...)

define internal void @fill(ptr %c, ptr %us) {
  store double 3.000000e-01, ptr %c
  %c1 = getelementptr inbounds double, ptr %c, i64 1
  store double -2.000000e-01, ptr %c1
  %c2 = getelementptr inbounds double, ptr %c, i64 2
  store double 1.000000e-01, ptr %c2
  %c3 = getelementptr inbounds double, ptr %c, i64 3
  store double 4.000000e-01, ptr %c3
  %c4 = getelementptr inbounds double, ptr %c, i64 4
  store double -5.000000e-01, ptr %c4
  store double 5.000000e-01, ptr %us
  %u1 = getelementptr inbounds double, ptr %us, i64 1
  store double -1.500000e+00, ptr %u1
  %u2 = getelementptr inbounds double, ptr %us, i64 2
  store double 2.000000e+00, ptr %u2
  %u3 = getelementptr inbounds double, ptr %us, i64 3
  store double 2.500000e-01, ptr %u3
  ret void
}

define internal double @at(ptr %a, i64 %i) {
  %p = getelementptr inbounds double, ptr %a, i64 %i
  %v = load double, ptr %p
  ret double %v
}

define i32 @main() {
  %c = alloca [5 x double]
  %us = alloca [4 x double]
  %dus = alloca [4 x double]
  %res = alloca double
  %dres = alloca double
  %dc1 = alloca [5 x double]
  %dc2 = alloca [5 x double]
  %dc3 = alloca [5 x double]
  %dc4 = alloca [5 x double]
  %dc5 = alloca [5 x double]
  call void @fill(ptr %c, ptr %us)
  store [5 x double] zeroinitializer, ptr %dc1
  store [5 x double] zeroinitializer, ptr %dc2
  store [5 x double] zeroinitializer, ptr %dc3
  store [5 x double] zeroinitializer, ptr %dc4
  store [5 x double] zeroinitializer, ptr %dc5
  store [4 x double] zeroinitializer, ptr %dus

  store double 1.000000e+00, ptr %dres
  call void (...) @__enzyme_autodiff(ptr @model_t2s, metadata !"enzyme_dup", ptr %c, ptr %dc1, metadata !"enzyme_const", ptr %us, i64 4, metadata !"enzyme_dup", ptr %res, ptr %dres)
  %a0 = call double @at(ptr %dc1, i64 0)
  %a1 = call double @at(ptr %dc1, i64 1)
  %pa = call i32 (ptr, ...) @printf(ptr @fmt2, ptr @n2s, double %a0, double %a1)

  store double 1.000000e+00, ptr %dres
  call void (...) @__enzyme_autodiff(ptr @model_t3b, metadata !"enzyme_dup", ptr %c, ptr %dc2, metadata !"enzyme_const", ptr %us, i64 4, metadata !"enzyme_dup", ptr %res, ptr %dres)
  %b0 = call double @at(ptr %dc2, i64 0)
  %b1 = call double @at(ptr %dc2, i64 1)
  %b2 = call double @at(ptr %dc2, i64 2)
  %pb = call i32 (ptr, ...) @printf(ptr @fmt3, ptr @n3b, double %b0, double %b1, double %b2)

  store double 1.000000e+00, ptr %dres
  call void (...) @__enzyme_autodiff(ptr @model_t3b, metadata !"enzyme_dup", ptr %c, ptr %dc3, metadata !"enzyme_dup", ptr %us, ptr %dus, i64 4, metadata !"enzyme_dup", ptr %res, ptr %dres)
  %e0 = call double @at(ptr %dc3, i64 0)
  %e1 = call double @at(ptr %dc3, i64 1)
  %e2 = call double @at(ptr %dc3, i64 2)
  %pe = call i32 (ptr, ...) @printf(ptr @fmt3, ptr @n3ba, double %e0, double %e1, double %e2)

  store double 1.000000e+00, ptr %dres
  call void (...) @__enzyme_autodiff(ptr @model_t2a, metadata !"enzyme_dup", ptr %c, ptr %dc4, metadata !"enzyme_const", ptr %us, i64 4, metadata !"enzyme_dup", ptr %res, ptr %dres)
  %f0 = call double @at(ptr %dc4, i64 0)
  %f1 = call double @at(ptr %dc4, i64 1)
  %pf = call i32 (ptr, ...) @printf(ptr @fmt2, ptr @n2a, double %f0, double %f1)

  store double 1.000000e+00, ptr %dres
  call void (...) @__enzyme_autodiff(ptr @model_t5p, metadata !"enzyme_dup", ptr %c, ptr %dc5, metadata !"enzyme_const", ptr %us, i64 4, metadata !"enzyme_dup", ptr %res, ptr %dres)
  %g0 = call double @at(ptr %dc5, i64 0)
  %g1 = call double @at(ptr %dc5, i64 1)
  %g2 = call double @at(ptr %dc5, i64 2)
  %g3 = call double @at(ptr %dc5, i64 3)
  %g4 = call double @at(ptr %dc5, i64 4)
  %pg = call i32 (ptr, ...) @printf(ptr @fmt5, ptr @n5p, double %g0, double %g1, double %g2, double %g3, double %g4)
  ret i32 0
}

attributes #0 = { noinline }

; With us = (0.5, -1.5, 2, 0.25), dc[k] = 100 sum_i us[i]^(k+1).
; EXEC: t2s 125.000000 656.250000
; EXEC-NEXT: t3b 125.000000 656.250000 476.562500
; EXEC-NEXT: t3b-active 125.000000 656.250000 476.562500
; EXEC-NEXT: t2a 125.000000 656.250000
; EXEC-NEXT: t5p 125.000000 656.250000 476.562500 2112.890625 2443.847656

; The returned struct is @t2s's tape, kept whole by the augmented pass's wrapper.
; CHECK: define internal { double, double } @fixaugment_t2s(ptr %arg0, ptr %"arg0'", ptr %arg1, ptr %arg2, ptr %"arg2'")
; CHECK-NEXT: entry:
; CHECK-NEXT:   %0 = call { double, double } @t2s_aug(ptr %arg0, ptr %"arg0'", ptr %arg1, ptr %arg1, ptr %arg2, ptr %"arg2'")
; CHECK-NEXT:   ret { double, double } %0

; The two-double tape is split into the two doubles the reverse pass takes.
; CHECK: define internal void @fixgradient_t2s({{.*}}, { double, double } %arg6)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %0 = alloca { double, double }, align 8
; CHECK-NEXT:   store { double, double } %arg6, ptr %0, align 8
; CHECK-NEXT:   %1 = getelementptr inbounds{{.*}} { double, double }, ptr %0, i32 0, i32 0
; CHECK-NEXT:   %2 = load double, ptr %1, align 8
; CHECK-NEXT:   %3 = getelementptr inbounds{{.*}} { double, double }, ptr %0, i32 0, i32 1
; CHECK-NEXT:   %4 = load double, ptr %3, align 8
; CHECK-NEXT:   call void @t2s_grad(ptr %arg0, ptr %arg1, ptr %arg2, ptr %arg3, ptr %arg4, ptr %arg5, double %2, double %4)

; The three-double tape is copied and passed byval; the by-value parameter
; carries none of the reverse pass's pointer attributes (readonly, byval).
; CHECK: define internal void @fixgradient_t3b(ptr {{.*}} %arg5, %struct.t3 %arg6)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %0 = alloca %struct.t3, align 8
; CHECK-NEXT:   store %struct.t3 %arg6, ptr %0, align 8
; CHECK-NEXT:   call void @t3b_grad(ptr %arg0, ptr %arg1, ptr %arg2, ptr %arg3, ptr %arg4, ptr %arg5, ptr byval(%struct.t3) align 8 %0)

; The same with every argument active.
; CHECK: define internal void @fixgradient_t3b.{{[0-9]+}}(ptr {{.*}} %arg5, %struct.t3 %arg6)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %0 = alloca %struct.t3, align 8
; CHECK-NEXT:   store %struct.t3 %arg6, ptr %0, align 8
; CHECK-NEXT:   call void @t3b_grad(ptr %arg0, ptr %arg1, ptr %arg2, ptr %arg3, ptr %arg4, ptr %arg5, ptr byval(%struct.t3) align 8 %0)

; The struct is read back as the [2 x double] the reverse pass takes.
; CHECK: define internal void @fixgradient_t2a(ptr {{.*}} %arg5, %struct.t2a %arg6)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %0 = alloca %struct.t2a, align 8
; CHECK-NEXT:   store %struct.t2a %arg6, ptr %0, align 8
; CHECK-NEXT:   %1 = load [2 x double], ptr %0, align 8
; CHECK-NEXT:   call void @t2a_grad(ptr %arg0, ptr %arg1, ptr %arg2, ptr %arg3, ptr %arg4, ptr %arg5, [2 x double] %1)

; The five-double tape is passed through a pointer to a copy.
; CHECK: define internal void @fixgradient_t5p(ptr {{.*}} %arg5, %struct.t5 %arg6)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %0 = alloca %struct.t5, align 8
; CHECK-NEXT:   store %struct.t5 %arg6, ptr %0, align 8
; CHECK-NEXT:   call void @t5p_grad(ptr %arg0, ptr %arg1, ptr %arg2, ptr %arg3, ptr %arg4, ptr %arg5, ptr %0)
