; RUN: if [ %llvmver -ge 16 ]; then %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S %s -o %t && %FileCheck %s < %t && %lli %t; fi
; RUN: if [ %llvmver -ge 16 ]; then not %opt %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-constant-places=0 -passes="enzyme" -S %s -o /dev/null 2>&1 | %FileCheck %s --check-prefix=UNPROVEN; fi
; RUN: if [ %llvmver -ge 16 ]; then cat %s > %t.global; echo '@escaped = global ptr @dot' >> %t.global; not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S %t.global -o /dev/null 2>&1 | %FileCheck %s --check-prefix=UNPROVEN; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-constant-places=0 -enzyme-mixed-activity-error=0 -passes="enzyme" -S %s -o %t.old 2> /dev/null && not %lli %t.old; fi
;
; A view of enzyme_const data copied whole (a memcpy) out of a constant record
; into a stack slot, which a callee then reads beside the active x.
;
; Activity analysis holds the slot active here (forced with enzyme_active; in
; the reported case alias analysis could not tell the slot from memory the
; active workspace reaches). With a constant source, the copy into the slot's
; shadow is the copy of the source itself, so the shadow view points at the
; weights, and the reverse pass of @dot added the derivative with respect to
; the weights into them; Forward read them as their own tangent. Nothing was
; reported. Such a copy is now reported as the store of a constant pointer is,
; and the slot it fills is proven: every pointer read back from it is a
; pointer the copy brought from constant data, read whole and in sight. Those
; loads are marked inactive, and the shadow gets null where the copy put the
; weights.
;
; The first RUN line is the proof. In the second the proof is off, and the
; copy is an error. In the third @dot's address is published, so @dot may be
; called unseen with any view, and the proof refuses. The fourth is the
; control: without the proof, and with the error turned back into the old
; warning, the weights change.
;
; main returns 1 for a wrong reverse gradient, 3 for a wrong forward
; derivative and an even number for changed weights.
;
; CHECK: define internal {{.*}} @diffeweighted.constplaces(
; CHECK: call void @llvm.memcpy.p0.p0.i64(ptr {{.*}}%"v'ipa", ptr {{.*}}%record, i64 16, i1 false)
; CHECK-NEXT: store ptr null, ptr %"v'ipa", align 1
; CHECK: define internal {{.*}} @fwddiffeweighted.constplaces{{.*}}(
; CHECK: call void @llvm.memcpy.p0.p0.i64(ptr {{.*}}%"v'ipa", ptr {{.*}}%record, i64 16, i1 false)
; CHECK-NEXT: store ptr null, ptr %"v'ipa", align 1
;
; UNPROVEN: error: {{.*}}Enzyme: Mismatched activity for:   call void @llvm.memcpy.p0.p0.i64(ptr align 8 %v, ptr align 8 %record, i64 16, i1 false){{.*}} const val: ptr %record. This pointer leads to data of an enzyme_const argument

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

%struct.view = type { ptr, i64 }

declare double @__enzyme_autodiff(ptr, ...)
declare double @__enzyme_fwddiff(ptr, ...)
declare void @llvm.memcpy.p0.p0.i64(ptr noalias nocapture writeonly, ptr noalias nocapture readonly, i64, i1 immarg)

; sum(w[i] * x[i] * x[i]) over the view v = {w, n}
define internal double @dot(ptr %v, ptr %x) noinline {
entry:
  %w = load ptr, ptr %v, align 8
  %np = getelementptr inbounds %struct.view, ptr %v, i64 0, i32 1
  %n = load i64, ptr %np, align 8
  %some = icmp sgt i64 %n, 0
  br i1 %some, label %loop, label %exit

loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %s = phi double [ 0.000000e+00, %entry ], [ %sum, %loop ]
  %wip = getelementptr inbounds double, ptr %w, i64 %i
  %wi = load double, ptr %wip, align 8
  %xip = getelementptr inbounds double, ptr %x, i64 %i
  %xi = load double, ptr %xip, align 8
  %t = fmul double %wi, %xi
  %t2 = fmul double %t, %xi
  %sum = fadd double %s, %t2
  %next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %next, %n
  br i1 %done, label %exit, label %loop

exit:
  %r = phi double [ 0.000000e+00, %entry ], [ %sum, %loop ]
  ret double %r
}

define double @weighted(ptr %x, ptr %record) {
entry:
  %v = alloca %struct.view, align 8, !enzyme_active !0
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %v, ptr align 8 %record, i64 16, i1 false)
  %r = call double @dot(ptr %v, ptr %x)
  ret double %r
}

define i32 @main() {
entry:
  %x = alloca [3 x double], align 8
  %dx = alloca [3 x double], align 8
  %w = alloca [3 x double], align 8
  %record = alloca %struct.view, align 8
  %x1 = getelementptr inbounds [3 x double], ptr %x, i64 0, i64 1
  %x2 = getelementptr inbounds [3 x double], ptr %x, i64 0, i64 2
  store double 1.000000e+00, ptr %x, align 8
  store double 2.000000e+00, ptr %x1, align 8
  store double 3.000000e+00, ptr %x2, align 8
  %dx1 = getelementptr inbounds [3 x double], ptr %dx, i64 0, i64 1
  %dx2 = getelementptr inbounds [3 x double], ptr %dx, i64 0, i64 2
  store double 0.000000e+00, ptr %dx, align 8
  store double 0.000000e+00, ptr %dx1, align 8
  store double 0.000000e+00, ptr %dx2, align 8
  %w1 = getelementptr inbounds [3 x double], ptr %w, i64 0, i64 1
  %w2 = getelementptr inbounds [3 x double], ptr %w, i64 0, i64 2
  store double 5.000000e-01, ptr %w, align 8
  store double 2.500000e-01, ptr %w1, align 8
  store double 2.000000e+00, ptr %w2, align 8
  store ptr %w, ptr %record, align 8
  %rn = getelementptr inbounds %struct.view, ptr %record, i64 0, i32 1
  store i64 3, ptr %rn, align 8
  %unused = call double (ptr, ...) @__enzyme_autodiff(ptr @weighted, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %record)
  ; d/dx = 2 * w * x = [1, 1, 12]
  %g0 = load double, ptr %dx, align 8
  %g1 = load double, ptr %dx1, align 8
  %g2 = load double, ptr %dx2, align 8
  %b0 = fcmp une double %g0, 1.000000e+00
  %b1 = fcmp une double %g1, 1.000000e+00
  %b2 = fcmp une double %g2, 1.200000e+01
  %b01 = or i1 %b0, %b1
  %bad = or i1 %b01, %b2
  br i1 %bad, label %wrong, label %weights

weights:
  %c0 = load double, ptr %w, align 8
  %c1 = load double, ptr %w1, align 8
  %c2 = load double, ptr %w2, align 8
  %e0 = fcmp une double %c0, 5.000000e-01
  %e1 = fcmp une double %c1, 2.500000e-01
  %e2 = fcmp une double %c2, 2.000000e+00
  %e01 = or i1 %e0, %e1
  %changed = or i1 %e01, %e2
  br i1 %changed, label %changedweights, label %forward

forward:
  ; tangent [1, 0, 0]: 2 * w[0] * x[0] = 1
  store double 1.000000e+00, ptr %dx, align 8
  store double 0.000000e+00, ptr %dx1, align 8
  store double 0.000000e+00, ptr %dx2, align 8
  %t = call double (ptr, ...) @__enzyme_fwddiff(ptr @weighted, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %record)
  %tbad = fcmp une double %t, 1.000000e+00
  br i1 %tbad, label %wrongforward, label %forwardweights

forwardweights:
  %f0 = load double, ptr %w, align 8
  %f1 = load double, ptr %w1, align 8
  %f2 = load double, ptr %w2, align 8
  %h0 = fcmp une double %f0, 5.000000e-01
  %h1 = fcmp une double %f1, 2.500000e-01
  %h2 = fcmp une double %f2, 2.000000e+00
  %h01 = or i1 %h0, %h1
  %fchanged = or i1 %h01, %h2
  %ret = select i1 %fchanged, i32 4, i32 0
  ret i32 %ret

wrong:
  ret i32 1

changedweights:
  ret i32 2

wrongforward:
  ret i32 3
}

!0 = !{}
