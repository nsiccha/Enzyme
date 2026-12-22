; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-activity-analysis -activity-analysis-func=f -o /dev/null | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=f -S -o /dev/null | FileCheck %s
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=f -enzyme-print-activity -S -o /dev/null 2>&1 | FileCheck %s --check-prefix=TRACE

; A search of memory that finds an active load and an active store waits for
; either to become inactive before it runs again. What makes a load of a pointer
; active is its value: the instruction itself never carries a derivative, so it
; is inactive from the start. A search that waited for the instruction was due
; at once and ran again after every new fact, and with it each search it had
; caused. Two of the blocks below made 84 such repeats, and the count grew with
; the cube of the number of blocks.

; TRACE-NOT: re-evaluating activity of val {{.*}} due to inst {{.*}} = load ptr

declare noalias ptr @malloc(i64)

define double @f(ptr noalias %x, ptr noalias %c, double %s) {
entry:
  %buf0 = alloca [4 x double], align 8
  %slot0 = alloca ptr, align 8
  %tmp0 = alloca [4 x double], align 8
  %buf1 = alloca [4 x double], align 8
  %slot1 = alloca ptr, align 8
  %tmp1 = alloca [4 x double], align 8
  %h0 = call noalias ptr @malloc(i64 32)
  %cp0 = getelementptr inbounds ptr, ptr %c, i64 0
  %cd0 = load ptr, ptr %cp0, align 8
  %xp0 = getelementptr inbounds double, ptr %x, i64 0
  %xv0 = load double, ptr %xp0, align 8
  store ptr %cd0, ptr %h0, align 8
  %hh0 = getelementptr inbounds ptr, ptr %h0, i64 1
  store ptr %buf0, ptr %hh0, align 8
  store ptr %h0, ptr %slot0, align 8
  %r0 = load ptr, ptr %slot0, align 8
  %d0 = load ptr, ptr %r0, align 8
  %dv0 = load double, ptr %d0, align 8
  store double %dv0, ptr %tmp0, align 8
  %t0 = load double, ptr %tmp0, align 8
  %bb0 = getelementptr inbounds double, ptr %buf0, i64 1
  %m0 = fmul double %xv0, %t0
  store double %m0, ptr %bb0, align 8
  %rb0 = getelementptr inbounds ptr, ptr %r0, i64 1
  %bp0 = load ptr, ptr %rb0, align 8
  %bv0 = load double, ptr %bp0, align 8
  %a0 = fadd double %s, %bv0
  %h1 = call noalias ptr @malloc(i64 32)
  %cp1 = getelementptr inbounds ptr, ptr %c, i64 1
  %cd1 = load ptr, ptr %cp1, align 8
  %xp1 = getelementptr inbounds double, ptr %x, i64 1
  %xv1 = load double, ptr %xp1, align 8
  store ptr %cd1, ptr %h1, align 8
  %hh1 = getelementptr inbounds ptr, ptr %h1, i64 1
  store ptr %buf1, ptr %hh1, align 8
  store ptr %h1, ptr %slot1, align 8
  %r1 = load ptr, ptr %slot1, align 8
  %d1 = load ptr, ptr %r1, align 8
  %dv1 = load double, ptr %d1, align 8
  store double %dv1, ptr %tmp1, align 8
  %t1 = load double, ptr %tmp1, align 8
  %bb1 = getelementptr inbounds double, ptr %buf1, i64 1
  %m1 = fmul double %xv1, %t1
  store double %m1, ptr %bb1, align 8
  %rb1 = getelementptr inbounds ptr, ptr %r1, i64 1
  %bp1 = load ptr, ptr %rb1, align 8
  %bv1 = load double, ptr %bp1, align 8
  %a1 = fadd double %a0, %bv1
  ret double %a1
}

; CHECK: ptr %x: icv:0
; CHECK-NEXT: ptr %c: icv:0
; CHECK-NEXT: double %s: icv:0
; CHECK-NEXT: entry
; CHECK-NEXT:   %buf0 = alloca [4 x double], align 8: icv:0 ici:1
; CHECK-NEXT:   %slot0 = alloca ptr, align 8: icv:0 ici:1
; CHECK-NEXT:   %tmp0 = alloca [4 x double], align 8: icv:0 ici:1
; CHECK-NEXT:   %buf1 = alloca [4 x double], align 8: icv:0 ici:1
; CHECK-NEXT:   %slot1 = alloca ptr, align 8: icv:0 ici:1
; CHECK-NEXT:   %tmp1 = alloca [4 x double], align 8: icv:0 ici:1
; CHECK-NEXT:   %h0 = call noalias ptr @malloc(i64 32): icv:0 ici:1
; CHECK-NEXT:   %cp0 = getelementptr inbounds ptr, ptr %c, i64 0: icv:0 ici:1
; CHECK-NEXT:   %cd0 = load ptr, ptr %cp0, align 8: icv:0 ici:1
; CHECK-NEXT:   %xp0 = getelementptr inbounds double, ptr %x, i64 0: icv:0 ici:1
; CHECK-NEXT:   %xv0 = load double, ptr %xp0, align 8: icv:0 ici:0
; CHECK-NEXT:   store ptr %cd0, ptr %h0, align 8: icv:1 ici:0
; CHECK-NEXT:   %hh0 = getelementptr inbounds ptr, ptr %h0, i64 1: icv:0 ici:1
; CHECK-NEXT:   store ptr %buf0, ptr %hh0, align 8: icv:1 ici:0
; CHECK-NEXT:   store ptr %h0, ptr %slot0, align 8: icv:1 ici:0
; CHECK-NEXT:   %r0 = load ptr, ptr %slot0, align 8: icv:0 ici:1
; CHECK-NEXT:   %d0 = load ptr, ptr %r0, align 8: icv:0 ici:1
; CHECK-NEXT:   %dv0 = load double, ptr %d0, align 8: icv:0 ici:0
; CHECK-NEXT:   store double %dv0, ptr %tmp0, align 8: icv:1 ici:0
; CHECK-NEXT:   %t0 = load double, ptr %tmp0, align 8: icv:0 ici:0
; CHECK-NEXT:   %bb0 = getelementptr inbounds double, ptr %buf0, i64 1: icv:0 ici:1
; CHECK-NEXT:   %m0 = fmul double %xv0, %t0: icv:0 ici:0
; CHECK-NEXT:   store double %m0, ptr %bb0, align 8: icv:1 ici:0
; CHECK-NEXT:   %rb0 = getelementptr inbounds ptr, ptr %r0, i64 1: icv:0 ici:1
; CHECK-NEXT:   %bp0 = load ptr, ptr %rb0, align 8: icv:0 ici:1
; CHECK-NEXT:   %bv0 = load double, ptr %bp0, align 8: icv:0 ici:0
; CHECK-NEXT:   %a0 = fadd double %s, %bv0: icv:0 ici:0
; CHECK-NEXT:   %h1 = call noalias ptr @malloc(i64 32): icv:0 ici:1
; CHECK-NEXT:   %cp1 = getelementptr inbounds ptr, ptr %c, i64 1: icv:0 ici:1
; CHECK-NEXT:   %cd1 = load ptr, ptr %cp1, align 8: icv:0 ici:1
; CHECK-NEXT:   %xp1 = getelementptr inbounds double, ptr %x, i64 1: icv:0 ici:1
; CHECK-NEXT:   %xv1 = load double, ptr %xp1, align 8: icv:0 ici:0
; CHECK-NEXT:   store ptr %cd1, ptr %h1, align 8: icv:1 ici:0
; CHECK-NEXT:   %hh1 = getelementptr inbounds ptr, ptr %h1, i64 1: icv:0 ici:1
; CHECK-NEXT:   store ptr %buf1, ptr %hh1, align 8: icv:1 ici:0
; CHECK-NEXT:   store ptr %h1, ptr %slot1, align 8: icv:1 ici:0
; CHECK-NEXT:   %r1 = load ptr, ptr %slot1, align 8: icv:0 ici:1
; CHECK-NEXT:   %d1 = load ptr, ptr %r1, align 8: icv:0 ici:1
; CHECK-NEXT:   %dv1 = load double, ptr %d1, align 8: icv:0 ici:0
; CHECK-NEXT:   store double %dv1, ptr %tmp1, align 8: icv:1 ici:0
; CHECK-NEXT:   %t1 = load double, ptr %tmp1, align 8: icv:0 ici:0
; CHECK-NEXT:   %bb1 = getelementptr inbounds double, ptr %buf1, i64 1: icv:0 ici:1
; CHECK-NEXT:   %m1 = fmul double %xv1, %t1: icv:0 ici:0
; CHECK-NEXT:   store double %m1, ptr %bb1, align 8: icv:1 ici:0
; CHECK-NEXT:   %rb1 = getelementptr inbounds ptr, ptr %r1, i64 1: icv:0 ici:1
; CHECK-NEXT:   %bp1 = load ptr, ptr %rb1, align 8: icv:0 ici:1
; CHECK-NEXT:   %bv1 = load double, ptr %bp1, align 8: icv:0 ici:0
; CHECK-NEXT:   %a1 = fadd double %a0, %bv1: icv:0 ici:0
; CHECK-NEXT:   ret double %a1: icv:1 ici:1
