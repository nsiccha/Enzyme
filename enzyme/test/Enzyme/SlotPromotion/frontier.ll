; RUN: if [ %llvmver -lt 17 ]; then %opt < %s %newLoadEnzyme -opaque-pointers -passes="enzyme-promote-slots" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 17 ]; then %opt < %s %newLoadEnzyme -passes="enzyme-promote-slots" -S | FileCheck %s; fi

; PHI nodes go where the stores of a slot meet, and where such a PHI node meets
; another value in turn: a store in a loop needs one in the header of the loop
; for the read after the loop.

define double @inloop(ptr %x, i64 %n, double %v) {
entry:
  %slot = alloca double, align 8
  store double %v, ptr %slot, align 8
  br label %head

head:
  %i = phi i64 [ 0, %entry ], [ %next, %latch ]
  %done = icmp eq i64 %i, %n
  br i1 %done, label %exit, label %body

body:
  %p = getelementptr inbounds double, ptr %x, i64 %i
  %e = load double, ptr %p, align 8
  %neg = fcmp olt double %e, 0.000000e+00
  br i1 %neg, label %set, label %latch

set:
  store double %e, ptr %slot, align 8
  br label %latch

latch:
  %next = add i64 %i, 1
  br label %head

exit:
  %res = load double, ptr %slot, align 8
  ret double %res
}

; A block where two stores meet gets no PHI node when nothing reads the slot
; from there on.

define double @dead(i1 %c, double %v) {
entry:
  %slot = alloca double, align 8
  br i1 %c, label %a, label %b

a:
  store double %v, ptr %slot, align 8
  br label %a2

a2:
  %x = load double, ptr %slot, align 8
  br label %m

b:
  store double 1.000000e+00, ptr %slot, align 8
  br label %m

m:
  %res = phi double [ %x, %a2 ], [ 2.000000e+00, %b ]
  ret double %res
}

; CHECK-LABEL: define double @inloop(
; CHECK-NOT: alloca
; CHECK-NOT: store
; CHECK: head:
; CHECK-NEXT:   %slot1 = phi double {{(\[ %slot2, %latch \], \[ %v, %entry \]|\[ %v, %entry \], \[ %slot2, %latch \])}}
; CHECK: latch:
; CHECK-NEXT:   %slot2 = phi double {{(\[ %e, %set \], \[ %slot1, %body \]|\[ %slot1, %body \], \[ %e, %set \])}}
; CHECK: exit:
; CHECK-NEXT:   ret double %slot1

; CHECK-LABEL: define double @dead(
; CHECK-NOT: alloca
; CHECK-NOT: store
; CHECK: m:
; CHECK-NEXT:   %res = phi double [ %v, %a2 ], [ 2.000000e+00, %b ]
