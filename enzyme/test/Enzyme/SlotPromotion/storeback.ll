; RUN: if [ %llvmver -lt 17 ]; then %opt < %s %newLoadEnzyme -opaque-pointers -passes="enzyme-promote-slots" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 17 ]; then %opt < %s %newLoadEnzyme -passes="enzyme-promote-slots" -S | FileCheck %s; fi

; A value that is loaded from a slot and stored back to it is followed to the
; value it stands for, also through blocks that nothing reaches and that only
; pass the slot round in a circle.

define double @storeback(i1 %c, double %v) {
entry:
  %slot = alloca double, align 8
  store double %v, ptr %slot, align 8
  br label %a

a:
  %x = load double, ptr %slot, align 8
  store double %x, ptr %slot, align 8
  br i1 %c, label %b, label %m

b:
  %y = load double, ptr %slot, align 8
  store double %y, ptr %slot, align 8
  %z = load double, ptr %slot, align 8
  %w = fadd double %z, 1.000000e+00
  store double %w, ptr %slot, align 8
  br label %m

m:
  %res = load double, ptr %slot, align 8
  ret double %res
}

define double @circle(double %v) {
entry:
  %slot = alloca double, align 8
  store double %v, ptr %slot, align 8
  br label %exit

dead1:
  %x = load double, ptr %slot, align 8
  store double %x, ptr %slot, align 8
  br label %dead2

dead2:
  %y = load double, ptr %slot, align 8
  store double %y, ptr %slot, align 8
  br i1 undef, label %dead1, label %exit

exit:
  %res = load double, ptr %slot, align 8
  ret double %res
}

; CHECK-LABEL: define double @storeback(
; CHECK-NOT: alloca
; CHECK-NOT: load
; CHECK: b:
; CHECK-NEXT:   %w = fadd double %v, 1.000000e+00
; CHECK: m:
; CHECK-NEXT:   %slot1 = phi double [ %w, %b ], [ %v, %a ]
; CHECK-NEXT:   ret double %slot1

; CHECK-LABEL: define double @circle(
; CHECK-NOT: alloca
; CHECK-NOT: load
; CHECK: exit:
; CHECK-NEXT:   %slot1 = phi double [ undef, %dead2 ], [ %v, %entry ]
; CHECK-NEXT:   ret double %slot1
