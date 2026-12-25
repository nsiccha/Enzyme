; RUN: if [ %llvmver -lt 17 ]; then %opt < %s %newLoadEnzyme -opaque-pointers -passes="enzyme-promote-slots" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 17 ]; then %opt < %s %newLoadEnzyme -passes="enzyme-promote-slots" -S | FileCheck %s; fi

; A slot that is read before anything was stored to it reads undef, on the way
; that stores nothing and in the entry block. In the second function that undef
; meets one other value, which dominates the place, so the merge is that value.

define double @unset(i1 %c, i1 %d, double %v) {
entry:
  %slot = alloca double, align 8
  br i1 %c, label %a, label %skip

a:
  store double %v, ptr %slot, align 8
  br i1 %d, label %b, label %m

b:
  store double 2.000000e+00, ptr %slot, align 8
  br label %m

skip:
  br label %m

m:
  %res = load double, ptr %slot, align 8
  ret double %res
}

define double @entryread(i1 %c, double noundef %v) {
entry:
  %slot = alloca double, align 8
  %first = load double, ptr %slot, align 8
  store double %v, ptr %slot, align 8
  br i1 %c, label %a, label %m

a:
  store double %first, ptr %slot, align 8
  br label %m

m:
  %res = load double, ptr %slot, align 8
  ret double %res
}

; CHECK-LABEL: define double @unset(
; CHECK-NOT: alloca
; CHECK: m:
; CHECK-NEXT:   %slot1 = phi double [ undef, %skip ], [ 2.000000e+00, %b ], [ %v, %a ]
; CHECK-NEXT:   ret double %slot1

; CHECK-LABEL: define double @entryread(
; CHECK-NOT: alloca
; CHECK: m:
; CHECK-NEXT:   ret double %v
