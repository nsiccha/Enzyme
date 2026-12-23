; RUN: if [ %llvmver -lt 17 ]; then %opt < %s %newLoadEnzyme -opaque-pointers -passes="enzyme-promote-slots" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 17 ]; then %opt < %s %newLoadEnzyme -passes="enzyme-promote-slots" -S | FileCheck %s; fi

; A slot written on every way into a block becomes one PHI node there, also when
; it is read several blocks later, and also for the one-byte record of which
; branch was taken.

define double @join(i1 %c, double %v) {
entry:
  %slot = alloca double, align 8
  br i1 %c, label %a, label %b

a:
  store double %v, ptr %slot, align 8
  br label %m

b:
  store double 1.000000e+00, ptr %slot, align 8
  br label %m

m:
  br label %later

later:
  %res = load double, ptr %slot, align 8
  ret double %res
}

define i64 @record(i1 %c, i1 %d) {
entry:
  %which = alloca i8, align 1
  br i1 %c, label %a, label %b

a:
  store i8 0, ptr %which, align 1
  br label %m

b:
  store i8 1, ptr %which, align 1
  br i1 %d, label %m, label %other

other:
  store i8 2, ptr %which, align 1
  br label %m

m:
  %w = load i8, ptr %which, align 1
  %z = zext i8 %w to i64
  ret i64 %z
}

; CHECK-LABEL: define double @join(
; CHECK-NOT: alloca
; CHECK-NOT: store
; CHECK: m:
; CHECK-NEXT:   %slot1 = phi double [ 1.000000e+00, %b ], [ %v, %a ]
; CHECK: later:
; CHECK-NEXT:   ret double %slot1

; CHECK-LABEL: define i64 @record(
; CHECK-NOT: alloca
; CHECK-NOT: store
; CHECK: m:
; CHECK-NEXT:   %which1 = phi i8 [ 2, %other ], [ 1, %b ], [ 0, %a ]
; CHECK-NEXT:   %z = zext i8 %which1 to i64
