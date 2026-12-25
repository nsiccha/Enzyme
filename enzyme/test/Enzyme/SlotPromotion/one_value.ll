; RUN: if [ %llvmver -lt 17 ]; then %opt < %s %newLoadEnzyme -opaque-pointers -passes="enzyme-promote-slots" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 17 ]; then %opt < %s %newLoadEnzyme -passes="enzyme-promote-slots" -S | FileCheck %s; fi

; A merge of one value with undef is that value where the value dominates the
; merge, and the merge is kept where it does not.

declare void @use(double)

; The slot holds the address of another slot. No PHI node of that address may
; remain, or %cell could not be promoted later.
define double @address(i1 %c, double %x) {
entry:
  %cell = alloca double, align 8
  %where = alloca ptr, align 8
  store double %x, ptr %cell, align 8
  br i1 %c, label %fwd, label %mid

fwd:
  store ptr %cell, ptr %where, align 8
  br label %mid

mid:
  br i1 %c, label %rev, label %exit

rev:
  %p = load ptr, ptr %where, align 8
  %v = load double, ptr %p, align 8
  br label %exit

exit:
  %r = phi double [ %v, %rev ], [ 0.000000e+00, %mid ]
  ret double %r
}

; The second merge reads the first, and is one value once the first is gone.
define double @chain(i1 %c, i1 %d, double noundef %x) {
entry:
  %slot = alloca double, align 8
  br i1 %c, label %a, label %b

a:
  store double %x, ptr %slot, align 8
  br label %b

b:
  br i1 %d, label %e, label %f

e:
  store double %x, ptr %slot, align 8
  br label %f

f:
  %r = load double, ptr %slot, align 8
  ret double %r
}

; The first merge is also read by itself, so it is made after the second and is
; looked at after it: the second has to be looked at again.
define double @again(i1 %c, i1 %d, double noundef %x) {
entry:
  %slot = alloca double, align 8
  br i1 %c, label %a, label %b

a:
  store double %x, ptr %slot, align 8
  br label %b

b:
  %q = load double, ptr %slot, align 8
  call void @use(double %q)
  br i1 %d, label %e, label %f

e:
  store double %x, ptr %slot, align 8
  br label %f

f:
  %r = load double, ptr %slot, align 8
  ret double %r
}

; Nothing comes from %dead, so %x is what %m reads even if it may be poison.
define double @unreached(i1 %c, double %x) {
entry:
  %slot = alloca double, align 8
  br i1 %c, label %a, label %b

a:
  store double %x, ptr %slot, align 8
  br label %m

b:
  store double %x, ptr %slot, align 8
  br label %m

dead:
  br label %m

m:
  %r = load double, ptr %slot, align 8
  ret double %r
}

; The slot of %inner stores what it loads from the slot of %outer.
define double @other(i1 %c, i64 noundef %n) {
entry:
  %x = bitcast i64 %n to double
  %inner = alloca double, align 8
  %outer = alloca double, align 8
  br i1 %c, label %a, label %b

a:
  store double %x, ptr %outer, align 8
  br label %b

b:
  %o = load double, ptr %outer, align 8
  br i1 %c, label %d, label %e

d:
  store double %o, ptr %inner, align 8
  br label %e

e:
  %r = load double, ptr %inner, align 8
  ret double %r
}

; %sq does not dominate %mid.
define double @kept(i1 %c, double %x) {
entry:
  %slot = alloca double, align 8
  br i1 %c, label %fwd, label %mid

fwd:
  %sq = fmul double %x, %x
  store double %sq, ptr %slot, align 8
  br label %mid

mid:
  br i1 %c, label %rev, label %exit

rev:
  %v = load double, ptr %slot, align 8
  br label %exit

exit:
  %r = phi double [ %v, %rev ], [ 0.000000e+00, %mid ]
  ret double %r
}

; CHECK-LABEL: define double @address(
; CHECK: mid:
; CHECK-NEXT:   br i1 %c, label %rev, label %exit
; CHECK: rev:
; CHECK-NEXT:   %v = load double, ptr %cell, align 8

; CHECK-LABEL: define double @chain(
; CHECK-NOT: phi
; CHECK: ret double %x

; CHECK-LABEL: define double @again(
; CHECK-NOT: phi
; CHECK: call void @use(double %x)
; CHECK-NOT: phi
; CHECK: ret double %x

; CHECK-LABEL: define double @unreached(
; CHECK-NOT: phi
; CHECK: ret double %x

; CHECK-LABEL: define double @other(
; CHECK-NOT: phi
; CHECK: ret double %x

; CHECK-LABEL: define double @kept(
; CHECK: mid:
; CHECK-NEXT:   %slot1 = phi double [ %sq, %fwd ], [ undef, %entry ]
; CHECK: exit:
; CHECK-NEXT:   %r = phi double [ %slot1, %rev ], [ 0.000000e+00, %mid ]
