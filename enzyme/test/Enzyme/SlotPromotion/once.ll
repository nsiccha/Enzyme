; RUN: if [ %llvmver -lt 17 ]; then %opt < %s %newLoadEnzyme -opaque-pointers -passes="enzyme-promote-slots" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 17 ]; then %opt < %s %newLoadEnzyme -passes="enzyme-promote-slots" -S | FileCheck %s; fi

; A slot with one store that does not dominate its load, as a derivative has for
; a value of its forward part that its reverse part reads under the same
; condition: one PHI node where the ways with and without the store meet, and
; none in the blocks further down, however many lie between.

define double @once(i1 %c, i1 %d, double %v) {
entry:
  %slot = alloca double, align 8
  br i1 %c, label %a, label %m

a:
  %w = fmul double %v, %v
  store double %w, ptr %slot, align 8
  br label %m

m:
  br i1 %d, label %n1, label %n2

n1:
  br label %n3

n2:
  br label %n3

n3:
  br i1 %c, label %r, label %exit

r:
  %res = load double, ptr %slot, align 8
  ret double %res

exit:
  ret double 0.000000e+00
}

; A slot that nothing stores to reads undef in every block.

define double @never(i1 %c) {
entry:
  %slot = alloca double, align 8
  br i1 %c, label %a, label %b

a:
  %x = load double, ptr %slot, align 8
  ret double %x

b:
  %y = load double, ptr %slot, align 8
  ret double %y
}

; CHECK-LABEL: define double @once(
; CHECK-NOT: alloca
; CHECK-NOT: store
; CHECK: m:
; CHECK-NEXT:   %slot1 = phi double {{(\[ %w, %a \], \[ undef, %entry \]|\[ undef, %entry \], \[ %w, %a \])}}
; CHECK-NOT: phi
; CHECK: r:
; CHECK-NEXT:   ret double %slot1

; CHECK-LABEL: define double @never(
; CHECK-NOT: alloca
; CHECK: a:
; CHECK-NEXT:   ret double undef
; CHECK: b:
; CHECK-NEXT:   ret double undef
