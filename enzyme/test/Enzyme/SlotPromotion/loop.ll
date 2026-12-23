; RUN: if [ %llvmver -lt 17 ]; then %opt < %s %newLoadEnzyme -opaque-pointers -passes="enzyme-promote-slots" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 17 ]; then %opt < %s %newLoadEnzyme -passes="enzyme-promote-slots" -S | FileCheck %s; fi

; A slot that a loop adds to becomes a PHI node of the loop.

define double @loop(ptr %x, i64 %n) {
entry:
  %acc = alloca double, align 8
  store double 0.000000e+00, ptr %acc, align 8
  br label %body

body:
  %i = phi i64 [ 0, %entry ], [ %next, %body ]
  %p = getelementptr inbounds double, ptr %x, i64 %i
  %v = load double, ptr %p, align 8
  %old = load double, ptr %acc, align 8
  %new = fadd double %old, %v
  store double %new, ptr %acc, align 8
  %next = add i64 %i, 1
  %done = icmp eq i64 %next, %n
  br i1 %done, label %exit, label %body

exit:
  %res = load double, ptr %acc, align 8
  ret double %res
}

; CHECK-LABEL: define double @loop(
; CHECK-NOT: alloca
; CHECK: body:
; CHECK-NEXT:   %acc1 = phi double {{(\[ %new, %body \], \[ 0.000000e\+00, %entry \]|\[ 0.000000e\+00, %entry \], \[ %new, %body \])}}
; CHECK-NEXT:   %i = phi i64 [ 0, %entry ], [ %next, %body ]
; CHECK:        %new = fadd double %acc1, %v
; CHECK-NOT: store
; CHECK: exit:
; CHECK-NEXT:   ret double %new
