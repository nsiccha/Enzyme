; RUN: if [ %llvmver -ge 15 ] && [ %llvmver -lt 17 ]; then %opt < %s %newLoadEnzyme -opaque-pointers -passes="enzyme-run-attributor" -S | FileCheck %s; fi

; The Attributor run that a frontend asks for before differentiation derives
; what a function does with a pointer argument, and not its alignment: that
; asked, at every load and store, for a walk over the instructions that must
; execute with it. A load keeps the alignment it states.

define internal double @inner(ptr %p) {
entry:
  %v = load double, ptr %p, align 8
  ret double %v
}

define double @outer(ptr %q) {
entry:
  %r = call double @inner(ptr %q)
  ret double %r
}

; CHECK: define internal double @inner(ptr
; CHECK-SAME: readonly
; CHECK-NOT: align
; CHECK-SAME: %p)
; CHECK: %v = load double, ptr %p, align 8
; CHECK: define double @outer(ptr
; CHECK-SAME: readonly
; CHECK-NOT: align
; CHECK-SAME: %q)
