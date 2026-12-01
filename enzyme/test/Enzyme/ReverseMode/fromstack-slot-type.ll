; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-detect-readthrow=0 -passes="enzyme" -S | FileCheck %s; fi

; A stack slot the reverse pass needs moves to the heap, and the allocation
; that replaces it records the slot's type in its `enzyme_fromstack` marker.
; The type must be recorded as a value of that type: its address would differ
; from run to run and name nothing in the written module.

declare double @__enzyme_reverse(...)

define void @keep(ptr writeonly nocapture nonnull noundef %out, ptr %r) {
entry:
  store ptr %r, ptr %out, align 8
  ret void
}

define double @mid(ptr %rp, double %x) {
entry:
  %r = alloca { double, i64 }, align 8
  store double %x, ptr %r
  call void @keep(ptr nonnull noundef %rp, ptr %r)
  %ld1 = load ptr, ptr %rp, align 8
  %ld = load double, ptr %ld1, align 8
  ret double %ld
}

define double @dmid(double %x) {
entry:
  %call = tail call double (...) @__enzyme_reverse(ptr @mid, ptr null, ptr null, double %x, double 1.0, ptr null)
  ret double %call
}

; CHECK: call {{.*}} ptr @malloc(i64 16), !enzyme_fromstack ![[SLOT:[0-9]+]]
; CHECK: ![[SLOT]] = !{i64 8, { double, i64 } poison}
