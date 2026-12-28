; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | FileCheck %s; fi

; Reverse can run the forward part of a call in the reverse pass, together with
; its reverse part. "enzyme_split_reverse" keeps the forward part where the
; call is: the load after it then comes after it in the derivative too.

define internal void @joined(ptr %p) noinline {
  %v = load double, ptr %p, align 8
  %m = fmul double %v, %v
  store double %m, ptr %p, align 8
  ret void
}

define internal void @split(ptr %p) noinline "enzyme_split_reverse" {
  %v = load double, ptr %p, align 8
  %m = fmul double %v, %v
  store double %m, ptr %p, align 8
  ret void
}

define double @reads_joined(ptr %p) {
  call void @joined(ptr %p)
  %v = load double, ptr %p, align 8
  ret double %v
}

define double @reads_split(ptr %p) {
  call void @split(ptr %p)
  %v = load double, ptr %p, align 8
  ret double %v
}

declare void @__enzyme_autodiff(...)

define void @d_joined(ptr %p, ptr %dp) {
  call void (...) @__enzyme_autodiff(ptr @reads_joined, metadata !"enzyme_dup", ptr %p, ptr %dp)
  ret void
}

define void @d_split(ptr %p, ptr %dp) {
  call void (...) @__enzyme_autodiff(ptr @reads_split, metadata !"enzyme_dup", ptr %p, ptr %dp)
  ret void
}

; CHECK: define internal void @differeads_joined(
; CHECK-NOT: @augmented_joined
; CHECK: call void @diffejoined(ptr %p, ptr %"p'")
; CHECK: define internal void @differeads_split(
; CHECK: call {{.*}} @augmented_split(ptr %p, ptr %"p'")
; CHECK: call void @diffesplit(ptr %p, ptr %"p'", {{.*}})
