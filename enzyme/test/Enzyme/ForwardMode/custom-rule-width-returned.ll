; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify" -S | FileCheck %s; fi

; A rule written in LLVM IR for several shadows of a function without pointer
; parameters has them only in what it returns. Enzyme calls it once, as it is.

@__enzyme_register_derivative_mk = global [2 x ptr] [ptr @mk, ptr @mk_fwd]

declare noalias ptr @malloc(i64)

define internal ptr @mk() {
entry:
  %p = call noalias ptr @malloc(i64 8)
  ret ptr %p
}

define internal { ptr, [2 x ptr] } @mk_fwd() {
entry:
  %p = call noalias ptr @malloc(i64 8)
  %t = call noalias ptr @malloc(i64 16)
  %t1 = getelementptr inbounds double, ptr %t, i64 1
  %s0 = insertvalue [2 x ptr] undef, ptr %t, 0
  %s1 = insertvalue [2 x ptr] %s0, ptr %t1, 1
  %r0 = insertvalue { ptr, [2 x ptr] } undef, ptr %p, 0
  %r1 = insertvalue { ptr, [2 x ptr] } %r0, [2 x ptr] %s1, 1
  ret { ptr, [2 x ptr] } %r1
}

define void @f(ptr %x, ptr %y) {
entry:
  %p = call ptr @mk()
  %v = load double, ptr %x, !tbaa !0
  store double %v, ptr %p, !tbaa !0
  %w = load double, ptr %p, !tbaa !0
  %r = fmul double %w, %w
  store double %r, ptr %y, !tbaa !0
  ret void
}

define void @caller(ptr %x, ptr %dx, ptr %dx2, ptr %y, ptr %dy, ptr %dy2) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr %x, ptr %dx, ptr %dx2, metadata !"enzyme_dup", ptr %y, ptr %dy, ptr %dy2)
  ret void
}

declare void @__enzyme_fwddiff(...)

!0 = !{!1, !1, i64 0}
!1 = !{!"double", !2, i64 0}
!2 = !{!"omnipotent char", !3, i64 0}
!3 = !{!"C"}

; CHECK-NOT: batchderivative_mk
; CHECK: define internal void @fwddiffe2f(
; CHECK: call { ptr, [2 x ptr] } @mk_fwd()
; CHECK-NOT: call { ptr, [2 x ptr] } @mk_fwd()
; CHECK: ret void
