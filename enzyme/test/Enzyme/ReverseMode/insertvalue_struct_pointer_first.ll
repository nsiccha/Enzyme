; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s; fi

; The struct that is inserted starts with a pointer, and the number after it
; has a derivative.

define double @tester(double %p, ptr %x) {
entry:
  %q = load ptr, ptr %x, align 8, !tbaa !2
  %vp = getelementptr inbounds { ptr, double }, ptr %x, i64 0, i32 1
  %v = load double, ptr %vp, align 8, !tbaa !0
  %half = insertvalue { ptr, double } undef, ptr %q, 0
  %inner = insertvalue { ptr, double } %half, double %v, 1
  %outer = insertvalue { i64, { ptr, double } } undef, { ptr, double } %inner, 1
  %w = extractvalue { i64, { ptr, double } } %outer, 1, 1
  %r = fmul double %w, %p
  ret double %r
}

define double @derivative(double %p, ptr %x, ptr %dx) {
entry:
  %d = call double (...) @__enzyme_autodiff(ptr @tester, double %p, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret double %d
}

declare double @__enzyme_autodiff(...)

!0 = !{!1, !1, i64 0}
!1 = !{!"double", !4, i64 0}
!2 = !{!3, !3, i64 0}
!3 = !{!"any pointer", !4, i64 0}
!4 = !{!"omnipotent char", !5, i64 0}
!5 = !{!"Simple C/C++ TBAA"}

; CHECK: define internal { double } @diffetester(double %p, ptr
; CHECK:   %[[outer:.+]] = load { i64, { ptr, double } }, ptr %"outer'de"
; CHECK-NEXT:   %[[inner:.+]] = extractvalue { i64, { ptr, double } } %[[outer]], 1
