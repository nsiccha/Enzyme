; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | FileCheck %s; fi

; Every load is overwritten. %a is needed to differentiate its square, so it is
; cached. %b and %c are only needed for the square of their sum %p, which is
; cached instead of both. Nothing in the reverse pass needs %s.

declare double @__enzyme_autodiff(...)

define double @f(ptr noalias %x) {
entry:
  %x1 = getelementptr inbounds double, ptr %x, i64 1
  %x2 = getelementptr inbounds double, ptr %x, i64 2
  %x3 = getelementptr inbounds double, ptr %x, i64 3
  %a = load double, ptr %x, align 8
  %b = load double, ptr %x1, align 8
  %c = load double, ptr %x2, align 8
  %s = load double, ptr %x3, align 8
  %aa = fmul double %a, %a
  %p = fadd double %b, %c
  %pp = fmul double %p, %p
  %t = fadd double %aa, %pp
  %r = fadd double %t, %s
  store double 0.000000e+00, ptr %x, align 8
  store double 0.000000e+00, ptr %x1, align 8
  store double 0.000000e+00, ptr %x2, align 8
  store double 0.000000e+00, ptr %x3, align 8
  ret double %r
}

define double @caller(ptr noalias %x) {
entry:
  %r = call double @f(ptr %x)
  %rr = fmul double %r, %r
  ret double %rr
}

define void @d(ptr %x, ptr %dx) {
  %r = call double (...) @__enzyme_autodiff(ptr @caller, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret void
}

; CHECK: define internal { { double, double }, double } @augmented_f(
; CHECK: %a = load double, ptr %x, align 8
; CHECK-NEXT: %[[SLOTA:.+]] = getelementptr inbounds { double, double }, ptr %{{.+}}, i32 0, i32 0
; CHECK-NEXT: store double %a, ptr %[[SLOTA]]
; CHECK: %p = fadd double %b, %c
; CHECK-NEXT: %[[SLOTP:.+]] = getelementptr inbounds { double, double }, ptr %{{.+}}, i32 0, i32 1
; CHECK-NEXT: store double %p, ptr %[[SLOTP]]

; CHECK: define internal void @diffef({{.*}}, { double, double } %tapeArg)
; CHECK-DAG: %a = extractvalue { double, double } %tapeArg, 0
; CHECK-DAG: %p = extractvalue { double, double } %tapeArg, 1
