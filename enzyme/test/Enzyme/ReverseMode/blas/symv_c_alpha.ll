;RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -enzyme -enzyme-detect-readthrow=0 -S | FileCheck %s; fi
;RUN: %opt < %s %newLoadEnzyme -passes="enzyme" -enzyme-detect-readthrow=0 -S | FileCheck %s

; y := alpha A x + beta y through cblas, with A symmetric and only its uplo
; triangle stored. The adjoint of alpha is dot(dy, A x). The reverse rule
; computes A x with a second cblas_dsymv call, which must pass the primal
; call's layout and uplo. It used to leave uplo out, so the call took ten of
; the eleven arguments, with n where uplo belongs and 1.0 where n belongs.

declare void @cblas_dsymv(i32, i8, i32, double, double*, i32, double*, i32, double, double*, i32)

define void @f(double* noalias %y, double* noalias %A, double* noalias %x, double %alpha, double %beta) {
entry:
  call void @cblas_dsymv(i32 102, i8 76, i32 3, double %alpha, double* %A, i32 5, double* %x, i32 1, double %beta, double* %y, i32 1)
  ret void
}

declare dso_local double @__enzyme_autodiff(...)

define double @active(double* %y, double* %dy, double* %A, double* %x, double %alpha, double %beta) {
entry:
  %r = call double (...) @__enzyme_autodiff(void (double*,double*,double*,double,double)* @f, metadata !"enzyme_dup", double* %y, double* %dy, metadata !"enzyme_const", double* %A, metadata !"enzyme_const", double* %x, double %alpha, metadata !"enzyme_const", double %beta)
  ret double %r
}

; CHECK: define internal { double } @diffef(double* noalias %y, double* %"y'", double* noalias %A, double* noalias %x, double %alpha, double %beta)
; CHECK: invertentry:
; CHECK-NEXT:   %malloccall = tail call noalias nonnull dereferenceable(24) dereferenceable_or_null(24) i8* @malloc(i32 24)
; CHECK-NEXT:   %[[Ax:.+]] = bitcast i8* %malloccall to double*
; CHECK-NEXT:   call void @cblas_dsymv(i32 102, i8 76, i32 3, double 1.000000e+00, double* %A, i32 5, double* %x, i32 1, double 0.000000e+00, double* %[[Ax]], i32 1)
; CHECK-NEXT:   %[[dot:.+]] = call {{.*}}double @cblas_ddot(i32 3, double* nocapture readonly %"y'", i32 1, double* nocapture readonly %[[Ax]], i32 1)
; CHECK-NEXT:   %[[da0:.+]] = load double, double* %"alpha'de", align 8
; CHECK-NEXT:   %[[da1:.+]] = fadd {{.*}}double %[[da0]], %[[dot]]
; CHECK-NEXT:   store double %[[da1]], double* %"alpha'de", align 8
