;RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -enzyme -enzyme-blas-copy=1 -enzyme-lapack-copy=1 -enzyme-detect-readthrow=0 -S | FileCheck %s; fi
;RUN: %opt < %s %newLoadEnzyme -passes="enzyme" -enzyme-blas-copy=1 -enzyme-lapack-copy=1 -enzyme-detect-readthrow=0 -S | FileCheck %s

; y := alpha A x + beta y, with A symmetric and only its uplo triangle stored.
; The adjoint of alpha is dot(dy, A x). The reverse rule computes A x with a
; second symv call, which must pass uplo first, as the primal call does. It
; used to leave uplo out, so every argument from n on moved one place to the
; left, and through this Fortran ABI the hidden length of uplo took the type
; of the parameter it reached, incy, a pointer: an integer constant of that
; type is invalid (an i0 here; a crash in Julia).

;                       uplo,                   n,                       alpha,                  A,    lda,                    x,   incx,                    beta,                   y,    incy
declare void @dsymv_64_(i8* nocapture readonly, i8* nocapture readonly, i8* nocapture readonly, i8* , i8* nocapture readonly, i8*, i8* nocapture readonly, i8* nocapture readonly, i8* , i8* nocapture readonly, i64)

define void @f(i8* noalias %y, i8* noalias %A, i8* noalias %x, i8* noalias %alpha, i8* noalias %beta) {
entry:
  %uplo = alloca i8, align 1
  %n = alloca i64, align 16
  %n_p = bitcast i64* %n to i8*
  %lda = alloca i64, align 16
  %lda_p = bitcast i64* %lda to i8*
  %incx = alloca i64, align 16
  %incx_p = bitcast i64* %incx to i8*
  %incy = alloca i64, align 16
  %incy_p = bitcast i64* %incy to i8*
  store i8 85, i8* %uplo, align 1
  store i64 3, i64* %n, align 16
  store i64 5, i64* %lda, align 16
  store i64 1, i64* %incx, align 16
  store i64 1, i64* %incy, align 16
  call void @dsymv_64_(i8* %uplo, i8* %n_p, i8* %alpha, i8* %A, i8* %lda_p, i8* %x, i8* %incx_p, i8* %beta, i8* %y, i8* %incy_p, i64 1)
  ret void
}

declare dso_local void @__enzyme_autodiff(...)

define void @active(i8* %y, i8* %dy, i8* %A, i8* %x, i8* %alpha, i8* %dalpha, i8* %beta) {
entry:
  call void (...) @__enzyme_autodiff(void (i8*,i8*,i8*,i8*,i8*)* @f, metadata !"enzyme_dup", i8* %y, i8* %dy, metadata !"enzyme_const", i8* %A, metadata !"enzyme_const", i8* %x, metadata !"enzyme_dup", i8* %alpha, i8* %dalpha, metadata !"enzyme_const", i8* %beta)
  ret void
}

; CHECK: define internal void @diffef(i8* noalias %y, i8* %"y'", i8* noalias %A, i8* noalias %x, i8* noalias %alpha, i8* %"alpha'", i8* noalias %beta)
; CHECK: invertentry:
; CHECK:   %malloccall = tail call noalias nonnull i8* @malloc(i64 %mallocsize)
; CHECK-NEXT:   %[[Axd:.+]] = bitcast i8* %malloccall to double*
; CHECK-NEXT:   %[[Ax:.+]] = bitcast double* %[[Axd]] to i8*
; CHECK:   call void {{.*}}@dsymv_64_{{.*}}(i8* %uplo, i8* %n_p, i8* %fpcast.constant.fp.1.0, i8* %A, i8* %lda_p, i8* %x, i8* %incx_p, i8* %fpcast.constant.fp.0.0, i8* %[[Ax]], i64* %byref.constant.int.1, i64 1)
; CHECK-NEXT:   store i64 1, i64* %byref.constant.int.11, align 4
; CHECK-NEXT:   %[[dot:.+]] = call {{.*}}double @ddot_64_(i8* %n_p, i8* %"y'", i8* %incy_p, i8* %[[Ax]], i64* %byref.constant.int.11)
; CHECK-NEXT:   %[[da0:.+]] = bitcast i8* %"alpha'" to double*
; CHECK-NEXT:   %[[da1:.+]] = load double, double* %[[da0]], align 8
; CHECK-NEXT:   %[[da2:.+]] = fadd {{.*}}double %[[da1]], %[[dot]]
; CHECK-NEXT:   store double %[[da2]], double* %[[da0]], align 8
