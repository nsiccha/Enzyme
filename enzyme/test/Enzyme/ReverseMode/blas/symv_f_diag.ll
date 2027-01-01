;RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -enzyme -enzyme-blas-copy=1 -enzyme-lapack-copy=1 -enzyme-detect-readthrow=0 -S | FileCheck %s; fi
;RUN: %opt < %s %newLoadEnzyme -passes="enzyme" -enzyme-blas-copy=1 -enzyme-lapack-copy=1 -enzyme-detect-readthrow=0 -S | FileCheck %s

; y := alpha A x + beta y, with A symmetric and only its uplo triangle stored.
; A stored off-diagonal entry A[i,j] stands for both A[i,j] and A[j,i], so its
; adjoint is alpha (x_i dy_j + dy_i x_j): what syr2(alpha, x, dy, dA) adds.
; A diagonal entry's adjoint is alpha x_i dy_i, half of what syr2 adds there.
; The rule saves the diagonal of dA (stride lda + 1), runs syr2, and then takes
; back half of syr2's addition to the diagonal with two axpy calls, as the symm
; rule does: tmp := tmp - diag(dA) = -2t, then diag(dA) += 0.5 tmp. Restoring
; the saved diagonal instead left the diagonal's adjoint at zero.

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
  store i8 76, i8* %uplo, align 1
  store i64 3, i64* %n, align 16
  store i64 5, i64* %lda, align 16
  store i64 1, i64* %incx, align 16
  store i64 1, i64* %incy, align 16
  call void @dsymv_64_(i8* %uplo, i8* %n_p, i8* %alpha, i8* %A, i8* %lda_p, i8* %x, i8* %incx_p, i8* %beta, i8* %y, i8* %incy_p, i64 1)
  ret void
}

declare dso_local void @__enzyme_autodiff(...)

define void @active(i8* %y, i8* %dy, i8* %A, i8* %dA, i8* %x, i8* %alpha, i8* %beta) {
entry:
  call void (...) @__enzyme_autodiff(void (i8*,i8*,i8*,i8*,i8*)* @f, metadata !"enzyme_dup", i8* %y, i8* %dy, metadata !"enzyme_dup", i8* %A, i8* %dA, metadata !"enzyme_const", i8* %x, metadata !"enzyme_const", i8* %alpha, metadata !"enzyme_const", i8* %beta)
  ret void
}

; CHECK: define internal void @diffef(i8* noalias %y, i8* %"y'", i8* noalias %A, i8* %"A'", i8* noalias %x, i8* noalias %alpha, i8* noalias %beta)
; CHECK: invertentry:
; CHECK-NEXT:   store i64 1, i64* %byref.int.one, align 4
; CHECK-NEXT:   store double 2.000000e+00, double* %byref.constant.fp.2.0, align 8
; CHECK-NEXT:   %fpcast.constant.fp.2.0 = bitcast double* %byref.constant.fp.2.0 to i8*
; CHECK-NEXT:   store i64 1, i64* %byref.constant.int.1, align 4
; CHECK-NEXT:   %[[lda0:.+]] = bitcast i8* %lda_p to i64*
; CHECK-NEXT:   %[[lda1:.+]] = load i64, i64* %[[lda0]], align 4
; CHECK-NEXT:   %[[one1:.+]] = load i64, i64* %byref.constant.int.1, align 4
; CHECK-NEXT:   %[[diag1:.+]] = add i64 %[[lda1]], %[[one1]]
; CHECK-NEXT:   store i64 %[[diag1]], i64* %byref.Add, align 4
; CHECK-NEXT:   call void @dscal_64_(i8* %n_p, i8* %fpcast.constant.fp.2.0, i8* %"A'", i64* %byref.Add)
; CHECK-NEXT:   call void {{.*}}@dsyr2_64_{{.*}}(i8* %uplo, i8* %n_p, i8* %alpha, i8* %x, i8* %incx_p, i8* %"y'", i8* %incy_p, i8* %"A'", i8* %lda_p, i64 1)
; CHECK-NEXT:   store double 5.000000e-01, double* %byref.constant.fp.0.5, align 8
; CHECK-NEXT:   %fpcast.constant.fp.0.5 = bitcast double* %byref.constant.fp.0.5 to i8*
; CHECK-NEXT:   store i64 1, i64* %byref.constant.int.11, align 4
; CHECK-NEXT:   %[[lda2:.+]] = bitcast i8* %lda_p to i64*
; CHECK-NEXT:   %[[lda3:.+]] = load i64, i64* %[[lda2]], align 4
; CHECK-NEXT:   %[[one2:.+]] = load i64, i64* %byref.constant.int.11, align 4
; CHECK-NEXT:   %[[diag2:.+]] = add i64 %[[lda3]], %[[one2]]
; CHECK-NEXT:   store i64 %[[diag2]], i64* %byref.Add2, align 4
; CHECK-NEXT:   call void @dscal_64_(i8* %n_p, i8* %fpcast.constant.fp.0.5, i8* %"A'", i64* %byref.Add2)
; CHECK-NOT:    call void @dcopy_64_
; CHECK:      __enzyme_vec_scal_d_64__{{.*}}.exit:
; CHECK:        ret void
