;RUN: %opt < %s %newLoadEnzyme -passes="enzyme" -S -enzyme-detect-readthrow=0 | FileCheck %s

; The blocked Cholesky adjoint must bypass BLAS on an empty matrix.
; Both triangles use the fixed block stride for the scratch matrix.

declare void @dpotrf_64_(i8* nocapture readonly, i64* nocapture readonly, i8* nocapture, i64* nocapture readonly, i8* nocapture, i64)

define void @f(i8* %A, i64* %n, i64* %lda) {
entry:
  %info = alloca i64, align 1
  %info_p = bitcast i64* %info to i8*
  %uplo = alloca i8, align 1
  store i8 85, i8* %uplo, align 1
  call void @dpotrf_64_(i8* %uplo, i64* %n, i8* %A, i64* %lda, i8* %info_p, i64 1)
  ret void
}

declare dso_local void @__enzyme_autodiff(...)

define void @active(i8* %A, i8* %dA, i64* %n, i64* %lda) {
entry:
  call void (...) @__enzyme_autodiff(void (i8*, i64*, i64*)* @f, metadata !"enzyme_dup", i8* %A, i8* %dA, metadata !"enzyme_const", i64* %n, metadata !"enzyme_const", i64* %lda)
  ret void
}

; CHECK-LABEL: define internal void @diffef(i8* %A, i8* %"A'", i64* %n, i64* %lda)
; CHECK: invertentry:
; CHECK: %[[N:.+]] = load i64, i64* %n,
; CHECK-NEXT: %[[EMPTY:.+]] = icmp sle i64 %[[N]], 0
; CHECK-NEXT: br i1 %[[EMPTY]], label %[[EXIT:__enzyme_potrf_rev_.*[.]exit]], label %work.i
; CHECK: work.i:
; CHECK: store i64 64, i64* %byref.nb.i,
; CHECK: call void @dgemm_64_({{.*}}i8* %[[BUF:[0-9]+]], i64* %byref.nb.i, i64 1, i64 1)
; CHECK: call void @dgemm_64_({{.*}}i8* %[[BUF]], i64* %byref.nb.i, i64 1, i64 1)
; CHECK: [[EXIT]]:
; CHECK: ret void
