;RUN: %opt < %s %newLoadEnzyme -passes="enzyme" -S -enzyme-detect-readthrow=0 | FileCheck %s

; The Cholesky solve adjoint uses n as the stride of its scratch matrix.
; Only positive n and nrhs may reach the symmetric update and multiply.

declare void @dpotrs_64_(i8* nocapture readonly, i64* nocapture readonly, i64* nocapture readonly, i8* nocapture readonly, i64* nocapture readonly, i8* nocapture, i64* nocapture readonly, i8* nocapture, i64)

define void @f(i8* %A, i8* %B, i64* %n, i64* %nrhs, i64* %lda, i64* %ldb) {
entry:
  %info = alloca i64, align 1
  %info_p = bitcast i64* %info to i8*
  %uplo = alloca i8, align 1
  store i8 85, i8* %uplo, align 1
  call void @dpotrs_64_(i8* %uplo, i64* %n, i64* %nrhs, i8* %A, i64* %lda, i8* %B, i64* %ldb, i8* %info_p, i64 1)
  ret void
}

declare dso_local void @__enzyme_autodiff(...)

define void @active(i8* %A, i8* %dA, i8* %B, i8* %dB, i64* %n, i64* %nrhs, i64* %lda, i64* %ldb) {
entry:
  call void (...) @__enzyme_autodiff(void (i8*, i8*, i64*, i64*, i64*, i64*)* @f, metadata !"enzyme_dup", i8* %A, i8* %dA, metadata !"enzyme_dup", i8* %B, i8* %dB, metadata !"enzyme_const", i64* %n, metadata !"enzyme_const", i64* %nrhs, metadata !"enzyme_const", i64* %lda, metadata !"enzyme_const", i64* %ldb)
  ret void
}

; CHECK-LABEL: define internal void @diffef(
; CHECK: invertentry:
; CHECK: %[[N:.+]] = load i64, i64* %n,
; CHECK-NEXT: %[[R:.+]] = load i64, i64* %nrhs,
; CHECK-NEXT: %[[NO_ROWS:.+]] = icmp sle i64 %[[N]], 0
; CHECK-NEXT: %[[NO_COLS:.+]] = icmp sle i64 %[[R]], 0
; CHECK-NEXT: %[[EMPTY:.+]] = or i1 %[[NO_ROWS]], %[[NO_COLS]]
; CHECK-NEXT: br i1 %[[EMPTY]], label %[[EXIT:__enzyme_potrs_rev_.*[.]exit]], label %work.i
; CHECK: work.i:
; CHECK: call void @dsyr2k_64_({{.*}}i64* %n, i64* %nrhs, {{.*}}i8* %[[BUF:[a-zA-Z0-9.]+]], i64* %n, i64 1, i64 1)
; CHECK: call void @dtrmm_64_({{.*}}i8* %A, i64* %lda, i8* %[[BUF]], i64* %n, i64 1, i64 1, i64 1, i64 1)
; CHECK: [[EXIT]]:
; CHECK: ret void
