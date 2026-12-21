;RUN: %opt < %s %newLoadEnzyme -passes="enzyme" -S -enzyme-detect-readthrow=0 | FileCheck %s

; The reverse rule of trmv with a unit lower triangle loops over n - 1 columns
; of A. For n = 0 that count is -1: the loop must not run at all.

declare void @dtrmv_64_(i8* nocapture readonly, i8* nocapture readonly, i8* nocapture readonly, i64* nocapture readonly, i8* nocapture readonly, i64* nocapture readonly, i8* nocapture, i64* nocapture readonly, i64, i64, i64)

define void @f(i8* %A, i8* %x, i64* %n, i64* %lda, i64* %incx) {
entry:
  %uplo = alloca i8, align 1
  %trans = alloca i8, align 1
  %diag = alloca i8, align 1
  store i8 76, i8* %uplo, align 1
  store i8 78, i8* %trans, align 1
  store i8 85, i8* %diag, align 1
  call void @dtrmv_64_(i8* %uplo, i8* %trans, i8* %diag, i64* %n, i8* %A, i64* %lda, i8* %x, i64* %incx, i64 1, i64 1, i64 1)
  ret void
}

declare dso_local void @__enzyme_autodiff(...)

define void @active(i8* %A, i8* %dA, i8* %x, i8* %dx, i64* %n, i64* %lda, i64* %incx) {
entry:
  call void (...) @__enzyme_autodiff(void (i8*, i8*, i64*, i64*, i64*)* @f, metadata !"enzyme_dup", i8* %A, i8* %dA, metadata !"enzyme_dup", i8* %x, i8* %dx, metadata !"enzyme_const", i64* %n, metadata !"enzyme_const", i64* %lda, metadata !"enzyme_const", i64* %incx)
  ret void
}

; CHECK-LABEL: define internal void @diffef(
; CHECK: invertentry:
; CHECK: %[[N:.+]] = load i64, i64* %n,
; CHECK: %diag.shift.i = select i1 %{{.+}}, i64 0, i64 1
; CHECK-NEXT: %n.eff.i = sub i64 %[[N]], %diag.shift.i
; CHECK-NEXT: %[[SKIP:.+]] = icmp sle i64 %n.eff.i, 0
; CHECK-NEXT: br i1 %[[SKIP]], label %[[EXIT:__enzyme_tri_rank1_update_.*[.]exit]], label %work.i
; CHECK: call void @daxpy_64_(
; CHECK: [[EXIT]]:
; CHECK: call void @dtrmv_64_({{.*}}i8* %"x'", i64* %incx,
