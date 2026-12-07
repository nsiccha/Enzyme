;RUN: %opt < %s %newLoadEnzyme -passes="enzyme" -S -enzyme-detect-readthrow=0 | FileCheck %s

; trmm overwrites B, so its reverse rule for A works on the dense copy of B
; from before the call (m rows). Applied from the right, it passes that copy
; to gemv as a matrix: its leading dimension is max(1, m), not m.

declare void @dtrmm_64_(i8* nocapture readonly, i8* nocapture readonly, i8* nocapture readonly, i8* nocapture readonly, i64* nocapture readonly, i64* nocapture readonly, double* nocapture readonly, i8* nocapture readonly, i64* nocapture readonly, i8* nocapture, i64* nocapture readonly, i64, i64, i64, i64)

define void @f(i8* %A, i8* %B, double* %alpha, i64* %m, i64* %n, i64* %lda, i64* %ldb) {
entry:
  %side = alloca i8, align 1
  %uplo = alloca i8, align 1
  %transa = alloca i8, align 1
  %diag = alloca i8, align 1
  store i8 82, i8* %side, align 1
  store i8 85, i8* %uplo, align 1
  store i8 78, i8* %transa, align 1
  store i8 78, i8* %diag, align 1
  call void @dtrmm_64_(i8* %side, i8* %uplo, i8* %transa, i8* %diag, i64* %m, i64* %n, double* %alpha, i8* %A, i64* %lda, i8* %B, i64* %ldb, i64 1, i64 1, i64 1, i64 1)
  ret void
}

declare dso_local void @__enzyme_autodiff(...)

define void @active(i8* %A, i8* %dA, i8* %B, i8* %dB, double* %alpha, i64* %m, i64* %n, i64* %lda, i64* %ldb) {
entry:
  call void (...) @__enzyme_autodiff(void (i8*, i8*, double*, i64*, i64*, i64*, i64*)* @f, metadata !"enzyme_dup", i8* %A, i8* %dA, metadata !"enzyme_dup", i8* %B, i8* %dB, metadata !"enzyme_const", double* %alpha, metadata !"enzyme_const", i64* %m, metadata !"enzyme_const", i64* %n, metadata !"enzyme_const", i64* %lda, metadata !"enzyme_const", i64* %ldb)
  ret void
}

; CHECK: define internal void @diffef(
; CHECK:        %[[e:.+]] = icmp slt i64 %{{.+}}, 1
; CHECK-NEXT:   %[[ld:.+]] = select i1 %[[e]], i64* %byref.int.one, i64* %m
; CHECK:        %[[lda:.+]] = select i1 %{{.+}}, i64* %ldb, i64* %[[ld]]
; CHECK:        call void @dgemv_64_(i8* %byref.side_to_trans.side, i64* %{{.+}}, i64* %{{.+}}, double* %alpha, i8* %{{.+}}, i64* %[[lda]], i8* %{{.+}})
