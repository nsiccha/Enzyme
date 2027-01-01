;RUN: %opt < %s %newLoadEnzyme -passes="enzyme" -S -enzyme-detect-readthrow=0 | FileCheck %s

; TRMM overwrites B. Its adjoint uses a dense cache of B with stride m.
; For right multiplication p is m. The rank-k update must skip that cache
; when either dimension is empty, whichever operand holds the copy.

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

; CHECK-LABEL: define internal void @diffef(
; CHECK: %cache.B = bitcast i8* %malloccall to double*
; CHECK: invertentry:
; CHECK: %[[M0:.+]] = load i64, i64* %m,
; CHECK-NEXT: %[[M_EMPTY:.+]] = icmp slt i64 %[[M0]], 1
; CHECK-NEXT: %[[DENSE_LD:.+]] = select i1 %[[M_EMPTY]], i64* %byref.int.one, i64* %m
; CHECK: %[[M:.+]] = load i64, i64* %m, align 4, !noalias
; CHECK-NEXT: %[[N:.+]] = load i64, i64* %n, align 4, !noalias
; CHECK: %k.i = select i1 %[[LEFT:.+]], i64 %[[M]], i64 %[[N]]
; CHECK: %p.i = select i1 %[[LEFT]], i64 %[[N]], i64 %[[M]]
; CHECK: %ld1.i = select i1 %w.first.i, i64* %ldb, i64* %[[DENSE_LD]]
; CHECK: %ld2.i = select i1 %w.first.i, i64* %[[DENSE_LD]], i64* %ldb
; CHECK: %k.eff.i = sub i64 %k.i,
; CHECK: %[[NO_K:.+]] = icmp sle i64 %k.eff.i, 0
; CHECK-NEXT: %[[NO_P:.+]] = icmp sle i64 %p.i, 0
; CHECK-NEXT: %[[EMPTY:.+]] = or i1 %[[NO_K]], %[[NO_P]]
; CHECK-NEXT: br i1 %[[EMPTY]], label %[[EXIT:__enzyme_tri_rank_k_.*[.]exit]], label %trk.work.i
; CHECK: call void @__enzyme_tri_rank_k_blk_{{.*}}i64* %ld1.i, {{.*}}i64* %ld2.i,
; CHECK: [[EXIT]]:
; CHECK: call void @dtrmm_64_({{.*}}i8* %"B'", i64* %ldb,
