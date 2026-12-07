;RUN: %opt < %s %newLoadEnzyme -passes="enzyme" -enzyme-lapack-copy=1 -S -enzyme-detect-readthrow=0 | FileCheck %s

; The rule for alpha multiplies the copies the derivative keeps of A and B. B is
; overwritten after the call, so its copy is dense with leading dimension
; max(1, rows), and B has k rows for transb = 'N' (n for 'T'). The rule must read
; the copy with that leading dimension: here k = 8, not n = 3.

declare void @dgemm_64_(i8* nocapture readonly, i8* nocapture readonly, i8* nocapture readonly, i8* nocapture readonly, i8* nocapture readonly, i8* nocapture readonly, i8*, i8* nocapture readonly, i8*, i8* nocapture readonly, i8* nocapture readonly, i8*, i8* nocapture readonly, i64, i64)

define void @f(i8* noalias %C, i8* noalias %A, i8* noalias %B, i8* noalias %alpha, i8* noalias %beta) {
entry:
  %transa = alloca i8, align 1
  %transb = alloca i8, align 1
  %m = alloca i64, align 16
  %m_p = bitcast i64* %m to i8*
  %n = alloca i64, align 16
  %n_p = bitcast i64* %n to i8*
  %k = alloca i64, align 16
  %k_p = bitcast i64* %k to i8*
  %lda = alloca i64, align 16
  %lda_p = bitcast i64* %lda to i8*
  %ldb = alloca i64, align 16
  %ldb_p = bitcast i64* %ldb to i8*
  %ldc = alloca i64, align 16
  %ldc_p = bitcast i64* %ldc to i8*
  store i8 78, i8* %transa, align 1
  store i8 78, i8* %transb, align 1
  store i64 4, i64* %m, align 16
  store i64 3, i64* %n, align 16
  store i64 8, i64* %k, align 16
  store i64 4, i64* %lda, align 16
  store i64 8, i64* %ldb, align 16
  store i64 4, i64* %ldc, align 16
  call void @dgemm_64_(i8* %transa, i8* %transb, i8* %m_p, i8* %n_p, i8* %k_p, i8* %alpha, i8* %A, i8* %lda_p, i8* %B, i8* %ldb_p, i8* %beta, i8* %C, i8* %ldc_p, i64 1, i64 1)
  %ptr = bitcast i8* %B to double*
  store double 0.0000000e+00, double* %ptr, align 8
  ret void
}

declare dso_local void @__enzyme_autodiff(...)

define void @active(i8* %C, i8* %dC, i8* %A, i8* %dA, i8* %B, i8* %dB, i8* %alpha, i8* %dalpha, i8* %beta) {
entry:
  call void (...) @__enzyme_autodiff(void (i8*,i8*,i8*,i8*,i8*)* @f, metadata !"enzyme_dup", i8* %C, i8* %dC, metadata !"enzyme_dup", i8* %A, i8* %dA, metadata !"enzyme_dup", i8* %B, i8* %dB, metadata !"enzyme_dup", i8* %alpha, i8* %dalpha, metadata !"enzyme_const", i8* %beta)
  ret void
}

; The copy of B has rows k for transb = 'N' and n otherwise.
; CHECK: define internal void @diffef(
; CHECK:        %[[tb0:.+]] = load i8, i8* %transb
; CHECK:        %[[rows0:.+]] = select i1 %{{.+}}, i8* %k_p, i8* %n_p
; CHECK:        %cache.B = bitcast i8* %malloccall to double*
; CHECK:        call void @dlacpy_64_(i8* %byref.copy.garbage, i8* %[[rows0]], i8* %{{.+}}, i8* %B, i8* %ldb_p, double* %cache.B, i8* %{{.+}}, i64 1)

; alpha's rule reads the copy with max(1, those rows) as its leading dimension.
; CHECK: invertentry:
; CHECK:        %[[cacheB:.+]] = bitcast double* %cache.B to i8*
; CHECK:        %[[tb:.+]] = load i8, i8* %transb
; CHECK-NEXT:   %[[isN:.+]] = icmp eq i8 %[[tb]], 78
; CHECK-NEXT:   %[[isn:.+]] = icmp eq i8 %[[tb]], 110
; CHECK-NEXT:   %[[normal:.+]] = or i1 %[[isn]], %[[isN]]
; CHECK-NEXT:   %[[rows:.+]] = select i1 %[[normal]], i8* %k_p, i8* %n_p
; CHECK-NEXT:   %[[rowsp:.+]] = bitcast i8* %[[rows]] to i64*
; CHECK-NEXT:   %[[rowsv:.+]] = load i64, i64* %[[rowsp]]
; CHECK-NEXT:   %[[empty:.+]] = icmp slt i64 %[[rowsv]], 1
; CHECK-NEXT:   %[[one:.+]] = bitcast i64* %byref.int.one to i8*
; CHECK-NEXT:   %[[ldb:.+]] = select i1 %[[empty]], i8* %[[one]], i8* %[[rows]]
; CHECK:        call void @dgemm_64_(i8* %transa, i8* %transb, i8* %m_p, i8* %n_p, i8* %k_p, i8* %fpcast.constant.fp.1.0, i8* %A, i8* %lda_p, i8* %[[cacheB]], i8* %[[ldb]], i8* %fpcast.constant.fp.0.0, i8* %{{.+}}, i8* %{{.+}}, i64 1, i64 1)
