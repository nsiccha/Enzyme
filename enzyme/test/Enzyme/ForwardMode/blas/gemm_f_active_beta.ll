;RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -enzyme -S -enzyme-detect-readthrow=0 -enzyme-runtime-error | FileCheck %s; fi
;RUN: %opt < %s %newLoadEnzyme -passes="enzyme" -S -enzyme-detect-readthrow=0 -enzyme-runtime-error | FileCheck %s

; Compute dC = beta * dC + dbeta * C before overwriting C. Check the
; complete AXPY argument list, including both increments, and the paths
; for beta zero and one. A short call used to crash the attributor.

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
  store i64 4, i64* %n, align 16
  store i64 8, i64* %k, align 16
  store i64 4, i64* %lda, align 16
  store i64 8, i64* %ldb, align 16
  store i64 4, i64* %ldc, align 16
  call void @dgemm_64_(i8* %transa, i8* %transb, i8* %m_p, i8* %n_p, i8* %k_p, i8* %alpha, i8* %A, i8* %lda_p, i8* %B, i8* %ldb_p, i8* %beta, i8* %C, i8* %ldc_p, i64 1, i64 1)
  ret void
}

declare void @__enzyme_fwddiff(...)

define void @active(i8* %C, i8* %dC, i8* %A, i8* %B, i8* %alpha, i8* %beta, i8* %dbeta) {
entry:
  call void (...) @__enzyme_fwddiff(void (i8*,i8*,i8*,i8*,i8*)* @f, metadata !"enzyme_dup", i8* %C, i8* %dC, metadata !"enzyme_const", i8* %A, metadata !"enzyme_const", i8* %B, metadata !"enzyme_const", i8* %alpha, metadata !"enzyme_dup", i8* %beta, i8* %dbeta)
  ret void
}

; CHECK-LABEL: define internal void @fwddiffef(i8* noalias %C, i8* %"C'",
; CHECK-NOT: @puts(
; CHECK: %[[SRC:.+]] = bitcast i8* %beta to double*
; CHECK-NEXT: %[[B:.+]] = load double, double* %[[SRC]]
; CHECK-NEXT: %[[ISZERO:.+]] = fcmp oeq double %[[B]], 0.000000e+00
; CHECK-NEXT: br i1 %[[ISZERO]], label %beta.zero.i, label %beta.nonzero.i
; CHECK: beta.zero.i:
; CHECK: zero.clear.i:
; CHECK-NEXT: %[[BYTES:.+]] = mul i64 %eff.inner.y.i, 8
; CHECK: zero.i:
; CHECK: %[[IDX:.+]] = mul i64 %zero.j.i,
; CHECK-NEXT: %[[BASE:.+]] = bitcast i8* %"C'" to double*
; CHECK-NEXT: %[[COL:.+]] = getelementptr double, double* %[[BASE]], i64 %[[IDX]]
; CHECK-NEXT: %[[DST:.+]] = bitcast double* %[[COL]] to i8*
; CHECK-NEXT: call void @llvm.memset.p0i8.i64(i8* %[[DST]], i8 0, i64 %[[BYTES]], i1 false)
; CHECK: zero.add.i:
; CHECK: call void @daxpy_64_({{.*}}i8* %"beta'",
; CHECK: one.loop.i:
; CHECK: call void @daxpy_64_({{.*}}i8* %"beta'",
; CHECK: loop.i:
; CHECK: %[[DC:.+]] = bitcast i8* %"C'" to double*
; CHECK-NEXT: %[[DCP:.+]] = getelementptr double, double* %[[DC]],
; CHECK-NEXT: %[[Y:.+]] = bitcast double* %[[DCP]] to i8*
; CHECK-NEXT: call void @dscal_64_(i8* %[[N:.+]], i8* %beta, i8* %[[Y]], i8* %[[INC:.+]])
; CHECK: %[[C:.+]] = bitcast i8* %C to double*
; CHECK-NEXT: %[[CP:.+]] = getelementptr double, double* %[[C]],
; CHECK-NEXT: %[[X:.+]] = bitcast double* %[[CP]] to i8*
; CHECK-NEXT: call void @daxpy_64_(i8* %[[N]], i8* %"beta'", i8* %[[X]], i8* %[[INC]], i8* %[[Y]], i8* %[[INC]])
; CHECK-NOT: @puts(
; CHECK: call void @dgemm_64_({{.*}}i8* %beta, i8* %C, i8* %ldc_p,
; CHECK-NEXT: ret void
