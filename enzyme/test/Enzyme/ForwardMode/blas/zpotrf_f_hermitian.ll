;RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -enzyme -enzyme-lapack-copy=1 -enzyme-detect-readthrow=0 -S | FileCheck %s; fi
;RUN: %opt < %s %newLoadEnzyme -passes="enzyme" -enzyme-lapack-copy=1 -enzyme-detect-readthrow=0 -S | FileCheck %s

; The blocked complex Cholesky tangent has a real diagonal. Its diagonal
; update halves the real part and clears the imaginary part. Both panel
; orientations require the conjugate transpose ('C' = 67) and a Hermitian
; trailing update with real-valued complex constants.

declare void @zpotrf_64_(i8* nocapture readonly, i64* nocapture readonly, i8* nocapture, i64* nocapture readonly, i8* nocapture, i64)

define void @f(i8* %A) {
entry:
  %info = alloca i64, align 1
  %info_p = bitcast i64* %info to i8*
  %uplo = alloca i8, align 1
  %n = alloca i64, align 16
  %lda = alloca i64, align 16
  store i8 76, i8* %uplo, align 1
  store i64 4, i64* %n, align 16
  store i64 4, i64* %lda, align 16
  call void @zpotrf_64_(i8* %uplo, i64* %n, i8* %A, i64* %lda, i8* %info_p, i64 1)
  ret void
}

declare void @__enzyme_fwddiff(...)

define void @active(i8* %A, i8* %dA) {
entry:
  call void (...) @__enzyme_fwddiff(void (i8*)* @f, metadata !"enzyme_dup", i8* %A, i8* %dA)
  ret void
}

; CHECK-LABEL: define internal void @fwddiffef(i8* %A, i8* %"A'")
; CHECK: call void @zpotrf_64_(i8* %uplo, i64* %n, i8* %A, i64* %lda, i8* %info_p, i64 1)
; CHECK: store i8 67, i8* %byref.trans.C.i
; CHECK: store <2 x double> <double 1.000000e+00, double 0.000000e+00>, <2 x double>* %byref.fp.one.i
; CHECK: store <2 x double> <double -1.000000e+00, double 0.000000e+00>, <2 x double>* %byref.fp.negone.i
; CHECK: %[[SHADOW:.+]] = bitcast i8* %"A'" to <2 x double>*
; CHECK-NEXT: %[[ELEM:.+]] = getelementptr <2 x double>, <2 x double>* %[[SHADOW]],
; CHECK: %[[TANGENT:.+]] = load <2 x double>, <2 x double>* %[[ELEM]], align 8
; CHECK: %[[RE:.+]] = extractelement <2 x double> %[[TANGENT]], i64 0
; CHECK-NEXT: %[[HALF:.+]] = fmul double 5.000000e-01, %inv.lpp.i
; CHECK-NEXT: %[[D:.+]] = fmul double %[[RE]], %[[HALF]]
; CHECK-NEXT: %[[R:.+]] = insertelement <2 x double> {{undef|poison}}, double %[[D]], i64 0
; CHECK-NEXT: %[[DIAG:.+]] = insertelement <2 x double> %[[R]], double 0.000000e+00, i64 1
; CHECK: store <2 x double> %[[DIAG]], <2 x double>* %[[ELEM]],
; CHECK: call void @zgemm_64_(i8* %byref.trans.N.i, i8* %byref.trans.C.i,
; CHECK: call void @ztrsm_64_(i8* %byref.side.R.i, i8* %uplo, i8* %byref.trans.C.i,
; CHECK: call void @zher2k_64_(i8* %uplo, i8* %byref.trans.N.i,
; CHECK: call void @zgemm_64_(i8* %byref.trans.C.i, i8* %byref.trans.N.i,
; CHECK: call void @ztrsm_64_(i8* %byref.side.L.i, i8* %uplo, i8* %byref.trans.C.i,
; CHECK: call void @zher2k_64_(i8* %uplo, i8* %byref.trans.C.i,
