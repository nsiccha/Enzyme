;RUN: %opt < %s %newLoadEnzyme -passes="enzyme" -S -enzyme-detect-readthrow=0 | FileCheck %s

; A failed factorization can leave a zero or NaN pivot. A program that discards
; such a factor gives it a zero adjoint, and the recurrence of the reverse pass
; would turn it into NaN. The recurrence is skipped when every stored entry of
; the adjoint is zero and the factor has a pivot that is not positive or an
; entry that is not finite. A nonzero adjoint, or a usable factor, reaches it.

declare void @dpotrf_64_(i8* nocapture readonly, i64* nocapture readonly, i8* nocapture, i64* nocapture readonly, i8* nocapture, i64)

define void @f(i8* %A, i64* %n, i64* %lda) {
entry:
  %info = alloca i64, align 1
  %info_p = bitcast i64* %info to i8*
  %uplo = alloca i8, align 1
  store i8 76, i8* %uplo, align 1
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
; CHECK: br i1 %{{.+}}, label %[[EXIT:__enzyme_potrf_rev_.*[.]exit]], label %work.i
; CHECK: run.i:
; CHECK: seed.i.body.i:
; CHECK: %[[SEED:.+]] = load double, double*
; CHECK-NEXT: %[[NONZERO:.+]] = fcmp une double %[[SEED]], 0.000000e+00
; CHECK-NEXT: br i1 %[[NONZERO]], label %run.i, label %seed.zero.i
; CHECK: factor.i.body.i:
; CHECK: %[[ENTRY:.+]] = load double, double*
; CHECK-NEXT: %[[ABS:.+]] = call double @llvm.fabs.f64(double %[[ENTRY]])
; CHECK-NEXT: %[[FINITE:.+]] = fcmp olt double %[[ABS]], 0x7FF0000000000000
; CHECK-NEXT: %[[OFFDIAG:.+]] = icmp ne i64
; CHECK-NEXT: %[[POSITIVE:.+]] = fcmp ogt double %[[ENTRY]], 0.000000e+00
; CHECK-NEXT: %[[PIVOT:.+]] = or i1 %[[OFFDIAG]], %[[POSITIVE]]
; CHECK-NEXT: %[[USABLE:.+]] = and i1 %[[FINITE]], %[[PIVOT]]
; CHECK-NEXT: br i1 %[[USABLE]], label %factor.usable.i, label %[[EXIT]]
