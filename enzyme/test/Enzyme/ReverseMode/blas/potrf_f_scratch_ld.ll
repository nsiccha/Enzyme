;RUN: %opt < %s %newLoadEnzyme -passes="enzyme" -S -enzyme-detect-readthrow=0 | FileCheck %s

; The reverse rule of potrf works on an n x n scratch matrix of its own. BLAS
; refuses a leading dimension below 1 even for an empty matrix, so every call
; on the scratch matrix passes max(1, n) as its leading dimension, not n.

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

; CHECK: define internal void @diffef(i8* %A, i8* %"A'", i64* %n, i64* %lda)
; CHECK: invertentry:
; CHECK-NEXT:   store i64 1, i64* %byref.int.one

; CHECK:        %[[e0:.+]] = icmp slt i64 %{{.+}}, 1
; CHECK-NEXT:   %[[ld0:.+]] = select i1 %[[e0]], i64* %byref.int.one, i64* %n
; CHECK-NEXT:   call void @dlacpy_64_(i8* %uplo, i64* %n, i64* %n, i8* %"A'", i64* %lda, i8* %[[tri:.+]], i64* %[[ld0]], i64 1)

; CHECK:        %[[e1:.+]] = icmp slt i64 %{{.+}}, 1
; CHECK-NEXT:   %[[ld1:.+]] = select i1 %[[e1]], i64* %byref.int.one, i64* %n
; CHECK-NEXT:   call void @dtrmm_64_({{.*}}, i8* %A, i64* %lda, i8* %[[tri]], i64* %[[ld1]], i64 1, i64 1, i64 1, i64 1)

; CHECK:        %[[e2:.+]] = icmp slt i64 %{{.+}}, 1
; CHECK-NEXT:   %[[ld2:.+]] = select i1 %[[e2]], i64* %byref.int.one, i64* %n
; CHECK-NEXT:   call void @dlascl_64_({{.*}}, i64* %n, i64* %n, i8* %[[tri]], i64* %[[ld2]], i64* %{{.*}}, i64 1)

; CHECK:        %[[e3:.+]] = icmp slt i64 %{{.+}}, 1
; CHECK-NEXT:   %[[ld3:.+]] = select i1 %[[e3]], i64* %byref.int.one, i64* %n
; CHECK-NEXT:   call void @dtrsm_64_({{.*}}, i8* %A, i64* %lda, i8* %[[tri]], i64* %[[ld3]], i64 1, i64 1, i64 1, i64 1)

; CHECK:        %[[e4:.+]] = icmp slt i64 %{{.+}}, 1
; CHECK-NEXT:   %[[ld4:.+]] = select i1 %[[e4]], i64* %byref.int.one, i64* %n
; CHECK-NEXT:   call void @dtrsm_64_({{.*}}, i8* %A, i64* %lda, i8* %[[tri]], i64* %[[ld4]], i64 1, i64 1, i64 1, i64 1)

; CHECK: invertentry_end:
; CHECK:        %[[e5:.+]] = icmp slt i64 %{{.+}}, 1
; CHECK-NEXT:   %[[ld5:.+]] = select i1 %[[e5]], i64* %byref.int.one, i64* %n
; CHECK-NEXT:   call void @dlacpy_64_(i8* %uplo, i64* %n, i64* %n, i8* %[[tri]], i64* %[[ld5]], i8* %"A'", i64* %lda, i64 1)
