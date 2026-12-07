;RUN: %opt < %s %newLoadEnzyme -passes="enzyme" -S -enzyme-detect-readthrow=0 | FileCheck %s

; gemv returns at once when m or n is 0, so y keeps its value even when it is
; not empty and beta does not scale it. The reverse rule then leaves dy as it
; is and adds nothing to dalpha or dbeta: the calls that compute them work on
; length 0 when m or n is 0, else on the length of y.

declare void @dgemv_64_(i8* nocapture readonly, i64* nocapture readonly, i64* nocapture readonly, double* nocapture readonly, i8* nocapture readonly, i64* nocapture readonly, i8* nocapture readonly, i64* nocapture readonly, double* nocapture readonly, i8* nocapture, i64* nocapture readonly, i64)

define void @f(i8* %A, i8* %x, i8* %y, double* %alpha, double* %beta, i64* %m, i64* %n, i64* %lda, i64* %inc) {
entry:
  %trans = alloca i8, align 1
  store i8 78, i8* %trans, align 1
  call void @dgemv_64_(i8* %trans, i64* %m, i64* %n, double* %alpha, i8* %A, i64* %lda, i8* %x, i64* %inc, double* %beta, i8* %y, i64* %inc, i64 1)
  ret void
}

declare dso_local void @__enzyme_autodiff(...)

define void @active(i8* %A, i8* %dA, i8* %x, i8* %dx, i8* %y, i8* %dy, double* %alpha, double* %dalpha, double* %beta, double* %dbeta, i64* %m, i64* %n, i64* %lda, i64* %inc) {
entry:
  call void (...) @__enzyme_autodiff(void (i8*, i8*, i8*, double*, double*, i64*, i64*, i64*, i64*)* @f, metadata !"enzyme_dup", i8* %A, i8* %dA, metadata !"enzyme_dup", i8* %x, i8* %dx, metadata !"enzyme_dup", i8* %y, i8* %dy, metadata !"enzyme_dup", double* %alpha, double* %dalpha, metadata !"enzyme_dup", double* %beta, double* %dbeta, metadata !"enzyme_const", i64* %m, metadata !"enzyme_const", i64* %n, metadata !"enzyme_const", i64* %lda, metadata !"enzyme_const", i64* %inc)
  ret void
}

; CHECK: define internal void @diffef(
; dalpha += dot(dy, A x): length 0 if m == 0, else 0 if n == 0, else the length of y
; CHECK:        %[[em0:.+]] = icmp eq i64 %{{.+}}, 0
; CHECK-NEXT:   store i1 %[[em0]], i1* %[[zm0:.+]], align 1
; CHECK-NEXT:   store i64 0, i64* %[[c0m0:.+]], align 4
; CHECK-NEXT:   %[[n0:.+]] = load i64, i64* %n
; CHECK-NEXT:   %[[en0:.+]] = icmp eq i64 %[[n0]], 0
; CHECK-NEXT:   store i1 %[[en0]], i1* %[[zn0:.+]], align 1
; CHECK-NEXT:   store i64 0, i64* %[[c0n0:.+]], align 4
; CHECK:        %[[y0:.+]] = select i1 %{{.+}}, i64* %m, i64* %n
; CHECK-NEXT:   %[[bn0:.+]] = load i1, i1* %[[zn0]]
; CHECK-NEXT:   %[[k0:.+]] = select i1 %[[bn0]], i64* %[[c0n0]], i64* %[[y0]]
; CHECK-NEXT:   %[[bm0:.+]] = load i1, i1* %[[zm0]]
; CHECK-NEXT:   %[[l0:.+]] = select i1 %[[bm0]], i64* %[[c0m0]], i64* %[[k0]]
; CHECK:        call fast double @ddot_64_(i64* %[[l0]], i8* %"y'", i64* %inc, i8* %{{.+}}, i64* %{{.+}})
; dbeta += dot(dy, y): length 0 if m == 0, else 0 if n == 0, else the length of y
; CHECK:        %[[em1:.+]] = icmp eq i64 %{{.+}}, 0
; CHECK-NEXT:   store i1 %[[em1]], i1* %[[zm1:.+]], align 1
; CHECK-NEXT:   store i64 0, i64* %[[c0m1:.+]], align 4
; CHECK-NEXT:   %[[n1:.+]] = load i64, i64* %n
; CHECK-NEXT:   %[[en1:.+]] = icmp eq i64 %[[n1]], 0
; CHECK-NEXT:   store i1 %[[en1]], i1* %[[zn1:.+]], align 1
; CHECK-NEXT:   store i64 0, i64* %[[c0n1:.+]], align 4
; CHECK:        %[[y1:.+]] = select i1 %{{.+}}, i64* %m, i64* %n
; CHECK-NEXT:   %[[bn1:.+]] = load i1, i1* %[[zn1]]
; CHECK-NEXT:   %[[k1:.+]] = select i1 %[[bn1]], i64* %[[c0n1]], i64* %[[y1]]
; CHECK-NEXT:   %[[bm1:.+]] = load i1, i1* %[[zm1]]
; CHECK-NEXT:   %[[l1:.+]] = select i1 %[[bm1]], i64* %[[c0m1]], i64* %[[k1]]
; CHECK:        call fast double @ddot_64_(i64* %[[l1]], i8* %"y'", i64* %inc, i8* %{{.+}}, i64* %{{.+}})
; dy *= beta: length 0 if m == 0, else 0 if n == 0, else the length of y
; CHECK:        %[[em2:.+]] = icmp eq i64 %{{.+}}, 0
; CHECK-NEXT:   store i1 %[[em2]], i1* %[[zm2:.+]], align 1
; CHECK-NEXT:   store i64 0, i64* %[[c0m2:.+]], align 4
; CHECK-NEXT:   %[[n2:.+]] = load i64, i64* %n
; CHECK-NEXT:   %[[en2:.+]] = icmp eq i64 %[[n2]], 0
; CHECK-NEXT:   store i1 %[[en2]], i1* %[[zn2:.+]], align 1
; CHECK-NEXT:   store i64 0, i64* %[[c0n2:.+]], align 4
; CHECK:        %[[y2:.+]] = select i1 %{{.+}}, i64* %m, i64* %n
; CHECK-NEXT:   %[[bn2:.+]] = load i1, i1* %[[zn2]]
; CHECK-NEXT:   %[[k2:.+]] = select i1 %[[bn2]], i64* %[[c0n2]], i64* %[[y2]]
; CHECK-NEXT:   %[[bm2:.+]] = load i1, i1* %[[zm2]]
; CHECK-NEXT:   %[[l2:.+]] = select i1 %[[bm2]], i64* %[[c0m2]], i64* %[[k2]]
; CHECK:        %[[len2:.+]] = load i64, i64* %[[l2]]
; CHECK:        %{{.+}} = icmp sle i64 %[[len2]], 0
