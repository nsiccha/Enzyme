; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -print-activity-analysis -activity-analysis-func=f -o /dev/null | FileCheck %s; fi
; RUN: %opt < %s %newLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=f -S | FileCheck %s

; A memset is an inactive instruction, but zeroing memory that comes from an
; active argument overwrites its adjoint, so the pointer to that memory is
; active. The memset is the only access to it, and the argument is noalias.

declare void @llvm.memset.p0i8.i64(i8* nocapture writeonly, i8, i64, i1)

define void @f(double** noalias nocapture readonly %arr, i64 %n) {
entry:
  %data = load double*, double** %arr, align 8, !tbaa !0
  %p = bitcast double* %data to i8*
  call void @llvm.memset.p0i8.i64(i8* %p, i8 0, i64 %n, i1 false)
  ret void
}

!0 = !{!1, !1, i64 0}
!1 = !{!"any pointer", !2, i64 0}
!2 = !{!"omnipotent char", !3, i64 0}
!3 = !{!"Simple C/C++ TBAA"}

; CHECK: double** %arr: icv:0
; CHECK-NEXT: i64 %n: icv:1
; CHECK-NEXT: entry
; CHECK-NEXT:   %data = load double*, double** %arr, align 8, !tbaa !0: icv:0 ici:1
; CHECK-NEXT:   %p = bitcast double* %data to i8*: icv:0 ici:1
; CHECK-NEXT:   call void @llvm.memset.p0i8.i64(i8* %p, i8 0, i64 %n, i1 false): icv:1 ici:1
; CHECK-NEXT:   ret void: icv:1 ici:1
