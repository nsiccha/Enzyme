; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg),function(loop-vectorize<no-interleave-forced-only;no-vectorize-forced-only>)" -force-vector-width=2 -force-vector-interleave=1 -S | FileCheck %s --check-prefix=VEC; fi

; The augmented pass returns the tape, so its address leaves the function and
; alias analysis alone cannot tell it from the arrays that the loop loads. The
; accesses to the tape are in a scope of their own, and the accesses to primal
; and shadow memory are declared disjoint from it. Address spaces that cannot be
; compared, like those of Julia's arrays, would otherwise rule out the runtime
; checks that loop vectorization falls back on.

target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128-ni:10:11:12:13"

define void @square(ptr addrspace(11) noalias %xr, i64 %n) {
entry:
  %x = load ptr addrspace(13), ptr addrspace(11) %xr, align 8, !tbaa !6
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %xp = getelementptr inbounds double, ptr addrspace(13) %x, i64 %i
  %xv = load double, ptr addrspace(13) %xp, align 8, !tbaa !0
  %a = fsub double 1.000000e+00, %xv
  %sq = fmul double %a, %a
  store double %sq, ptr addrspace(13) %xp, align 8, !tbaa !0
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

define ptr @aug(ptr addrspace(11) %x, ptr addrspace(11) %dx, i64 %n) {
  %t = call ptr (...) @__enzyme_augmentfwd(ptr @square, ptr addrspace(11) %x, ptr addrspace(11) %dx, i64 %n)
  ret ptr %t
}

define void @rev(ptr addrspace(11) %x, ptr addrspace(11) %dx, i64 %n, ptr %tape) {
  call void (...) @__enzyme_reverse(ptr @square, ptr addrspace(11) %x, ptr addrspace(11) %dx, i64 %n, ptr %tape)
  ret void
}

declare ptr @__enzyme_augmentfwd(...)
declare void @__enzyme_reverse(...)

!0 = !{!1, !1, i64 0}
!1 = !{!"double", !2, i64 0}
!2 = !{!"omnipotent char", !3, i64 0}
!3 = !{!"Simple C++ TBAA"}
!6 = !{!7, !7, i64 0}
!7 = !{!"any pointer", !2, i64 0}

; CHECK: define internal ptr @augmented_square(
; CHECK:      loop:
; CHECK:        %xv = load double, ptr addrspace(13) %xp, align 8, !tbaa !{{[0-9]+}}, !alias.scope ![[PROGRAM:[0-9]+]], !noalias ![[NOTAPE:[0-9]+]]
; CHECK:        store double %sq, ptr addrspace(13) %xp, align 8, !tbaa !{{[0-9]+}}, !alias.scope ![[PROGRAM]], !noalias ![[NOTAPE]]
; CHECK:        store double %a, ptr %{{.+}}, align 8, !alias.scope ![[TAPE:[0-9]+]], !invariant.group

; CHECK: define internal void @diffesquare(
; CHECK:      invertloop:
; CHECK:        load double, ptr addrspace(13) %"xp'ipg_unwrap", align 8, !tbaa !{{[0-9]+}}, !alias.scope ![[SHADOW:[0-9]+]], !noalias ![[RNOTAPE:[0-9]+]]
; CHECK:        load double, ptr %{{.+}}, align 8, !alias.scope ![[RTAPE:[0-9]+]], !invariant.group
; CHECK:        store double %{{.+}}, ptr addrspace(13) %"xp'ipg_unwrap", align 8, !tbaa !{{[0-9]+}}, !alias.scope ![[SHADOW]], !noalias ![[RNOTAPE]]

; CHECK-DAG: ![[NOTAPE]] = !{!{{[0-9]+}}, ![[TSCOPE:[0-9]+]]}
; CHECK-DAG: ![[TSCOPE]] = distinct !{![[TSCOPE]], !{{[0-9]+}}, !"tape"}
; CHECK-DAG: ![[TAPE]] = !{![[TSCOPE]]}
; CHECK-DAG: ![[RNOTAPE]] = !{!{{[0-9]+}}, ![[RTSCOPE:[0-9]+]]}
; CHECK-DAG: ![[RTSCOPE]] = distinct !{![[RTSCOPE]], !{{[0-9]+}}, !"tape"}
; CHECK-DAG: ![[RTAPE]] = !{![[RTSCOPE]]}

; VEC: define internal ptr @augmented_square(
; VEC:        load <2 x double>, ptr addrspace(13)
; VEC:        store <2 x double> %{{.+}}, ptr %
; VEC: define internal void @diffesquare(
