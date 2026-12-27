; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s; fi

; A double that is loaded or stored in parts is loaded or stored at once, so
; its derivative is not lost.

target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"

define double @loads(ptr %x) {
entry:
  %hp = getelementptr inbounds i8, ptr %x, i64 4
  %l = load i32, ptr %x, align 8, !tbaa !0
  %h = load i32, ptr %hp, align 4, !tbaa !0
  %lz = zext i32 %l to i64
  %hz = zext i32 %h to i64
  %hs = shl nuw i64 %hz, 32
  %b = or i64 %hs, %lz
  %v = bitcast i64 %b to double
  %r = fmul double %v, %v
  ret double %r
}

define void @stores(ptr %x, ptr %y) {
entry:
  %v = load double, ptr %x, align 8
  %m = fmul double %v, %v
  %b = bitcast double %m to i64
  %l = trunc i64 %b to i32
  %s = lshr i64 %b, 32
  %h = trunc i64 %s to i32
  %hp = getelementptr inbounds i8, ptr %y, i64 4
  store i32 %h, ptr %hp, align 4
  store i32 %l, ptr %y, align 8
  ret void
}

define void @derivatives(ptr %x, ptr %dx, ptr %y, ptr %dy) {
entry:
  call void (...) @__enzyme_autodiff(ptr @loads, metadata !"enzyme_dup", ptr %x, ptr %dx)
  call void (...) @__enzyme_autodiff(ptr @stores, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %y, ptr %dy)
  ret void
}

declare void @__enzyme_autodiff(...)

!0 = !{!1, !1, i64 0}
!1 = !{!"int", !2, i64 0}
!2 = !{!"omnipotent char", !3, i64 0}
!3 = !{!"Simple C/C++ TBAA"}

; CHECK: define internal void @diffeloads(ptr {{.*}}%x, ptr {{.*}}%"x'", double %differeturn)
; CHECK-NOT: load i32
; CHECK:   %[[v:.+]] = load double, ptr %x, align 8
; CHECK:   %[[old:.+]] = load double, ptr %"x'", align 8
; CHECK-NEXT:   %[[new:.+]] = fadd {{.*}}double %[[old]],
; CHECK-NEXT:   store double %[[new]], ptr %"x'", align 8

; CHECK: define internal void @diffestores(ptr {{.*}}%x, ptr {{.*}}%"x'", ptr {{.*}}%y, ptr {{.*}}%"y'")
; CHECK-NOT: store i32
; CHECK:   store double %m, ptr %y, align 8
; CHECK:   %[[dy:.+]] = load double, ptr %"y'", align 8
; CHECK-NEXT:   store double 0.000000e+00, ptr %"y'", align 8
; CHECK:   %[[dx:.+]] = load double, ptr %"x'", align 8
; CHECK-NEXT:   %[[sum:.+]] = fadd {{.*}}double %[[dx]],
; CHECK-NEXT:   store double %[[sum]], ptr %"x'", align 8
