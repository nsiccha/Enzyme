; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify" -S | %lli | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/i32 %k, ptr %dfar/i32 %n, ptr %dfar/" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=FURTHER; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;ZERO;//; /; LAST/d" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=ZERO; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;EITHER;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=EITHER; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;EITHER;//; s/^;SEVERAL;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=SEVERAL; fi

; A rule registered from C for one shadow is called once per shadow
; (enzyme_width). It sets a number in an object of the program and in one that
; the object leads to, and the same in their shadows, but only in some calls,
; and not if the shadow is the original, which says that it is constant. Each
; other RUN line lets the shadow have another number in some calls. Then that can
; say where in an array of the program the memory for the shadow is: further on
; in the shadow, as a zero, or in one of two new objects, also if the original
; gets one of several.

@__enzyme_register_gradient_set = global [3 x ptr] [ptr @set, ptr @set_aug, ptr @set_rev]

@text = private constant [10 x i8] c"%g %g %g\0A\00"

declare noalias ptr @calloc(i64, i64)
declare i32 @printf(ptr, ...)
declare void @__enzyme_autodiff(...)

; The program has { int n, int k }. The object is
; { double x^2, int number, the next object }.
define internal void @set(ptr noalias %c, ptr noalias %x, ptr noalias %o) noinline {
entry:
  %v = load double, ptr %x, !tbaa !0
  %r = fmul double %v, %v
  store double %r, ptr %o, !tbaa !0
  ret void
}

define internal ptr @set_aug(ptr noalias %c, ptr noalias %dc, ptr noalias %x, ptr noalias %dx, ptr noalias %o, ptr noalias %do) {
entry:
  %v = load double, ptr %x, !tbaa !0
  %r = fmul double %v, %v
  store double %r, ptr %o, !tbaa !0
  %n = load i32, ptr %c, !tbaa !4
  %none = icmp eq i32 %n, 0
  br i1 %none, label %done, label %some
some:
  %ck = getelementptr inbounds i8, ptr %c, i64 4
  %k = load i32, ptr %ck, !tbaa !4
  %number = getelementptr inbounds i8, ptr %o, i64 8
  store i32 %k, ptr %number, !tbaa !4
  %onext = getelementptr inbounds i8, ptr %o, i64 16
  %next = load ptr, ptr %onext, !tbaa !6
  %far = getelementptr inbounds i8, ptr %next, i64 8
  store i32 %k, ptr %far, !tbaa !4
  %active = icmp ne ptr %do, %o
  br i1 %active, label %shadow, label %done
shadow:
  %dnumber = getelementptr inbounds i8, ptr %do, i64 8
  store i32 %k, ptr %dnumber, !tbaa !4
  %donext = getelementptr inbounds i8, ptr %do, i64 16
  %dnext = load ptr, ptr %donext, !tbaa !6
  %dfar = getelementptr inbounds i8, ptr %dnext, i64 8
  store i32 %k, ptr %dfar, !tbaa !4
  %rare = icmp eq i32 %n, 7
;SEVERAL;  %p = call noalias ptr @calloc(i64 1, i64 24)
;SEVERAL;  %q = call noalias ptr @calloc(i64 1, i64 24)
;SEVERAL;  %pq = select i1 %rare, ptr %p, ptr %q
;SEVERAL;  store ptr %pq, ptr %onext, !tbaa !6
;EITHER;  %a = call noalias ptr @calloc(i64 1, i64 24)
;EITHER;  %b = call noalias ptr @calloc(i64 1, i64 24)
;EITHER;  %bnumber = getelementptr inbounds i8, ptr %b, i64 8
;EITHER;  store i32 3, ptr %bnumber, !tbaa !4
;EITHER;  %ab = select i1 %rare, ptr %a, ptr %b
;EITHER;  store ptr %ab, ptr %donext, !tbaa !6
  br label %done ; LAST
;ZERO;  br i1 %rare, label %clear, label %done
;ZERO;clear:
;ZERO;  store i32 0, ptr %dnumber, !tbaa !4
;ZERO;  br label %done
done:
  ret ptr null
}

define internal void @set_rev(ptr noalias %c, ptr noalias %dc, ptr noalias %x, ptr noalias %dx, ptr noalias %o, ptr noalias %do, ptr %tape) {
entry:
  %v = load double, ptr %x, !tbaa !0
  %d = load double, ptr %do, !tbaa !0
  %vd = fmul double %v, %d
  %two = fmul double %vd, 2.000000e+00
  %old = load double, ptr %dx, !tbaa !0
  %new = fadd double %old, %two
  store double %new, ptr %dx, !tbaa !0
  store double 0.000000e+00, ptr %do, !tbaa !0
  ret void
}

define void @f(ptr noalias %c, ptr noalias %x, ptr noalias %y, ptr noalias %o) {
entry:
  call void @set(ptr %c, ptr %x, ptr %o)
  %v = load double, ptr %o, !tbaa !0
  %r = fmul double %v, 3.000000e+00
  store double %r, ptr %y, !tbaa !0
  ret void
}

define i32 @main() {
entry:
  %c = alloca [2 x i32]
  %dc = alloca [2 x i32]
  %x = alloca double
  %dx = alloca double
  %dx2 = alloca double
  %y = alloca double
  %dy = alloca double
  %dy2 = alloca double
  %o = call noalias ptr @calloc(i64 2, i64 24)
  %do = call noalias ptr @calloc(i64 2, i64 24)
  %do2 = call noalias ptr @calloc(i64 2, i64 24)
  store [2 x i32] [i32 3, i32 1], ptr %c
  store [2 x i32] zeroinitializer, ptr %dc
  %onext = getelementptr inbounds i8, ptr %o, i64 16
  %next = getelementptr inbounds i8, ptr %o, i64 24
  store ptr %next, ptr %onext
  %donext = getelementptr inbounds i8, ptr %do, i64 16
  %dnext = getelementptr inbounds i8, ptr %do, i64 24
  store ptr %dnext, ptr %donext
  %do2next = getelementptr inbounds i8, ptr %do2, i64 16
  %dnext2 = getelementptr inbounds i8, ptr %do2, i64 24
  store ptr %dnext2, ptr %do2next
  store double 2.000000e+00, ptr %x
  store double 0.000000e+00, ptr %dx
  store double 0.000000e+00, ptr %dx2
  store double 1.000000e+00, ptr %dy
  store double 1.000000e+01, ptr %dy2
  call void (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr %c, ptr %dc, ptr %dc, metadata !"enzyme_dup", ptr %x, ptr %dx, ptr %dx2, metadata !"enzyme_dup", ptr %y, ptr %dy, ptr %dy2, metadata !"enzyme_dup", ptr %o, ptr %do, ptr %do2)
  %y0 = load double, ptr %y
  %g = load double, ptr %dx
  %g2 = load double, ptr %dx2
  %n = call i32 (ptr, ...) @printf(ptr @text, double %y0, double %g, double %g2)
  ret i32 0
}

!0 = !{!1, !1, i64 0}
!1 = !{!"double", !2, i64 0}
!2 = !{!"omnipotent char", !3, i64 0}
!3 = !{!"C"}
!4 = !{!5, !5, i64 0}
!5 = !{!"int", !2, i64 0}
!6 = !{!7, !7, i64 0}
!7 = !{!"any pointer", !2, i64 0}

; CHECK: 12 12 120

; FURTHER: Enzyme: Cannot use the custom rule of set for several shadows at once (enzyme_width).
; FURTHER-NEXT: The augmented forward pass set_aug copies into a shadow a number that the original does not get at the same place. If it says where the program has memory for the shadow, all shadows would share that.

; ZERO: Enzyme: Cannot use the custom rule of set for several shadows at once (enzyme_width).
; ZERO-NEXT: The augmented forward pass set_aug copies into a shadow a number that the original does not get at the same place. If it says where the program has memory for the shadow, all shadows would share that.

; EITHER: Enzyme: Cannot use the custom rule of set for several shadows at once (enzyme_width).
; EITHER-NEXT: The augmented forward pass set_aug copies into a shadow a number that the original does not get at the same place. If it says where the program has memory for the shadow, all shadows would share that.

; SEVERAL: Enzyme: Cannot use the custom rule of set for several shadows at once (enzyme_width).
; SEVERAL: The augmented forward pass set_aug copies into a shadow a number that the original does not get at the same place. If it says where the program has memory for the shadow, all shadows would share that.
