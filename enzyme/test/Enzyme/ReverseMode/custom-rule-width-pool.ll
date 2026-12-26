; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify" -S | %lli | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;SWAP;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=SWAP; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/\(pool, i32 %\)n$/\1k/" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=ELEMENT; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/store i32 0, ptr %dspot/store i64 0, ptr %dspot/" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=LENGTH; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;LEVEL;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=LEVEL; fi

; A rule registered from C for one shadow is called once per shadow
; (enzyme_width). The shadow gets an element of a pool, which the program
; chooses, with the same numbers as an object of the original, and copies of two
; objects of the program, one behind the other. Each other RUN line lets the
; shadow have a number of its own: in another member of the element, as it gets
; another element, as more of a table is cleared, or from another member of the
; second object.

@__enzyme_register_gradient_set = global [3 x ptr] [ptr @set, ptr @set_aug, ptr @set_rev]

@text = private constant [10 x i8] c"%g %g %g\0A\00"

declare noalias ptr @calloc(i64, i64)
declare noalias ptr @malloc(i64)
declare i32 @printf(ptr, ...)
declare void @__enzyme_autodiff(...)

; The program has { int n, int k }. The object is
; { double x^2, int number, int other, the next object, ptr element, ptr table }.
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
  %ck = getelementptr inbounds i8, ptr %c, i64 4
  %k = load i32, ptr %ck, !tbaa !4
  ; an object, and an element of a pool
  %one = call noalias ptr @calloc(i64 1, i64 24)
  %onumber = getelementptr inbounds i8, ptr %one, i64 8
  store i32 %n, ptr %onumber, !tbaa !4
  %oother = getelementptr inbounds i8, ptr %one, i64 12
  store i32 %k, ptr %oother, !tbaa !4
  %oat = getelementptr inbounds i8, ptr %o, i64 24
  store ptr %one, ptr %oat, !tbaa !6
  %pool = call noalias ptr @calloc(i64 8, i64 24)
  %number = getelementptr inbounds { double, i32, i32, ptr }, ptr %pool, i32 %n, i32 1
  %other = getelementptr inbounds { double, i32, i32, ptr }, ptr %pool, i32 %n, i32 2
  store i32 %n, ptr %number, !tbaa !4
  store i32 %k, ptr %other, !tbaa !4
;SWAP;  store i32 %k, ptr %number, !tbaa !4
;SWAP;  store i32 %n, ptr %other, !tbaa !4
  %element = getelementptr inbounds { double, i32, i32, ptr }, ptr %pool, i32 %n
  %dat = getelementptr inbounds i8, ptr %do, i64 24
  store ptr %element, ptr %dat, !tbaa !6
  ; a table for each, where one number is cleared
  %otable = call noalias ptr @malloc(i64 16)
  %dtable = call noalias ptr @malloc(i64 16)
  store i32 %n, ptr %otable, !tbaa !4
  store i32 %n, ptr %dtable, !tbaa !4
  %otable1 = getelementptr inbounds i8, ptr %otable, i64 4
  %dtable1 = getelementptr inbounds i8, ptr %dtable, i64 4
  store i32 %k, ptr %otable1, !tbaa !4
  store i32 %k, ptr %dtable1, !tbaa !4
  %which = and i32 %k, 1
  %ospot = getelementptr inbounds i32, ptr %otable, i32 %which
  %dspot = getelementptr inbounds i32, ptr %dtable, i32 %which
  store i32 0, ptr %ospot, !tbaa !4
  store i32 0, ptr %dspot, !tbaa !4
  %otableat = getelementptr inbounds i8, ptr %o, i64 32
  store ptr %otable, ptr %otableat, !tbaa !6
  %dtableat = getelementptr inbounds i8, ptr %do, i64 32
  store ptr %dtable, ptr %dtableat, !tbaa !6
  ; copies of the two objects behind it
  %onextat = getelementptr inbounds i8, ptr %o, i64 16
  %onext = load ptr, ptr %onextat, !tbaa !6
  %first = getelementptr inbounds i8, ptr %onext, i64 8
  %firstnumber = load i32, ptr %first, !tbaa !4
  %ofarat = getelementptr inbounds i8, ptr %onext, i64 16
  %ofar = load ptr, ptr %ofarat, !tbaa !6
  %second = getelementptr inbounds i8, ptr %ofar, i64 8
;LEVEL;  %third = getelementptr inbounds i8, ptr %ofar, i64 12
  %secondnumber = load i32, ptr %second, !tbaa !4
;LEVEL;  %thirdnumber = load i32, ptr %third, !tbaa !4
  %dnext = call noalias ptr @calloc(i64 1, i64 24)
  %dfirst = getelementptr inbounds i8, ptr %dnext, i64 8
  store i32 %firstnumber, ptr %dfirst, !tbaa !4
  %dfar = call noalias ptr @calloc(i64 1, i64 24)
  %dsecond = getelementptr inbounds i8, ptr %dfar, i64 8
  store i32 %secondnumber, ptr %dsecond, !tbaa !4
;LEVEL;  store i32 %thirdnumber, ptr %dsecond, !tbaa !4
  %dfarat = getelementptr inbounds i8, ptr %dnext, i64 16
  store ptr %dfar, ptr %dfarat, !tbaa !6
  %dnextat = getelementptr inbounds i8, ptr %do, i64 16
  store ptr %dnext, ptr %dnextat, !tbaa !6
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
  %o = call noalias ptr @calloc(i64 4, i64 24)
  %do = call noalias ptr @calloc(i64 4, i64 24)
  %do2 = call noalias ptr @calloc(i64 4, i64 24)
  store [2 x i32] [i32 3, i32 1], ptr %c
  store [2 x i32] zeroinitializer, ptr %dc
  %onext = getelementptr inbounds i8, ptr %o, i64 16
  %next = getelementptr inbounds i8, ptr %o, i64 72
  store ptr %next, ptr %onext
  %far = call noalias ptr @calloc(i64 1, i64 24)
  %nextnext = getelementptr inbounds i8, ptr %next, i64 16
  store ptr %far, ptr %nextnext
  %donext = getelementptr inbounds i8, ptr %do, i64 16
  %dnext = getelementptr inbounds i8, ptr %do, i64 72
  store ptr %dnext, ptr %donext
  %do2next = getelementptr inbounds i8, ptr %do2, i64 16
  %dnext2 = getelementptr inbounds i8, ptr %do2, i64 72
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

; SWAP: Enzyme: Cannot use the custom rule of set for several shadows at once (enzyme_width).
; SWAP: The augmented forward pass set_aug copies into a shadow a number that the original does not get at the same place. If it says where the program has memory for the shadow, all shadows would share that.

; ELEMENT: Enzyme: Cannot use the custom rule of set for several shadows at once (enzyme_width).
; ELEMENT: The augmented forward pass set_aug copies into a shadow a number that the original does not get at the same place. If it says where the program has memory for the shadow, all shadows would share that.

; LENGTH: Enzyme: Cannot use the custom rule of set for several shadows at once (enzyme_width).
; LENGTH: The augmented forward pass set_aug copies into a shadow a number that the original does not get at the same place. If it says where the program has memory for the shadow, all shadows would share that.

; LEVEL: Enzyme: Cannot use the custom rule of set for several shadows at once (enzyme_width).
; LEVEL: The augmented forward pass set_aug copies into a shadow a number that the original does not get at the same place. If it says where the program has memory for the shadow, all shadows would share that.
