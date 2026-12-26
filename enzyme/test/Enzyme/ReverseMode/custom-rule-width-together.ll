; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify" -S | %lli | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/i32 0) ; SHADOW/i32 %k)/" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=FIRST; fi

; A rule registered from C for one shadow that returns a new object is called
; once per shadow (enzyme_width). It fills the original and then the shadow by
; the same function. The two loops run under the same condition, so that the
; branches before them get merged. The numbers are the same nevertheless. If the
; shadow's starts from something else, the number can say where in an array of
; the program the memory for the shadow is.

@__enzyme_register_gradient_mk = global [3 x ptr] [ptr @mk, ptr @mk_aug, ptr @mk_rev]

@numbers = internal global [3 x i32] [i32 3, i32 4, i32 5]
@text = private constant [10 x i8] c"%g %g %g\0A\00"

declare noalias ptr @malloc(i64)
declare noalias ptr @calloc(i64, i64)
declare void @free(ptr)
declare i32 @printf(ptr, ...)
declare void @__enzyme_autodiff(...)

; The program has { int length, int k, the list }. The object is
; { int length, int sum, x^2 }.
define internal ptr @mk(ptr noalias %c, ptr %x) noinline {
entry:
  %p = call noalias ptr @calloc(i64 16, i64 1)
  %v = load double, ptr %x
  %r = fmul double %v, %v
  %pr = getelementptr inbounds i8, ptr %p, i64 8
  store double %r, ptr %pr
  ret ptr %p
}

; Add up the list in the object, from %first on.
define internal void @fill(ptr %o, ptr %c, i32 %first) {
entry:
  %n = load i32, ptr %c, !tbaa !4
  store i32 %n, ptr %o, !tbaa !4
  %sum = getelementptr inbounds i8, ptr %o, i64 4
  store i32 %first, ptr %sum, !tbaa !4
  %clist = getelementptr inbounds i8, ptr %c, i64 8
  %list = load ptr, ptr %clist, !tbaa !6
  %some = icmp sgt i32 %n, 0
  br i1 %some, label %loop, label %done
loop:
  %i = phi i32 [ 0, %entry ], [ %next, %loop ]
  %li = getelementptr inbounds i32, ptr %list, i32 %i
  %e = load i32, ptr %li, !tbaa !4
  %w = load i32, ptr %sum, !tbaa !4
  %z = add i32 %w, %e
  store i32 %z, ptr %sum, !tbaa !4
  %next = add nuw i32 %i, 1
  %more = icmp slt i32 %next, %n
  br i1 %more, label %loop, label %done
done:
  ret void
}

define internal { ptr, ptr, ptr } @mk_aug(ptr noalias %c, ptr noalias %dc, ptr %x, ptr %dx) {
entry:
  %ck = getelementptr inbounds i8, ptr %c, i64 4
  %k = load i32, ptr %ck, !tbaa !4
  %p = call noalias ptr @malloc(i64 16)
  %d = call noalias ptr @malloc(i64 16)
  call void @fill(ptr %p, ptr %c, i32 0)
  call void @fill(ptr %d, ptr %c, i32 0) ; SHADOW
  %v = load double, ptr %x
  %r = fmul double %v, %v
  %pr = getelementptr inbounds i8, ptr %p, i64 8
  store double %r, ptr %pr, !tbaa !0
  %dr = getelementptr inbounds i8, ptr %d, i64 8
  store double 0.000000e+00, ptr %dr, !tbaa !0
  %r0 = insertvalue { ptr, ptr, ptr } undef, ptr %d, 0
  %r1 = insertvalue { ptr, ptr, ptr } %r0, ptr %p, 1
  %r2 = insertvalue { ptr, ptr, ptr } %r1, ptr %d, 2
  ret { ptr, ptr, ptr } %r2
}

define internal void @mk_rev(ptr noalias %c, ptr noalias %dc, ptr %x, ptr %dx, ptr %d) {
entry:
  %dr = getelementptr inbounds i8, ptr %d, i64 8
  %g = load double, ptr %dr
  %v = load double, ptr %x
  %v2 = fmul double %v, 2.000000e+00
  %add = fmul double %g, %v2
  %old = load double, ptr %dx
  %new = fadd double %old, %add
  store double %new, ptr %dx
  call void @free(ptr %d)
  ret void
}

; y = 3 x^2
define internal void @f(ptr %c, ptr %x, ptr %y) {
entry:
  %p = call ptr @mk(ptr %c, ptr %x)
  %pr = getelementptr inbounds i8, ptr %p, i64 8
  %v = load double, ptr %pr, !tbaa !0
  %r = fmul double %v, 3.000000e+00
  store double %r, ptr %y, !tbaa !0
  ret void
}

define i32 @main() {
entry:
  %c = alloca [2 x i64]
  %dc = alloca [2 x i64]
  %dc2 = alloca [2 x i64]
  %x = alloca double
  %dx = alloca double
  %dx2 = alloca double
  %y = alloca double
  %dy = alloca double
  %dy2 = alloca double
  store [2 x i64] zeroinitializer, ptr %dc
  store [2 x i64] zeroinitializer, ptr %dc2
  store i32 3, ptr %c
  %ck = getelementptr inbounds i8, ptr %c, i64 4
  store i32 1, ptr %ck
  %clist = getelementptr inbounds i8, ptr %c, i64 8
  store ptr @numbers, ptr %clist
  store double 2.000000e+00, ptr %x
  store double 0.000000e+00, ptr %dx
  store double 0.000000e+00, ptr %dx2
  store double 1.000000e+00, ptr %dy
  store double 1.000000e+01, ptr %dy2
  call void (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr %c, ptr %dc, ptr %dc2, metadata !"enzyme_dup", ptr %x, ptr %dx, ptr %dx2, metadata !"enzyme_dup", ptr %y, ptr %dy, ptr %dy2)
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

; FIRST: Enzyme: Cannot use the custom rule of mk for several shadows at once (enzyme_width).
; FIRST-NEXT: The augmented forward pass mk_aug copies into a shadow a number that the original does not get at the same place. If it says where the program has memory for the shadow, all shadows would share that.
