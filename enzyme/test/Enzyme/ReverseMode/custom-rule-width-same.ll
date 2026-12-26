; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify" -S -o %t.ll; fi
; RUN: if [ %llvmver -ge 15 ]; then %lli %t.ll | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;OTHER;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=OTHER; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;COMPUTED;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=COMPUTED; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;PAIR;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=PAIR; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;LIST;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=LIST; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;LENGTH;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=LENGTH; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;RUNS;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=RUNS; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;CHANGED;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=CHANGED; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;JOIN;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=JOIN; fi

; A rule registered from C for one shadow that returns a new object is called
; once per shadow (enzyme_width). The object and its shadow get the same integers
; and the same list from the program at the same places. Whether these are
; numbers or addresses is not known. Each RUN line from the third on gives the
; shadow something else, which can be an address that all shadows would share.

@__enzyme_register_gradient_mk = global [3 x ptr] [ptr @mk, ptr @mk_aug, ptr @mk_rev]

@numbers = internal global [2 x i64] [i64 3, i64 4]
@text = private constant [10 x i8] c"%g %g %g\0A\00"

declare noalias ptr @malloc(i64)
declare noalias ptr @calloc(i64, i64)
declare void @free(ptr)
declare i32 @printf(ptr, ...)
declare void @llvm.memcpy.p0.p0.i64(ptr nocapture writeonly, ptr nocapture readonly, i64, i1)
declare void @__enzyme_autodiff(...)

; The program has { int length, int m, char u, char w, a list, another list }.
; The object is { x^2, int length, char u, char w, the list, an integer }.
define internal ptr @mk(ptr noalias %c, ptr %x) noinline {
entry:
  %p = call noalias ptr @calloc(i64 32, i64 1)
  %v = load double, ptr %x
  %r = fmul double %v, %v
  store double %r, ptr %p
  ret ptr %p
}

define internal { ptr, ptr, ptr } @mk_aug(ptr noalias %c, ptr noalias %dc, ptr %x, ptr %dx) {
entry:
  %cu = getelementptr inbounds i8, ptr %c, i64 8
  %cw = getelementptr inbounds i8, ptr %c, i64 9
  %clist = getelementptr inbounds i8, ptr %c, i64 16
  %p = call noalias ptr @malloc(i64 32)
  %v = load double, ptr %x
  %r = fmul double %v, %v
  store double %r, ptr %p
  %n = load i32, ptr %c, !tbaa !4
  %pn = getelementptr inbounds i8, ptr %p, i64 8
  store i32 %n, ptr %pn, !tbaa !4
  %u = load i8, ptr %cu
  %pu = getelementptr inbounds i8, ptr %p, i64 12
  store i8 %u, ptr %pu
  %w = load i8, ptr %cw
  %pw = getelementptr inbounds i8, ptr %p, i64 13
  store i8 %w, ptr %pw
  %list = load ptr, ptr %clist
  %nl = zext i32 %n to i64
  %size = mul i64 %nl, 8
  %l = call noalias ptr @malloc(i64 %size)
  call void @llvm.memcpy.p0.p0.i64(ptr %l, ptr %list, i64 %size, i1 false)
  %pl = getelementptr inbounds i8, ptr %p, i64 16
  store ptr %l, ptr %pl
; Which element of the list of the original belongs to one of the shadow's is
; not known then.
;PAIR;  %skip = icmp eq i32 %n, 7
;PAIR;  br i1 %skip, label %second, label %both
;PAIR;second:
;PAIR;  %l8 = getelementptr inbounds i8, ptr %l, i64 8
;PAIR;  store ptr %l8, ptr %pl
;PAIR;  br label %both
;PAIR;both:
  %pk = getelementptr inbounds i8, ptr %p, i64 24
  store i64 0, ptr %pk

  %d = call noalias ptr @malloc(i64 32)
  store double 0.000000e+00, ptr %d
; The same, read again.
  %n2 = load i32, ptr %c, !tbaa !4
  %dn = getelementptr inbounds i8, ptr %d, i64 8
  store i32 %n2, ptr %dn, !tbaa !4
  %u2 = load i8, ptr %cu
  %du = getelementptr inbounds i8, ptr %d, i64 12
  store i8 %u2, ptr %du
  %w2 = load i8, ptr %cw
  %dw = getelementptr inbounds i8, ptr %d, i64 13
  store i8 %w2, ptr %dw
; It can say where in an array of the program the memory for the shadow is.
;OTHER;  %cm = getelementptr inbounds i8, ptr %c, i64 4
;OTHER;  %m = load i32, ptr %cm, !tbaa !4
;OTHER;  store i32 %m, ptr %dn, !tbaa !4
;COMPUTED;  %m = add i32 %n2, 3
;COMPUTED;  store i32 %m, ptr %dn, !tbaa !4
  %list2 = load ptr, ptr %clist
  %nl2 = zext i32 %n2 to i64
  %size2 = mul i64 %nl2, 8
  %l2 = call noalias ptr @malloc(i64 %size2)
; The rule can put an address there.
;CHANGED;  %kept = load i64, ptr %list
;CHANGED;  %vi = ptrtoint ptr %x to i64
;CHANGED;  store i64 %vi, ptr %list
  call void @llvm.memcpy.p0.p0.i64(ptr %l2, ptr %list2, i64 %size2, i1 false)
;CHANGED;  store i64 %kept, ptr %list
;LIST;  %cother = getelementptr inbounds i8, ptr %c, i64 24
;LIST;  %other = load ptr, ptr %cother
;LIST;  call void @llvm.memcpy.p0.p0.i64(ptr %l2, ptr %other, i64 %size2, i1 false)
; The original does not have all of these.
;LENGTH;  %cm = getelementptr inbounds i8, ptr %c, i64 4
;LENGTH;  %m = load i32, ptr %cm, !tbaa !4
;LENGTH;  %ml = zext i32 %m to i64
;LENGTH;  %size3 = mul i64 %ml, 8
;LENGTH;  call void @llvm.memcpy.p0.p0.i64(ptr %l2, ptr %list2, i64 %size3, i1 false)
  %dl = getelementptr inbounds i8, ptr %d, i64 16
  store ptr %l2, ptr %dl
  %dk = getelementptr inbounds i8, ptr %d, i64 24
  store i64 0, ptr %dk
; One instruction loads a value for the original and another for the shadow.
;RUNS;  br label %loop
;RUNS;loop:
;RUNS;  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
;RUNS;  %li = getelementptr inbounds i64, ptr %list, i64 %i
;RUNS;  %k = load i64, ptr %li
;RUNS;  %first = icmp eq i64 %i, 0
;RUNS;  %to = select i1 %first, ptr %pk, ptr %dk
;RUNS;  store i64 %k, ptr %to
;RUNS;  %next = add i64 %i, 1
;RUNS;  %more = icmp ult i64 %next, %nl
;RUNS;  br i1 %more, label %loop, label %done
;RUNS;done:
  %tape = call noalias ptr @malloc(i64 32)
  store ptr %p, ptr %tape
  %taped = getelementptr inbounds i8, ptr %tape, i64 8
  store ptr %d, ptr %taped
  %tapel = getelementptr inbounds i8, ptr %tape, i64 16
  store ptr %l, ptr %tapel
  %tapel2 = getelementptr inbounds i8, ptr %tape, i64 24
  store ptr %l2, ptr %tapel2
  %r0 = insertvalue { ptr, ptr, ptr } undef, ptr %tape, 0
  %r1 = insertvalue { ptr, ptr, ptr } %r0, ptr %p, 1
  %r2 = insertvalue { ptr, ptr, ptr } %r1, ptr %d, 2
  ret { ptr, ptr, ptr } %r2
}

define internal void @mk_rev(ptr noalias %c, ptr noalias %dc, ptr %x, ptr %dx, ptr %tape) {
entry:
  %p = load ptr, ptr %tape
  %taped = getelementptr inbounds i8, ptr %tape, i64 8
  %d = load ptr, ptr %taped
  %g = load double, ptr %d
  %v = load double, ptr %x
  %v2 = fmul double %v, 2.000000e+00
  %add = fmul double %g, %v2
  %old = load double, ptr %dx
  %new = fadd double %old, %add
  store double %new, ptr %dx
; The number can be what the program computed from the address of the last
; call's result.
;JOIN;  %pi = ptrtoint ptr %p to i64
;JOIN;  %h = trunc i64 %pi to i32
;JOIN;  %m = load i32, ptr %c, !tbaa !4
;JOIN;  %is = icmp eq i32 %m, 0
;JOIN;  %key = select i1 %is, i32 %h, i32 %m
;JOIN;  %same = icmp eq i32 %key, %h
;JOIN;  %new2 = select i1 %same, double %new, double 0.000000e+00
;JOIN;  store double %new2, ptr %dx
  %tapel = getelementptr inbounds i8, ptr %tape, i64 16
  %l = load ptr, ptr %tapel
  %tapel2 = getelementptr inbounds i8, ptr %tape, i64 24
  %l2 = load ptr, ptr %tapel2
  call void @free(ptr %l)
  call void @free(ptr %l2)
  call void @free(ptr %p)
  call void @free(ptr %d)
  call void @free(ptr %tape)
  ret void
}

; y = 3 x^2
define internal void @f(ptr %c, ptr %x, ptr %y) {
entry:
  %p = call ptr @mk(ptr %c, ptr %x)
  %v = load double, ptr %p, !tbaa !0
  %r = fmul double %v, 3.000000e+00
  store double %r, ptr %y, !tbaa !0
  ret void
}

define i32 @main() {
entry:
  %c = alloca [4 x i64]
  %dc = alloca [4 x i64]
  %dc2 = alloca [4 x i64]
  %x = alloca double
  %dx = alloca double
  %dx2 = alloca double
  %y = alloca double
  %dy = alloca double
  %dy2 = alloca double
  store [4 x i64] zeroinitializer, ptr %c
  store [4 x i64] zeroinitializer, ptr %dc
  store [4 x i64] zeroinitializer, ptr %dc2
  store i32 2, ptr %c
  %clist = getelementptr inbounds i8, ptr %c, i64 16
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

; CHECK: 12 12 120

; OTHER: Enzyme: Cannot use the custom rule of mk for several shadows at once (enzyme_width).
; OTHER-NEXT: The augmented forward pass mk_aug copies into a shadow a number that the original does not get at the same place. If it says where the program has memory for the shadow, all shadows would share that.

; COMPUTED: Enzyme: Cannot use the custom rule of mk for several shadows at once (enzyme_width).
; COMPUTED-NEXT: The augmented forward pass mk_aug copies into a shadow a number that the original does not get at the same place. If it says where the program has memory for the shadow, all shadows would share that.

; PAIR: Enzyme: Cannot use the custom rule of mk for several shadows at once (enzyme_width).
; PAIR-NEXT: The augmented forward pass mk_aug copies into a shadow what can be the address of memory behind a pointer stored in parameter 1 (c), where the original does not hold the same. All shadows would share it.

; LIST: Enzyme: Cannot use the custom rule of mk for several shadows at once (enzyme_width).
; LIST-NEXT: The augmented forward pass mk_aug copies into a shadow what can be the address of memory behind a pointer stored in parameter 1 (c), where the original does not hold the same. All shadows would share it.

; LENGTH: Enzyme: Cannot use the custom rule of mk for several shadows at once (enzyme_width).
; LENGTH-NEXT: The augmented forward pass mk_aug copies into a shadow what can be the address of memory behind a pointer stored in parameter 1 (c), where the original does not hold the same. All shadows would share it.

; RUNS: Enzyme: Cannot use the custom rule of mk for several shadows at once (enzyme_width).
; RUNS-NEXT: The augmented forward pass mk_aug copies into a shadow what can be the address of memory behind a pointer stored in parameter 1 (c), where the original does not hold the same. All shadows would share it.

; CHANGED: Enzyme: Cannot use the custom rule of mk for several shadows at once (enzyme_width).
; CHANGED: copies into a shadow what can be the address of memory behind a pointer stored in parameter 1 (c), where the original does not hold the same.

; JOIN: Enzyme: Cannot use the custom rule of mk for several shadows at once (enzyme_width).
; JOIN-NEXT: The reverse pass mk_rev uses memory of the original result other than to free an address in the tape. The program gets the original result of the last call only.
