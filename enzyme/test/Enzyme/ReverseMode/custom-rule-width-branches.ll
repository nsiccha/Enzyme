; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify" -S | %lli | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;BACK;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=BACK; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;JOIN;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=JOIN; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;ATOMIC;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=ATOMIC; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;TABLE;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=TABLE; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;POOL;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=POOL; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;DEEP;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=DEEP; fi

; A rule registered from C for one shadow is called once per shadow
; (enzyme_width). One function sets the numbers in an object and in its shadow.
; It tests the same before and after a loop and can return early, so that both
; get the same only if each test has the same result for both. Each other RUN
; line lets the shadow have a number of its own, which can say where in an array
; of the program the memory for the shadow is: one that only some calls set and
; the rule reads back, one of two constants, one that an atomic operation
; changes, one from a table that some calls fill in another way, one in an
; element of a pool that the program chooses, or one in an object behind an
; object of which the original has one of several.

@__enzyme_register_gradient_set = global [3 x ptr] [ptr @set, ptr @set_aug, ptr @set_rev]

@text = private constant [10 x i8] c"%g %g %g\0A\00"

declare noalias ptr @calloc(i64, i64)
declare i32 @printf(ptr, ...)
declare void @__enzyme_autodiff(...)

; The program has { int n, int k }. The object is
; { double x^2, int number, int other, the next object, double values[n] }.
define internal void @set(ptr noalias %c, ptr noalias %x, ptr noalias %o) noinline {
entry:
  %v = load double, ptr %x, !tbaa !0
  %r = fmul double %v, %v
  store double %r, ptr %o, !tbaa !0
  ret void
}

define internal void @fill(ptr %c, ptr %o, double %value) {
entry:
  %ck = getelementptr inbounds i8, ptr %c, i64 4
  %k = load i32, ptr %ck, !tbaa !4
  %number = getelementptr inbounds i8, ptr %o, i64 8
  %positive = icmp sgt i32 %k, 0
  br i1 %positive, label %first, label %middle
first:
  store i32 %k, ptr %number, !tbaa !4
  br label %middle
middle:
  %n = load i32, ptr %c, !tbaa !4
  %none = icmp eq i32 %n, 0
  br i1 %none, label %done, label %some
some:
  %other = getelementptr inbounds i8, ptr %o, i64 12
  store i32 %n, ptr %other, !tbaa !4
  %values = getelementptr inbounds i8, ptr %o, i64 24
  br label %loop
loop:
  %i = phi i32 [ 0, %some ], [ %next, %loop ]
  %at = getelementptr inbounds double, ptr %values, i32 %i
  store double %value, ptr %at, !tbaa !0
  %next = add nuw nsw i32 %i, 1
  %last = icmp eq i32 %next, %n
  br i1 %last, label %test, label %loop
test:
  br i1 %positive, label %second, label %done
second:
  %sum = add i32 %n, %k
  store i32 %sum, ptr %number, !tbaa !4
  br label %done
done:
  ret void
}

define internal ptr @set_aug(ptr noalias %c, ptr noalias %dc, ptr noalias %x, ptr noalias %dx, ptr noalias %o, ptr noalias %do) {
entry:
  %v = load double, ptr %x, !tbaa !0
  %r = fmul double %v, %v
  store double %r, ptr %o, !tbaa !0
  call void @fill(ptr %c, ptr %o, double %v)
  call void @fill(ptr %c, ptr %do, double 0.000000e+00)
  %n = load i32, ptr %c, !tbaa !4
  %rare = icmp eq i32 %n, 7
  %dnumber = getelementptr inbounds i8, ptr %do, i64 8
  %onext = getelementptr inbounds i8, ptr %o, i64 16
  %donext = getelementptr inbounds i8, ptr %do, i64 16
;BACK;  br i1 %rare, label %change, label %look
;BACK;change:
;BACK;  store i32 9, ptr %dnumber, !tbaa !4
;BACK;  br label %look
;BACK;look:
;BACK;  %now = load i32, ptr %dnumber, !tbaa !4
;BACK;  %large = icmp sgt i32 %now, 5
;BACK;  %as = uitofp i1 %large to double
;BACK;  store double %as, ptr %do, !tbaa !0
;JOIN;  br i1 %rare, label %change, label %keep
;JOIN;change:
;JOIN;  store i32 9, ptr %dnumber, !tbaa !4
;JOIN;  %printed = call i32 (ptr, ...) @printf(ptr @text, double %v, double %v, double %v)
;JOIN;  br label %join
;JOIN;keep:
;JOIN;  store i32 2, ptr %dnumber, !tbaa !4
;JOIN;  br label %join
;JOIN;join:
;ATOMIC;  %before = atomicrmw add ptr %dnumber, i32 %n monotonic
;TABLE;  %table = alloca [2 x i32]
;TABLE;  store [2 x i32] zeroinitializer, ptr %table
;TABLE;  %which = and i32 %n, 1
;TABLE;  %slot = getelementptr inbounds [2 x i32], ptr %table, i32 0, i32 %which
;TABLE;  store i32 3, ptr %slot, !tbaa !4
;TABLE;  %found = load i32, ptr %table, !tbaa !4
;TABLE;  store i32 %found, ptr %dnumber, !tbaa !4
;POOL;  %one = call noalias ptr @calloc(i64 1, i64 24)
;POOL;  store ptr %one, ptr %onext, !tbaa !6
;POOL;  %pool = call noalias ptr @calloc(i64 8, i64 24)
;POOL;  %element = getelementptr inbounds [24 x i8], ptr %pool, i32 %n
;POOL;  store ptr %element, ptr %donext, !tbaa !6
;POOL;  %dfar = getelementptr inbounds i8, ptr %element, i64 8
;POOL;  store i32 %n, ptr %dfar, !tbaa !4
;DEEP;  %p = call noalias ptr @calloc(i64 1, i64 24)
;DEEP;  %q = call noalias ptr @calloc(i64 1, i64 24)
;DEEP;  %pq = select i1 %rare, ptr %p, ptr %q
;DEEP;  store ptr %pq, ptr %onext, !tbaa !6
;DEEP;  %a = call noalias ptr @calloc(i64 1, i64 24)
;DEEP;  %b = call noalias ptr @calloc(i64 1, i64 24)
;DEEP;  %anext = getelementptr inbounds i8, ptr %a, i64 16
;DEEP;  store ptr %b, ptr %anext, !tbaa !6
;DEEP;  store ptr %a, ptr %donext, !tbaa !6
;DEEP;  %bnumber = getelementptr inbounds i8, ptr %b, i64 8
;DEEP;  store i32 %n, ptr %bnumber, !tbaa !4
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

; BACK: Enzyme: Cannot use the custom rule of set for several shadows at once (enzyme_width).
; BACK: The augmented forward pass set_aug copies into a shadow a number that the original does not get at the same place. If it says where the program has memory for the shadow, all shadows would share that.

; JOIN: Enzyme: Cannot use the custom rule of set for several shadows at once (enzyme_width).
; JOIN: The augmented forward pass set_aug copies into a shadow a number that the original does not get at the same place. If it says where the program has memory for the shadow, all shadows would share that.

; ATOMIC: Enzyme: Cannot use the custom rule of set for several shadows at once (enzyme_width).
; ATOMIC: The augmented forward pass set_aug copies into a shadow a number that the original does not get at the same place. If it says where the program has memory for the shadow, all shadows would share that.

; TABLE: Enzyme: Cannot use the custom rule of set for several shadows at once (enzyme_width).
; TABLE: The augmented forward pass set_aug copies into a shadow a number that the original does not get at the same place. If it says where the program has memory for the shadow, all shadows would share that.

; POOL: Enzyme: Cannot use the custom rule of set for several shadows at once (enzyme_width).
; POOL: The augmented forward pass set_aug copies into a shadow a number that the original does not get at the same place. If it says where the program has memory for the shadow, all shadows would share that.

; DEEP: Enzyme: Cannot use the custom rule of set for several shadows at once (enzyme_width).
; DEEP: The augmented forward pass set_aug copies into a shadow a number that the original does not get at the same place. If it says where the program has memory for the shadow, all shadows would share that.
