; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;SELECT;//" %s | %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;SELECT;//; s/ptr %ospot/ptr %one/" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=OTHER; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;BIT;//" %s | %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;BIT;//; s/ptr %ospot/ptr %one/" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=OTHER; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;TEST;//" %s | %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;TEST;//; s/ptr %ospot/ptr %one/" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=OTHER; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;BRANCH;//" %s | %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;BRANCH;//; s/ptr %ospot/ptr %one/" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=OTHER; fi

; A rule that returns an object with a number in one of its members, as in
; *(k ? &o->b : &o->a) = n. LLVM chooses between the offsets of the members
; (SELECT), computes the offset from a bit (BIT) or a test (TEST), or chooses it
; by a branch (BRANCH). That is no element of an array, so the number in the shadow has to be
; the one in the original at the same place. The other RUN lines let the original
; have it always in the first member.

@__enzyme_register_gradient_mk = global [3 x ptr] [ptr @mk, ptr @mk_aug, ptr @mk_rev]
@__enzyme_register_gradient_get = global [3 x ptr] [ptr @get, ptr @get_aug, ptr @get_rev]

declare noalias ptr @calloc(i64, i64)
declare void @__enzyme_autodiff(...)

; The program has { ptr arena, int n, int k }. The object is
; { double x^2, ptr base, ptr numbers }.
define internal ptr @mk(ptr noalias %c, ptr noalias %x) {
entry:
  %o = call ptr @calloc(i64 1, i64 24)
  %v = load double, ptr %x
  %r = fmul double %v, %v
  store double %r, ptr %o
  ret ptr %o
}

define internal { ptr, ptr, ptr } @mk_aug(ptr noalias %c, ptr %dc, ptr noalias %x, ptr %dx) {
entry:
  %o = call ptr @calloc(i64 1, i64 24)
  %d = call ptr @calloc(i64 1, i64 24)
  %v = load double, ptr %x
  %r = fmul double %v, %v
  store double %r, ptr %o
  %base = load ptr, ptr %c
  %obase = getelementptr inbounds i8, ptr %o, i64 8
  store ptr %base, ptr %obase
  %dbase = getelementptr inbounds i8, ptr %d, i64 8
  store ptr %base, ptr %dbase
  %np = getelementptr inbounds i8, ptr %c, i64 8
  %n = load i32, ptr %np, !tbaa !0
  %kp = getelementptr inbounds i8, ptr %c, i64 12
  %k = load i32, ptr %kp, !tbaa !0
  %one = call ptr @calloc(i64 1, i64 12)
  %two = call ptr @calloc(i64 1, i64 12)
  %first = icmp eq i32 %k, 0
;SELECT;  %at = select i1 %first, i64 0, i64 4
;BIT;  %bit = and i32 %k, 1
;BIT;  %four = shl i32 %bit, 2
;BIT;  %at = zext i32 %four to i64
;TEST;  %one64 = zext i1 %first to i64
;TEST;  %which = sub i64 2, %one64
;TEST;  %at = shl i64 %which, 2
;BRANCH;  br i1 %first, label %a, label %b
;BRANCH;a:
;BRANCH;  store double 0.0, ptr %d
;BRANCH;  br label %join
;BRANCH;b:
;BRANCH;  store double 1.0, ptr %d
;BRANCH;  br label %join
;BRANCH;join:
;BRANCH;  %at = phi i64 [ 0, %a ], [ 4, %b ]
  %ospot = getelementptr inbounds i8, ptr %one, i64 %at
  %dspot = getelementptr inbounds i8, ptr %two, i64 %at
  store i32 %n, ptr %ospot, !tbaa !0
  store i32 %n, ptr %dspot, !tbaa !0
  %oat = getelementptr inbounds i8, ptr %o, i64 16
  store ptr %one, ptr %oat
  %dat = getelementptr inbounds i8, ptr %d, i64 16
  store ptr %two, ptr %dat
  %r0 = insertvalue { ptr, ptr, ptr } undef, ptr %d, 0
  %r1 = insertvalue { ptr, ptr, ptr } %r0, ptr %o, 1
  %r2 = insertvalue { ptr, ptr, ptr } %r1, ptr %d, 2
  ret { ptr, ptr, ptr } %r2
}

define internal void @mk_rev(ptr %c, ptr %dc, ptr %x, ptr %dx, ptr %d) {
entry:
  ret void
}

define internal void @get(ptr noalias %o, ptr noalias %y) {
entry:
  %r = load double, ptr %o
  store double %r, ptr %y
  ret void
}

define internal void @get_aug(ptr noalias %o, ptr %do, ptr noalias %y, ptr %dy) {
entry:
  call void @get(ptr %o, ptr %y)
  ret void
}

define internal void @get_rev(ptr %o, ptr %do, ptr %y, ptr %dy) {
entry:
  store double 0.0, ptr %dy
  ret void
}

define void @f(ptr %c, ptr %x, ptr %y) {
entry:
  %o = call ptr @mk(ptr %c, ptr %x)
  call void @get(ptr %o, ptr %y)
  ret void
}

define void @caller(ptr %c, ptr %x, ptr %dx, ptr %dx2, ptr %y, ptr %dy, ptr %dy2) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_width", i64 2, metadata !"enzyme_const", ptr %c, metadata !"enzyme_dup", ptr %x, ptr %dx, ptr %dx2, metadata !"enzyme_dup", ptr %y, ptr %dy, ptr %dy2)
  ret void
}

!0 = !{!1, !1, i64 0}
!1 = !{!"int", !2, i64 0}
!2 = !{!"omnipotent char", !3, i64 0}
!3 = !{!"Simple C++ TBAA"}

; CHECK: define internal {{.*}} @batchaugment_mk(

; OTHER: Enzyme: Cannot use the custom rule of mk for several shadows at once (enzyme_width).
; OTHER: The augmented forward pass mk_aug copies into a shadow a number that the original does not get at the same place.
