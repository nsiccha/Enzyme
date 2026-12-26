; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify" -S -o %t.ll; fi
; RUN: if [ %llvmver -ge 15 ]; then %lli %t.ll | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;COUNT;//; /TOTAL/d" %s | %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify" -S | %lli | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/%zb = add i32 %wb, %eb/%zb = add i32 %wb, 3/" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=STEP; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/%wb = phi i32 . 0,/%wb = phi i32 [ %n,/" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=START; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/label %yesb, label %joinb/label %joinb, label %yesb/" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=TURNED; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;LATER;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=LATER; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;SOME;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=SOME; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;CLEARED;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=CLEARED; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;CLEARED;//; s/, !tbaa !4//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=UNTYPED; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;PART;//; /i32 7, ptr %chosenb/d" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=PARTLY; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;PART;//" %s | %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify" -S | %lli | FileCheck %s --check-prefix=PART; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;COUNT;//; /TOTAL/d; s/^;LATER;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=COUNTED; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;EITHER;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=EITHER; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;DOUBLE;//; s/%is\(.\) = icmp sgt i32 %k, 0/%is\1 = fcmp ogt double %q\1, 0.000000e+00/" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=DOUBLE; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;DOUBLE;//; s/%is\(.\) = icmp sgt i32 %k, 0/%is\1 = fcmp ogt double %q\1, 0.000000e+00/; s/%cq = .*/%cq = alloca [4 x double]/; s/phi i32 . %f., %yes\(.\) ., . %n,/phi i32 [ 5, %yes\1 ], [ 0,/" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=OWN; fi

; A rule registered from C for one shadow that returns a new object is called
; once per shadow (enzyme_width). It runs the same code twice to compute two
; numbers, the sum of a list and one that depends on a branch: for the original
; and for the shadow. These are the same. Each RUN line from the fourth on
; changes the code for the shadow, or what the original has in the end. Then the
; number can say where in an array of the program the memory for the shadow is.
; With COUNT, the loops add up the sum in the object and in its shadow.
; With DOUBLE, the branch tests a double that the rule sets again in between, in
; the memory of an argument, and with OWN in its own, to choose a constant. With
; SOME, only one of the two gets another number, which depends on the program.

@__enzyme_register_gradient_mk = global [3 x ptr] [ptr @mk, ptr @mk_aug, ptr @mk_rev]

@numbers = internal global [3 x i32] [i32 3, i32 4, i32 5]
@text = private constant [10 x i8] c"%g %g %g\0A\00"

declare noalias ptr @malloc(i64)
declare noalias ptr @calloc(i64, i64)
declare void @free(ptr)
declare i32 @printf(ptr, ...)
declare void @llvm.memcpy.p0.p0.i64(ptr nocapture writeonly, ptr nocapture readonly, i64, i1)
declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1)
declare void @__enzyme_autodiff(...)

; The program has { int length, int k, the list }. The object is
; { x^2, int sum, int chosen, an address }.
define internal ptr @mk(ptr noalias %c, ptr %x) noinline {
entry:
  %p = call noalias ptr @calloc(i64 24, i64 1)
  %v = load double, ptr %x
  %r = fmul double %v, %v
  store double %r, ptr %p
  ret ptr %p
}

define internal { ptr, ptr, ptr } @mk_aug(ptr noalias %c, ptr noalias %dc, ptr %x, ptr %dx) {
entry:
  %n = load i32, ptr %c, !tbaa !4
  %nl = zext i32 %n to i64
  %ck = getelementptr inbounds i8, ptr %c, i64 4
  %k = load i32, ptr %ck, !tbaa !4
  %clist = getelementptr inbounds i8, ptr %c, i64 8
  %list = load ptr, ptr %clist, !tbaa !6
;DOUBLE;  %cq = getelementptr inbounds i8, ptr %c, i64 16
;DOUBLE;  %cany = getelementptr inbounds double, ptr %cq, i32 %k
  %p = call noalias ptr @malloc(i64 24)
  %v = load double, ptr %x
  %r = fmul double %v, %v
  store double %r, ptr %p
  %pa = getelementptr inbounds i8, ptr %p, i64 16
  store ptr null, ptr %pa
  br label %loopa
loopa:
  %ia = phi i64 [ 0, %entry ], [ %nexta, %loopa ]
  %wa = phi i32 [ 0, %entry ], [ %za, %loopa ]
  %lia = getelementptr inbounds i32, ptr %list, i64 %ia
  %ea = load i32, ptr %lia, !tbaa !4
  %za = add i32 %wa, %ea
;COUNT;  %la = getelementptr inbounds i8, ptr %p, i64 8
;COUNT;  store i32 %za, ptr %la, !tbaa !4
  %nexta = add nuw i64 %ia, 1
  %morea = icmp ult i64 %nexta, %nl
  br i1 %morea, label %loopa, label %donea
donea:
  %totala = getelementptr inbounds i8, ptr %p, i64 8
  store i32 %za, ptr %totala, !tbaa !4 ; TOTAL
;DOUBLE;  store double %r, ptr %cq
;DOUBLE;  store double %r, ptr %cany
;DOUBLE;  %qa = load double, ptr %cq
  %isa = icmp sgt i32 %k, 0
  br i1 %isa, label %yesa, label %joina
yesa:
  %lka = getelementptr inbounds i32, ptr %list, i64 1
  %fa = load i32, ptr %lka, !tbaa !4
  br label %joina
joina:
  %ha = phi i32 [ %fa, %yesa ], [ %n, %donea ]
  %chosena = getelementptr inbounds i8, ptr %p, i64 12
  store i32 %ha, ptr %chosena, !tbaa !4
  br label %other

other:
  %d = call noalias ptr @malloc(i64 24)
  store double 0.000000e+00, ptr %d
  %da = getelementptr inbounds i8, ptr %d, i64 16
  store ptr null, ptr %da
  br label %loopb
loopb:
  %ib = phi i64 [ 0, %other ], [ %nextb, %loopb ]
  %wb = phi i32 [ 0, %other ], [ %zb, %loopb ]
  %lib = getelementptr inbounds i32, ptr %list, i64 %ib
  %eb = load i32, ptr %lib, !tbaa !4
  %zb = add i32 %wb, %eb
;COUNT;  %lb = getelementptr inbounds i8, ptr %d, i64 8
;COUNT;  store i32 %zb, ptr %lb, !tbaa !4
  %nextb = add nuw i64 %ib, 1
  %moreb = icmp ult i64 %nextb, %nl
  br i1 %moreb, label %loopb, label %doneb
doneb:
  %totalb = getelementptr inbounds i8, ptr %d, i64 8
  store i32 %zb, ptr %totalb, !tbaa !4 ; TOTAL
;DOUBLE;  store double -1.000000e+00, ptr %cq
;DOUBLE;  store double %r, ptr %cany
;DOUBLE;  %qb = load double, ptr %cq
  %isb = icmp sgt i32 %k, 0
  br i1 %isb, label %yesb, label %joinb
yesb:
  %lkb = getelementptr inbounds i32, ptr %list, i64 1
  %fb = load i32, ptr %lkb, !tbaa !4
  br label %joinb
joinb:
  %hb = phi i32 [ %fb, %yesb ], [ %n, %doneb ]
  %chosenb = getelementptr inbounds i8, ptr %d, i64 12
  store i32 %hb, ptr %chosenb, !tbaa !4
;SOME;  %which = select i1 %isa, ptr %chosena, ptr %chosenb
;SOME;  store i32 %k, ptr %which, !tbaa !4
; The original is empty in some calls.
;CLEARED;  %rare = icmp eq i32 %n, 7
;CLEARED;  br i1 %rare, label %clear, label %end
;CLEARED;clear:
;CLEARED;  call void @llvm.memset.p0.i64(ptr %totala, i8 0, i64 8, i1 false)
;CLEARED;  br label %end
;CLEARED;end:
; Both get two numbers of the program at once, one of which is replaced.
;PART;  call void @llvm.memcpy.p0.p0.i64(ptr %totala, ptr %c, i64 8, i1 false)
;PART;  store i32 7, ptr %chosena, !tbaa !4
;PART;  call void @llvm.memcpy.p0.p0.i64(ptr %totalb, ptr %c, i64 8, i1 false)
;PART;  store i32 7, ptr %chosenb, !tbaa !4
; The shadow gets what the original has, which then gets something else.
;LATER;  call void @llvm.memcpy.p0.p0.i64(ptr %d, ptr %p, i64 16, i1 false)
;LATER;  store double 0.000000e+00, ptr %d
;LATER;  store i32 -1, ptr %totala, !tbaa !4
; The original has two numbers and points to one of them.
;EITHER;  %a = call noalias ptr @malloc(i64 8)
;EITHER;  %a1 = getelementptr inbounds i8, ptr %a, i64 4
;EITHER;  store i32 %n, ptr %a, !tbaa !4
;EITHER;  store i32 %n, ptr %a1, !tbaa !4
;EITHER;  %to = select i1 %isa, ptr %a, ptr %a1
;EITHER;  store ptr %to, ptr %pa
;EITHER;  %b = call noalias ptr @malloc(i64 8)
;EITHER;  store i32 %k, ptr %b, !tbaa !4
;EITHER;  store ptr %b, ptr %da
  %r0 = insertvalue { ptr, ptr, ptr } undef, ptr %d, 0
  %r1 = insertvalue { ptr, ptr, ptr } %r0, ptr %p, 1
  %r2 = insertvalue { ptr, ptr, ptr } %r1, ptr %d, 2
  ret { ptr, ptr, ptr } %r2
}

define internal void @mk_rev(ptr noalias %c, ptr noalias %dc, ptr %x, ptr %dx, ptr %d) {
entry:
  %g = load double, ptr %d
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
  store [4 x i64] zeroinitializer, ptr %dc
  store [4 x i64] zeroinitializer, ptr %dc2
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

; STEP: Enzyme: Cannot use the custom rule of mk for several shadows at once (enzyme_width).
; STEP-NEXT: The augmented forward pass mk_aug copies into a shadow a number that the original does not get at the same place. If it says where the program has memory for the shadow, all shadows would share that.

; START: Enzyme: Cannot use the custom rule of mk for several shadows at once (enzyme_width).
; START-NEXT: The augmented forward pass mk_aug copies into a shadow a number that the original does not get at the same place. If it says where the program has memory for the shadow, all shadows would share that.

; TURNED: Enzyme: Cannot use the custom rule of mk for several shadows at once (enzyme_width).
; TURNED-NEXT: The augmented forward pass mk_aug copies into a shadow a number that the original does not get at the same place. If it says where the program has memory for the shadow, all shadows would share that.

; LATER: Enzyme: Cannot use the custom rule of mk for several shadows at once (enzyme_width).
; LATER-NEXT: The augmented forward pass mk_aug copies into a shadow a number that the original does not get at the same place. If it says where the program has memory for the shadow, all shadows would share that.

; SOME: Enzyme: Cannot use the custom rule of mk for several shadows at once (enzyme_width).
; SOME-NEXT: The augmented forward pass mk_aug copies into a shadow a number that the original does not get at the same place. If it says where the program has memory for the shadow, all shadows would share that.

; COUNTED: Enzyme: Cannot use the custom rule of mk for several shadows at once (enzyme_width).
; COUNTED-NEXT: The augmented forward pass mk_aug copies into a shadow a number that the original does not get at the same place. If it says where the program has memory for the shadow, all shadows would share that.

; EITHER: Enzyme: Cannot use the custom rule of mk for several shadows at once (enzyme_width).
; EITHER-NEXT: The augmented forward pass mk_aug copies into a shadow a number that the original does not get at the same place. If it says where the program has memory for the shadow, all shadows would share that.

; DOUBLE: Enzyme: Cannot use the custom rule of mk for several shadows at once (enzyme_width).
; DOUBLE: The augmented forward pass mk_aug copies into a shadow a number that the original does not get at the same place. If it says where the program has memory for the shadow, all shadows would share that.

; OWN: Enzyme: Cannot use the custom rule of mk for several shadows at once (enzyme_width).
; OWN-NEXT: The augmented forward pass mk_aug copies into a shadow a number that the original does not get at the same place. If it says where the program has memory for the shadow, all shadows would share that.

; CLEARED: Enzyme: Cannot use the custom rule of mk for several shadows at once (enzyme_width).
; CLEARED-NEXT: The augmented forward pass mk_aug copies into a shadow a number that the original does not get at the same place. If it says where the program has memory for the shadow, all shadows would share that.

; UNTYPED: Enzyme: Cannot use the custom rule of mk for several shadows at once (enzyme_width).
; UNTYPED-NEXT: The augmented forward pass mk_aug copies into a shadow what can be the address of memory behind a pointer stored in parameter 1 (c), where the original does not hold the same. All shadows would share it.

; PARTLY: Enzyme: Cannot use the custom rule of mk for several shadows at once (enzyme_width).
; PARTLY-NEXT: The augmented forward pass mk_aug copies into a shadow what can be the address of memory behind a pointer stored in parameter 1 (c), where the original does not hold the same. All shadows would share it.

; PART: 12 12 120
