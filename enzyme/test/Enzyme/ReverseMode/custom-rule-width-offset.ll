; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify" -S -o %t.ll; fi
; RUN: if [ %llvmver -ge 15 ]; then %lli %t.ll | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/shl i64 %fara, 3/shl i64 %fara, 2/" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=NUMBER; fi

; A rule registered from C for one shadow that returns a new object is called
; once per shadow (enzyme_width). LLVM has made one store of three to different
; members, at an offset that it chooses. That is no element of an array: what is
; stored in each member is compared with the original.

@__enzyme_register_gradient_mk = global [3 x ptr] [ptr @mk, ptr @mk_aug, ptr @mk_rev]

@text = private constant [10 x i8] c"%g %g %g\0A\00"

declare noalias ptr @malloc(i64)
declare noalias ptr @calloc(i64, i64)
declare void @free(ptr)
declare i32 @printf(ptr, ...)
declare void @__enzyme_autodiff(...)

; The program has { short flag, first, last, long at, far }.
; The object is { x^2, the data, three places of which one is set }.
define internal ptr @mk(ptr noalias %c, ptr %x) noinline {
entry:
  %p = call noalias ptr @calloc(i64 48, i64 1)
  %v = load double, ptr %x
  %r = fmul double %v, %v
  store double %r, ptr %p
  ret ptr %p
}

define internal { ptr, ptr, ptr } @mk_aug(ptr noalias %c, ptr noalias %dc, ptr %x, ptr %dx) {
entry:
  %p = call noalias ptr @calloc(i64 48, i64 1)
  %d = call noalias ptr @calloc(i64 48, i64 1)
  %fulla = call noalias ptr @malloc(i64 64)
  %v = load double, ptr %x
  %r = fmul double %v, %v
  store double %r, ptr %p
  %flag = load i16, ptr %c
  %is = icmp ne i16 %flag, 0
  %cfirst = getelementptr inbounds i8, ptr %c, i64 2
  %firsti = load i16, ptr %cfirst
  %first = icmp ne i16 %firsti, 0
  %clast = getelementptr inbounds i8, ptr %c, i64 4
  %cat = getelementptr inbounds i8, ptr %c, i64 8
  %cfar = getelementptr inbounds i8, ptr %c, i64 16
  br i1 %is, label %newa, label %joina

newa:
  %ma = call noalias ptr @malloc(i64 64)
  br label %joina

joina:
  %da = phi ptr [ null, %entry ], [ %ma, %newa ]
  %dataa = getelementptr inbounds i8, ptr %p, i64 8
  store ptr %fulla, ptr %dataa
  br i1 %first, label %onea, label %twoa

onea:
  %ata.int = load i32, ptr %cat, !tbaa !4
  %ata = sext i32 %ata.int to i64
  %numa = shl i64 %ata, 3
  %lastia = load i16, ptr %clast
  %lasta = icmp eq i16 %lastia, 0
  %membera = select i1 %lasta, i64 16, i64 24
  br label %botha

twoa:
  %fara.int = load i32, ptr %cfar, !tbaa !4
  %fara = sext i32 %fara.int to i64
  %suma = shl i64 %fara, 3
  br label %botha

botha:
  %offseta = phi i64 [ %membera, %onea ], [ 32, %twoa ]
  %valuea = phi i64 [ %numa, %onea ], [ %suma, %twoa ]
  %placea = getelementptr inbounds i8, ptr %p, i64 %offseta
  store i64 %valuea, ptr %placea
  br i1 %is, label %newb, label %joinb

newb:
  %mb = call noalias ptr @malloc(i64 64)
  br label %joinb

joinb:
  %db = phi ptr [ null, %botha ], [ %mb, %newb ]
  %datab = getelementptr inbounds i8, ptr %d, i64 8
  store ptr %db, ptr %datab
  br i1 %first, label %oneb, label %twob

oneb:
  %atb.int = load i32, ptr %cat, !tbaa !4
  %atb = sext i32 %atb.int to i64
  %numb = shl i64 %atb, 3
  %lastib = load i16, ptr %clast
  %lastb = icmp eq i16 %lastib, 0
  %memberb = select i1 %lastb, i64 16, i64 24
  br label %bothb

twob:
  %farb.int = load i32, ptr %cfar, !tbaa !4
  %farb = sext i32 %farb.int to i64
  %sumb = shl i64 %farb, 3
  br label %bothb

bothb:
  %offsetb = phi i64 [ %memberb, %oneb ], [ 32, %twob ]
  %valueb = phi i64 [ %numb, %oneb ], [ %sumb, %twob ]
  %placeb = getelementptr inbounds i8, ptr %d, i64 %offsetb
  store i64 %valueb, ptr %placeb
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
  %pdata = getelementptr inbounds i8, ptr %d, i64 8
  %data = load ptr, ptr %pdata
  call void @free(ptr %data)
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
  store [4 x i64] zeroinitializer, ptr %c
  store [4 x i64] zeroinitializer, ptr %dc
  store [4 x i64] zeroinitializer, ptr %dc2
  %cat = getelementptr inbounds i8, ptr %c, i64 8
  store i64 8, ptr %cat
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

; NUMBER: Enzyme: Cannot use the custom rule of mk for several shadows at once (enzyme_width).
; NUMBER-NEXT: The augmented forward pass mk_aug copies into a shadow a number that the original does not get at the same place. If it says where the program has memory for the shadow, all shadows would share that.
