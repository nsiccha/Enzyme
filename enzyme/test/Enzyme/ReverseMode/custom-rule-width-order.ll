; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify" -S -o %t.ll; fi
; RUN: if [ %llvmver -ge 15 ]; then %lli %t.ll | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/i1 %first, label %one\(.\)a/i1 %other, label %one\1a/; s/i1 %last, label %next\(.\)a/i1 %first, label %next\1a/; s/i1 %other, label %one\(.\)a/i1 %last, label %one\1a/; s/i64 %numa, ptr %wherea/i64 %other, ptr %wherea/; s/i64 %fara, ptr %wherea/i64 %numa, ptr %wherea/; s/i64 %other, ptr %wherea/i64 %fara, ptr %wherea/" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=NUMBER; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/label %botha, label %enda/label %writea, label %botha/" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=NUMBER; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/%numa = shl i64 %at, 3/%numa = shl i64 %at, 2/" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=NUMBER; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/and i64 %which, 1 ; a/xor i64 %maskb, 1/; s/^;MASK;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=NUMBER; fi

; A rule registered from C for one shadow that returns a new object is called
; once per shadow (enzyme_width). The object has data, or null, and places in
; the data as integers. Where the data is null, a place is a number of the
; program, which can say where that has the memory for a shadow. So the original has to get the same ones:
; stored in the same order, after the same tests combined in the same way, added
; to an address that is null in the same cases, and in the same element.

@__enzyme_register_gradient_mk = global [3 x ptr] [ptr @mk, ptr @mk_aug, ptr @mk_rev]

@text = private constant [10 x i8] c"%g %g %g\0A\00"

declare noalias ptr @malloc(i64)
declare noalias ptr @calloc(i64, i64)
declare void @free(ptr)
declare i32 @printf(ptr, ...)
declare void @__enzyme_autodiff(...)

; The program has { short flag, first, last, long at, far, which }.
; The object is { x^2, the data, a place, another, two more of which one is set }.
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
  %lasti = load i16, ptr %clast
  %last = icmp ne i16 %lasti, 0
  %cat = getelementptr inbounds i8, ptr %c, i64 8
  %at.int = load i32, ptr %cat, !tbaa !4
  %at = sext i32 %at.int to i64
  %cfar = getelementptr inbounds i8, ptr %c, i64 16
  %far.int = load i32, ptr %cfar, !tbaa !4
  %far = sext i32 %far.int to i64
  %cwhich = getelementptr inbounds i8, ptr %c, i64 24
  %which = load i64, ptr %cwhich
;MASK;  %maskb = and i64 %which, 1
  br i1 %is, label %newa, label %joina

newa:
  %ma = call noalias ptr @malloc(i64 64)
  br label %joina

joina:
  %da = phi ptr [ null, %entry ], [ %ma, %newa ]
  %dataa = getelementptr inbounds i8, ptr %p, i64 8
  store ptr %fulla, ptr %dataa
  %numa = shl i64 %at, 3
  %fara = shl i64 %far, 3
  %wherea = getelementptr inbounds i8, ptr %p, i64 16
  br i1 %first, label %one1a, label %nexta

one1a:
  store i64 %numa, ptr %wherea
  br label %nexta

nexta:
  br i1 %last, label %next1a, label %checka

next1a:
  store i64 %fara, ptr %wherea
  br label %checka

checka:
  br i1 %first, label %botha, label %enda

botha:
  br i1 %last, label %writea, label %enda

writea:
  %commona = getelementptr inbounds i8, ptr %p, i64 24
  store i64 %numa, ptr %commona
  br label %enda

enda:
  %rowsa = getelementptr inbounds i8, ptr %p, i64 32
  %indexa = and i64 %which, 1 ; a
  %rowa = getelementptr inbounds i64, ptr %rowsa, i64 %indexa
  store i64 %numa, ptr %rowa
  br i1 %is, label %newb, label %joinb

newb:
  %mb = call noalias ptr @malloc(i64 64)
  br label %joinb

joinb:
  %db = phi ptr [ null, %enda ], [ %mb, %newb ]
  %datab = getelementptr inbounds i8, ptr %d, i64 8
  store ptr %db, ptr %datab
  %numb = shl i64 %at, 3
  %farb = shl i64 %far, 3
  %whereb = getelementptr inbounds i8, ptr %d, i64 16
  br i1 %first, label %one1b, label %nextb

one1b:
  store i64 %numb, ptr %whereb
  br label %nextb

nextb:
  br i1 %last, label %next1b, label %checkb

next1b:
  store i64 %farb, ptr %whereb
  br label %checkb

checkb:
  br i1 %first, label %bothb, label %endb

bothb:
  br i1 %last, label %writeb, label %endb

writeb:
  %commonb = getelementptr inbounds i8, ptr %d, i64 24
  store i64 %numb, ptr %commonb
  br label %endb

endb:
  %rowsb = getelementptr inbounds i8, ptr %d, i64 32
  %indexb = and i64 %which, 1 ; b
  %rowb = getelementptr inbounds i64, ptr %rowsb, i64 %indexb
  store i64 %numb, ptr %rowb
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
