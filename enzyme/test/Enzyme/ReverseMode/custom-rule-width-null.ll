; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify" -S -o %t.ll; fi
; RUN: if [ %llvmver -ge 15 ]; then %lli %t.ll | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/store i64 %numa,/store i64 %flaga,/" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=NUMBER; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/%num\(.\) = shl i64 %at, 3/%num\1 = add i64 %int\1, %at/" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=NUMBER; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;CLEARED;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=NUMBER; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/store i64 %numa,/store i64 %morea,/" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=NUMBER; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/icmp slt i32 %nextb, %n/icmp slt i32 %nextb, 3/" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=NUMBER; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/store i64 %num\(.\),/store ptr %handle,/" %s | %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify" -S | %lli | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/store i64 %numa,/store ptr null,/; s/store i64 %numb,/store ptr %handle,/" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=HANDLE; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/store i64 %num\(.\),/store ptr %list,/" %s | %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify" -S | %lli | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/store i64 %numa,/store ptr %flagl,/; s/store i64 %numb,/store ptr %list,/" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=LIST; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;COPY;//; s/store i64 %num\(.\),/store ptr %list,/" %s | %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify" -S | %lli | FileCheck %s; fi

; A rule registered from C for one shadow that returns a new object is called
; once per shadow (enzyme_width). The object has data, or null, a number that a
; loop counts up, and a place in the data as a number. These can say where the
; program has the memory for a shadow. So the original has to get the same ones:
; in every call, not overwritten, and in as many rounds of the loop. The same
; holds for a number that is stored as a pointer (%handle) and for a pointer of
; the program (%list), which means that the shadow is constant.
;
; A number that is added to the address of the data, as an integer, is there
; alone where the data is null. Then the original has the same, but elsewhere it
; does not, so that this is refused.

@__enzyme_register_gradient_mk = global [3 x ptr] [ptr @mk, ptr @mk_aug, ptr @mk_rev]

@numbers = internal global [2 x i64] [i64 3, i64 4]
@text = private constant [10 x i8] c"%g %g %g\0A\00"

declare noalias ptr @malloc(i64)
declare noalias ptr @calloc(i64, i64)
declare void @free(ptr)
declare i32 @printf(ptr, ...)
declare void @__enzyme_autodiff(...)
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)

; The program has { int flag, int n, long at, a list }.
; The object is { x^2, the data, its end, a place }.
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
  %p = call noalias ptr @malloc(i64 32)
  %d = call noalias ptr @calloc(i64 32, i64 1)
  %v = load double, ptr %x
  %r = fmul double %v, %v
  store double %r, ptr %p
  %flag = load i32, ptr %c
  %is = icmp ne i32 %flag, 0
  %cn = getelementptr inbounds i8, ptr %c, i64 4
  %n = load i32, ptr %cn
  %cat = getelementptr inbounds i8, ptr %c, i64 8
  %at.int = load i32, ptr %cat, !tbaa !4
  %at = sext i32 %at.int to i64
  %handle = inttoptr i64 %at to ptr
  %clist = getelementptr inbounds i8, ptr %c, i64 16
  %list = load ptr, ptr %clist
  %flagl = select i1 %is, ptr %list, ptr null
  br i1 %is, label %newa, label %joina

newa:
  %ma = call noalias ptr @malloc(i64 64)
  br label %joina

joina:
  %da = phi ptr [ null, %entry ], [ %ma, %newa ]
  %inta = ptrtoint ptr %da to i64
  %dataa = getelementptr inbounds i8, ptr %p, i64 8
  store ptr %da, ptr %dataa
  %enda = getelementptr inbounds i8, ptr %p, i64 16
  store i64 0, ptr %enda
  %anya = icmp sgt i32 %n, 0
  br i1 %anya, label %loopa, label %donea

loopa:
  %ia = phi i32 [ 0, %joina ], [ %nexta, %loopa ]
  %ea = load i64, ptr %enda
  %fa = add i64 %ea, 4
  store i64 %fa, ptr %enda
  %nexta = add i32 %ia, 1
  %lessa = icmp slt i32 %nexta, %n
  br i1 %lessa, label %loopa, label %donea

donea:
  %placea = getelementptr inbounds i8, ptr %p, i64 24
  %numa = shl i64 %at, 3
  %flaga = select i1 %is, i64 %numa, i64 0
  %morea = add i64 %numa, 8
  store i64 %numa, ptr %placea
; This replaces the number.
;CLEARED;  store ptr null, ptr %placea
  br i1 %is, label %newb, label %joinb

newb:
  %mb = call noalias ptr @malloc(i64 64)
  br label %joinb

joinb:
  %db = phi ptr [ null, %donea ], [ %mb, %newb ]
  %intb = ptrtoint ptr %db to i64
; All but the first member starts as a copy of the original.
;COPY;  %copya = getelementptr inbounds i8, ptr %p, i64 8
;COPY;  %copyb = getelementptr inbounds i8, ptr %d, i64 8
;COPY;  call void @llvm.memcpy.p0.p0.i64(ptr %copyb, ptr %copya, i64 24, i1 false)
  %datab = getelementptr inbounds i8, ptr %d, i64 8
  store ptr %db, ptr %datab
  %endb = getelementptr inbounds i8, ptr %d, i64 16
  store i64 0, ptr %endb
  %anyb = icmp sgt i32 %n, 0
  br i1 %anyb, label %loopb, label %doneb

loopb:
  %ib = phi i32 [ 0, %joinb ], [ %nextb, %loopb ]
  %eb = load i64, ptr %endb
  %fb = add i64 %eb, 4
  store i64 %fb, ptr %endb
  %nextb = add i32 %ib, 1
  %lessb = icmp slt i32 %nextb, %n
  br i1 %lessb, label %loopb, label %doneb

doneb:
  %placeb = getelementptr inbounds i8, ptr %d, i64 24
  %numb = shl i64 %at, 3
  store i64 %numb, ptr %placeb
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
  %c = alloca [3 x i64]
  %dc = alloca [3 x i64]
  %dc2 = alloca [3 x i64]
  %x = alloca double
  %dx = alloca double
  %dx2 = alloca double
  %y = alloca double
  %dy = alloca double
  %dy2 = alloca double
  store [3 x i64] zeroinitializer, ptr %c
  store [3 x i64] zeroinitializer, ptr %dc
  store [3 x i64] zeroinitializer, ptr %dc2
  %cn = getelementptr inbounds i8, ptr %c, i64 4
  store i32 2, ptr %cn
  %cat = getelementptr inbounds i8, ptr %c, i64 8
  store i64 8, ptr %cat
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

; NUMBER: Enzyme: Cannot use the custom rule of mk for several shadows at once (enzyme_width).
; NUMBER-NEXT: The augmented forward pass mk_aug copies into a shadow a number that the original does not get at the same place. If it says where the program has memory for the shadow, all shadows would share that.

; HANDLE: Enzyme: Cannot use the custom rule of mk for several shadows at once (enzyme_width).
; HANDLE: The augmented forward pass mk_aug copies into a shadow a number that the original does not get at the same place.

; LIST: Enzyme: Cannot use the custom rule of mk for several shadows at once (enzyme_width).
; LIST-NEXT: The augmented forward pass mk_aug
