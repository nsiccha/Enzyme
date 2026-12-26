; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify" -S -o %t.ll; fi
; RUN: if [ %llvmver -ge 15 ]; then %lli %t.ll | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/ptrtoint ptr %enda to i64/ptrtoint ptr %ma to i64/" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=NUMBER; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;SUM;//; s/i64 %countb, ptr %whereb/i64 %addedb, ptr %whereb/; s/ptrtoint ptr %enda to i64/ptrtoint ptr %ma to i64/" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=NUMBER; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;EITHER;//; s/i64 %countb, ptr %whereb/i64 %eitherb, ptr %whereb/; s/i64 %counta, ptr %wherea/i64 0, ptr %wherea/" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=NUMBER; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;TEST;//; s/i64 %count\(.\), ptr %where/i64 %num\1, ptr %where/" %s | %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify" -S | %lli | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;TEST;//; s/i64 %count\(.\), ptr %where/i64 %num\1, ptr %where/; s/icmp eq ptr %enda, %ma/icmp ne ptr %enda, %ma/" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=NUMBER; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;BOTH;//; s/i64 %count\(.\), ptr %where/i64 %both\1, ptr %where/" %s | %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify" -S | %lli | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;BOTH;//; s/i64 %count\(.\), ptr %where/i64 %both\1, ptr %where/; s/i1 %is, i1 %more, i1 false ; a/i1 %is, i1 true, i1 %more/" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=NUMBER; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;ODD;//; s/i64 %countb, ptr %whereb/i64 %oddb, ptr %whereb/; s/ptrtoint ptr %enda to i64/ptrtoint ptr %ma to i64/" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=NUMBER; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;LOW;//; s/i64 %countb, ptr %whereb/i64 %lowb, ptr %whereb/; s/ptrtoint ptr %enda to i64/ptrtoint ptr %ma to i64/" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=NUMBER; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;MASK;//; s/i64 %countb, ptr %whereb/ptr %maskb, ptr %whereb/; s/ptrtoint ptr %enda to i64/ptrtoint ptr %ma to i64/" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=NUMBER; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;HANDLE;//; s/i64 %countb, ptr %whereb/ptr %handleb, ptr %whereb/; s/ptrtoint ptr %enda to i64/ptrtoint ptr %ma to i64/" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=NUMBER; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;HANDLE;//; s/i64 %count\(.\), ptr %where/ptr %handle\1, ptr %where/" %s | %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify" -S | %lli | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;MARK;//; s/i64 %countb, ptr %whereb/ptr %markb, ptr %whereb/; s/i64 %counta, ptr %wherea/ptr null, ptr %wherea/" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=NUMBER; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;MARK;//; s/i64 %count\(.\), ptr %where/ptr %mark\1, ptr %where/" %s | %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify" -S | %lli | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;MOVED;//; s/i64 %countb, ptr %whereb/i64 %firstb, ptr %whereb/; s/i64 %counta, ptr %wherea/i64 0, ptr %wherea/" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=NUMBER; fi

; A rule registered from C for one shadow that returns a new object is called
; once per shadow (enzyme_width). The object has a list of its own and a number,
; which the original has to get as well if it depends on the program. The size
; of the list does, as the end is moved on in a loop: also as the sum of two
; sizes (SUM, and ODD as LLVM writes it), as a pointer (HANDLE), and if there is
; the address of the list on another way (EITHER). Whether the list is empty
; does as well (TEST), a number that needs two tests, which LLVM can merge
; (BOTH), a small constant that is stored as a pointer in some calls (MARK),
; the lowest bits of the end (LOW, MASK), and a number in a list that realloc has
; enlarged (MOVED).

@__enzyme_register_gradient_mk = global [3 x ptr] [ptr @mk, ptr @mk_aug, ptr @mk_rev]

@text = private constant [10 x i8] c"%g %g %g\0A\00"

declare noalias ptr @malloc(i64)
declare noalias ptr @calloc(i64, i64)
declare void @free(ptr)
declare ptr @realloc(ptr, i64)
declare ptr @llvm.ptrmask.p0.i64(ptr, i64)
declare i32 @printf(ptr, ...)
declare void @__enzyme_autodiff(...)

; The program has { int flag, int n, int at }.
; The object is { x^2, the list, a number }.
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
  %p = call noalias ptr @calloc(i64 24, i64 1)
  %d = call noalias ptr @calloc(i64 24, i64 1)
  %v = load double, ptr %x
  %r = fmul double %v, %v
  store double %r, ptr %p
  %flag = load i32, ptr %c, !tbaa !4
  %is = icmp ne i32 %flag, 0
  %more = icmp sgt i32 %flag, 5
  %cn = getelementptr inbounds i8, ptr %c, i64 4
  %n = load i32, ptr %cn, !tbaa !4
  %any = icmp sgt i32 %n, 0
  %cat = getelementptr inbounds i8, ptr %c, i64 8
  %at.int = load i32, ptr %cat, !tbaa !4
  %at = sext i32 %at.int to i64
  %ma = call noalias ptr @malloc(i64 64)
  %dataa = getelementptr inbounds i8, ptr %p, i64 8
  store ptr %ma, ptr %dataa
  br i1 %any, label %loopa, label %donea

loopa:
  %ia = phi i32 [ 0, %entry ], [ %nexta, %loopa ]
  %ea = phi ptr [ %ma, %entry ], [ %fa, %loopa ]
  %fa = getelementptr inbounds double, ptr %ea, i64 1
  %nexta = add i32 %ia, 1
  %lessa = icmp slt i32 %nexta, %n
  br i1 %lessa, label %loopa, label %donea

donea:
  %enda = phi ptr [ %ma, %entry ], [ %fa, %loopa ]
  %wherea = getelementptr inbounds i8, ptr %p, i64 16
  %eia = ptrtoint ptr %enda to i64
  %bia = ptrtoint ptr %ma to i64
  %counta = sub i64 %eia, %bia
;TEST;  %emptya = icmp eq ptr %enda, %ma
;TEST;  %numa = select i1 %emptya, i64 %at, i64 0
;BOTH;  %twoa = select i1 %is, i1 %more, i1 false ; a
;BOTH;  %botha = select i1 %twoa, i64 %at, i64 0
;HANDLE;  %handlea = inttoptr i64 %counta to ptr
;MARK;  %marka = select i1 %is, ptr inttoptr (i64 8 to ptr), ptr null
;MOVED;  %olda = call noalias ptr @malloc(i64 8)
;MOVED;  store i64 %at, ptr %olda
;MOVED;  %moveda = call ptr @realloc(ptr %olda, i64 64)
;MOVED;  %firsta = load i64, ptr %moveda
;MOVED;  call void @free(ptr %moveda)
  store i64 %counta, ptr %wherea
  %mb = call noalias ptr @malloc(i64 64)
  %datab = getelementptr inbounds i8, ptr %d, i64 8
  store ptr %mb, ptr %datab
  br i1 %any, label %loopb, label %doneb

loopb:
  %ib = phi i32 [ 0, %donea ], [ %nextb, %loopb ]
  %eb = phi ptr [ %mb, %donea ], [ %fb, %loopb ]
  %fb = getelementptr inbounds double, ptr %eb, i64 1
  %nextb = add i32 %ib, 1
  %lessb = icmp slt i32 %nextb, %n
  br i1 %lessb, label %loopb, label %doneb

doneb:
  %endb = phi ptr [ %mb, %donea ], [ %fb, %loopb ]
  %whereb = getelementptr inbounds i8, ptr %d, i64 16
  %eib = ptrtoint ptr %endb to i64
  %bib = ptrtoint ptr %mb to i64
  %countb = sub i64 %eib, %bib
;TEST;  %emptyb = icmp eq ptr %endb, %mb
;TEST;  %numb = select i1 %emptyb, i64 %at, i64 0
;BOTH;  %twob = select i1 %is, i1 %more, i1 false ; b
;BOTH;  %bothb = select i1 %twob, i64 %at, i64 0
;HANDLE;  %handleb = inttoptr i64 %countb to ptr
;MARK;  %markb = select i1 %is, ptr inttoptr (i64 8 to ptr), ptr null
;MOVED;  %oldb = call noalias ptr @malloc(i64 8)
;MOVED;  store i64 %at, ptr %oldb
;MOVED;  %movedb = call ptr @realloc(ptr %oldb, i64 64)
;MOVED;  %firstb = load i64, ptr %movedb
;MOVED;  call void @free(ptr %movedb)
;SUM;  %endsb = add i64 %eib, %eib
;SUM;  %beginsb = shl i64 %bib, 1
;SUM;  %addedb = sub i64 %endsb, %beginsb
;ODD;  %beginsb = shl i64 %bib, 1
;ODD;  %restb = sub i64 %eib, %beginsb
;ODD;  %oddb = add i64 %restb, %eib
;LOW;  %lowb = and i64 %eib, 15
;MASK;  %maskb = call ptr @llvm.ptrmask.p0.i64(ptr %endb, i64 15)
;EITHER;  %eitherb = select i1 %is, i64 8, i64 %bib
  store i64 %countb, ptr %whereb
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
