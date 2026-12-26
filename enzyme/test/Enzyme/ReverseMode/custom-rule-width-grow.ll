; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify" -S | %lli | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/ptr %d, i64 0)/ptr %d, i64 1)/" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=NUMBER; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;HANDLE;//; s/store i64 %length, ptr %where, .*/store ptr %kept, ptr %where/" %s | %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify" -S | %lli | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;HANDLE;//; s/store i64 %length, ptr %where, .*/store ptr %kept, ptr %where/; s/ptr %d, i64 0)/ptr %d, i64 1)/" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=NUMBER; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;NULL;//" %s | %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify" -S | %lli | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;MOST;//; s/store i64 %length,/store i64 %most,/" %s | %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify" -S | %lli | FileCheck %s; fi

; A rule registered from C for one shadow that returns a new object is called
; once per shadow (enzyme_width). The object has the length of a list that the
; same code fills for the original and the shadow, like a std::vector: it begins
; without memory and moves to twice as much whenever it is full. So the length
; is the distance of two addresses that can be in several objects or null. It is
; the same for both. With a longer list for the shadow (the second line), it
; could say where the program has the memory for the shadow. The same holds if
; the length is stored as a pointer (HANDLE), or if the larger one of it and
; another number is (MOST). Code that never runs may read from null (NULL).

@__enzyme_register_gradient_mk = global [3 x ptr] [ptr @mk, ptr @mk_aug, ptr @mk_rev]

@text = private constant [10 x i8] c"%g %g %g\0A\00"

declare noalias ptr @malloc(i64)
declare noalias ptr @calloc(i64, i64)
declare void @free(ptr)
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
declare i64 @llvm.umax.i64(i64, i64)
declare i32 @printf(ptr, ...)
declare void @__enzyme_autodiff(...)

; The program has { i64 n, i64 values[2] }.
; The object is { x^2, the length of the list }.
define internal ptr @mk(ptr noalias %c, ptr %x) noinline {
entry:
  %p = call noalias ptr @calloc(i64 16, i64 1)
  %v = load double, ptr %x
  %r = fmul double %v, %v
  store double %r, ptr %p
  ret ptr %p
}

define internal void @fill(ptr noalias %c, ptr %o, i64 %more) alwaysinline {
entry:
  %n = load i64, ptr %c, !tbaa !4
  %m = add i64 %n, %more
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %next, %add ]
  %begin = phi ptr [ null, %entry ], [ %begin2, %add ]
  %end = phi ptr [ null, %entry ], [ %end3, %add ]
  %limit = phi ptr [ null, %entry ], [ %limit2, %add ]
  %full = icmp eq ptr %end, %limit
  br i1 %full, label %grow, label %add

grow:
  %ei = ptrtoint ptr %end to i64
  %bi = ptrtoint ptr %begin to i64
  %used = sub i64 %ei, %bi
  %twice = shl i64 %used, 1
  %bytes = add i64 %twice, 8
  %new = call noalias ptr @malloc(i64 %bytes)
  call void @llvm.memcpy.p0.p0.i64(ptr %new, ptr %begin, i64 %used, i1 false)
  call void @free(ptr %begin)
  %newend = getelementptr inbounds i8, ptr %new, i64 %used
  %newlimit = getelementptr inbounds i8, ptr %new, i64 %bytes
  br label %add

add:
  %begin2 = phi ptr [ %begin, %loop ], [ %new, %grow ]
  %end2 = phi ptr [ %end, %loop ], [ %newend, %grow ]
  %limit2 = phi ptr [ %limit, %loop ], [ %newlimit, %grow ]
  %at = and i64 %i, 1
  %from = add i64 %at, 1
  %pvalue = getelementptr inbounds i64, ptr %c, i64 %from
  %value = load i64, ptr %pvalue, !tbaa !4
  store i64 %value, ptr %end2, !tbaa !4
  %end3 = getelementptr inbounds i8, ptr %end2, i64 8
  %next = add i64 %i, 1
  %less = icmp slt i64 %next, %m
  br i1 %less, label %loop, label %done

done:
  %li = ptrtoint ptr %end3 to i64
  %fi = ptrtoint ptr %begin2 to i64
  %length = sub i64 %li, %fi
  %where = getelementptr inbounds i8, ptr %o, i64 8
;MOST;  %most = call i64 @llvm.umax.i64(i64 %length, i64 8)
;HANDLE;  %kept = inttoptr i64 %length to ptr
  store i64 %length, ptr %where, !tbaa !4
  call void @free(ptr %begin2)
  ret void
}

define internal { ptr, ptr, ptr } @mk_aug(ptr noalias %c, ptr noalias %dc, ptr %x, ptr %dx) {
entry:
  %p = call noalias ptr @calloc(i64 16, i64 1)
  %d = call noalias ptr @calloc(i64 16, i64 1)
  %v = load double, ptr %x
  %r = fmul double %v, %v
  store double %r, ptr %p
;NULL;  %same = icmp eq ptr %x, %dx
;NULL;  br i1 %same, label %never, label %go
;NULL;never:
;NULL;  %nothing = load double, ptr null
;NULL;  store double %nothing, ptr %p
;NULL;  br label %go
;NULL;go:
  call void @fill(ptr %c, ptr %p, i64 0)
  call void @fill(ptr %c, ptr %d, i64 0)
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
  %c = alloca [3 x i64]
  %dc = alloca [3 x i64]
  %dc2 = alloca [3 x i64]
  %x = alloca double
  %dx = alloca double
  %dx2 = alloca double
  %y = alloca double
  %dy = alloca double
  %dy2 = alloca double
  store [3 x i64] [i64 2, i64 8, i64 9], ptr %c
  store [3 x i64] zeroinitializer, ptr %dc
  store [3 x i64] zeroinitializer, ptr %dc2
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
!5 = !{!"long", !2, i64 0}

; CHECK: 12 12 120

; NUMBER: Enzyme: Cannot use the custom rule of mk for several shadows at once (enzyme_width).
; NUMBER-NEXT: The augmented forward pass mk_aug copies into a shadow a number that the original does not get at the same place. If it says where the program has memory for the shadow, all shadows would share that.
