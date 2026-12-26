; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify" -S | %lli | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/ptr %c, ptr %do, i64 0/ptr %c, ptr %do, i64 1/" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=NUMBER; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;LIST;//; s/store i64 %bytes,/store ptr %list,/; s/ptr %c, ptr %o,/ptr %c, ptr %own,/; s/ptr %c, ptr %do,/ptr %c, ptr %d,/" %s | %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify" -S | %lli | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/ptr %c, ptr %do, i64 0/ptr %c, ptr %do, i64 1/; s/^;LIST;//; s/store i64 %bytes,/store ptr %list,/; s/ptr %c, ptr %o,/ptr %c, ptr %own,/; s/ptr %c, ptr %do,/ptr %c, ptr %d,/" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=COPY; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/ptr %c, ptr %do, i64 0/ptr %c, ptr %do, i64 1/; s/^;NEAR;//; s/store i64 %bytes,/store i64 %apart,/; s/ptr %c, ptr %o,/ptr %c, ptr %own,/; s/ptr %c, ptr %do,/ptr %c, ptr %d,/" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=COPY; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;BACK;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=NUMBER; fi

; A rule registered from C for one shadow that gets an object by the address of
; a pointer to it is called once per shadow (enzyme_width). The object has the
; size of a list, which is in one of two pieces of memory. The original has to
; get the same size, as it could say where the program has the memory for the
; shadow. With another one in the shadow (the second line) this is refused.
;
; Instead of the size, the objects of the rule's own can have the list, or a
; small constant as a mark that there is none (LIST). What is in the list is
; compared then, although the original has a list or the same mark. The same
; holds if they have how far the list is from there (NEAR), which leads to it.
;
; Copying the size within the object of the shadow, to where the original does
; not get it, is refused (BACK).

@__enzyme_register_gradient_mk = global [3 x ptr] [ptr @mk, ptr @mk_aug, ptr @mk_rev]

@text = private constant [10 x i8] c"%g %g %g\0A\00"

declare noalias ptr @malloc(i64)
declare noalias ptr @calloc(i64, i64)
declare void @free(ptr)
declare i32 @printf(ptr, ...)
declare void @__enzyme_autodiff(...)

; The program has { i64 n, i64 large, i64 set }, and a pointer to an object.
; An object is { x^2, the size of the list, 0 }.
define internal ptr @mk(ptr noalias %c, ptr noalias %x, ptr noalias %h) noinline {
entry:
  %own = call noalias ptr @calloc(i64 24, i64 1)
  %v = load double, ptr %x
  %r = fmul double %v, %v
  store double %r, ptr %own
  %n = load i64, ptr %c, !tbaa !4
  %o = load ptr, ptr %h, !tbaa !6
  %where = getelementptr inbounds i8, ptr %o, i64 8
  store i64 %n, ptr %where, !tbaa !4
  ret ptr %own
}

define internal void @fill(ptr noalias %c, ptr %o, i64 %more) alwaysinline {
entry:
  %n = load i64, ptr %c, !tbaa !4
  %m = add i64 %n, %more
  %clarge = getelementptr inbounds i64, ptr %c, i64 1
  %large = load i64, ptr %clarge, !tbaa !4
  %cset = getelementptr inbounds i64, ptr %c, i64 2
  %set = load i64, ptr %cset, !tbaa !4
  %is = icmp ne i64 %large, 0
  br i1 %is, label %two, label %one

one:
  %m1 = call noalias ptr @malloc(i64 100)
  %e1 = getelementptr inbounds i8, ptr %m1, i64 %m
  br label %both

two:
  %m2 = call noalias ptr @malloc(i64 200)
  %e2 = getelementptr inbounds i8, ptr %m2, i64 %m
  br label %both

both:
  %begin = phi ptr [ %m1, %one ], [ %m2, %two ]
  %end = phi ptr [ %e1, %one ], [ %e2, %two ]
  %ei = ptrtoint ptr %end to i64
  %bi = ptrtoint ptr %begin to i64
  %bytes = sub i64 %ei, %bi
;NEAR;  store i64 %m, ptr %begin, !tbaa !4
;NEAR;  %place = getelementptr inbounds i8, ptr %o, i64 8
;NEAR;  %pi = ptrtoint ptr %place to i64
;NEAR;  %apart = sub i64 %bi, %pi
;LIST;  %less = icmp slt i64 %large, %set
;LIST;  br i1 %less, label %new, label %join
;LIST;new:
;LIST;  %m3 = call noalias ptr @malloc(i64 8)
;LIST;  br label %join
;LIST;join:
;LIST;  %list = phi ptr [ inttoptr (i64 8 to ptr), %both ], [ %m3, %new ]
;LIST;  %isset = icmp ne i64 %set, 0
;LIST;  br i1 %isset, label %put, label %done
;LIST;put:
;LIST;  store i64 %m, ptr %list, !tbaa !4
;LIST;  br label %done
;LIST;done:
  %where = getelementptr inbounds i8, ptr %o, i64 8
  store i64 %bytes, ptr %where, !tbaa !4
  ret void
}

define internal { ptr, ptr, ptr } @mk_aug(ptr noalias %c, ptr noalias %dc, ptr noalias %x, ptr %dx, ptr noalias %h, ptr noalias %dh) {
entry:
  %own = call noalias ptr @calloc(i64 24, i64 1)
  %d = call noalias ptr @calloc(i64 24, i64 1)
  %v = load double, ptr %x
  %r = fmul double %v, %v
  store double %r, ptr %own
  %o = load ptr, ptr %h, !tbaa !6
  %do = load ptr, ptr %dh, !tbaa !6
  call void @fill(ptr %c, ptr %o, i64 0)
  call void @fill(ptr %c, ptr %do, i64 0)
;BACK;  %olast = getelementptr inbounds i8, ptr %o, i64 16
;BACK;  store i64 0, ptr %olast, !tbaa !4
;BACK;  %dbytes = getelementptr inbounds i8, ptr %do, i64 8
;BACK;  %again = load i64, ptr %dbytes
;BACK;  %dlast = getelementptr inbounds i8, ptr %do, i64 16
;BACK;  store i64 %again, ptr %dlast
  %r0 = insertvalue { ptr, ptr, ptr } undef, ptr %d, 0
  %r1 = insertvalue { ptr, ptr, ptr } %r0, ptr %own, 1
  %r2 = insertvalue { ptr, ptr, ptr } %r1, ptr %d, 2
  ret { ptr, ptr, ptr } %r2
}

define internal void @mk_rev(ptr noalias %c, ptr noalias %dc, ptr noalias %x, ptr %dx, ptr noalias %h, ptr noalias %dh, ptr %d) {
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
define internal void @f(ptr %c, ptr %x, ptr %y, ptr %h) {
entry:
  %own = call ptr @mk(ptr %c, ptr %x, ptr %h)
  %v = load double, ptr %own, !tbaa !0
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
  %o = alloca [3 x i64]
  %do = alloca [3 x i64]
  %do2 = alloca [3 x i64]
  %h = alloca ptr
  %dh = alloca ptr
  %dh2 = alloca ptr
  store [3 x i64] [i64 16, i64 0, i64 1], ptr %c
  store [3 x i64] zeroinitializer, ptr %dc
  store [3 x i64] zeroinitializer, ptr %dc2
  store double 2.000000e+00, ptr %x
  store double 0.000000e+00, ptr %dx
  store double 0.000000e+00, ptr %dx2
  store double 1.000000e+00, ptr %dy
  store double 1.000000e+01, ptr %dy2
  store [3 x i64] zeroinitializer, ptr %o
  store [3 x i64] zeroinitializer, ptr %do
  store [3 x i64] zeroinitializer, ptr %do2
  store ptr %o, ptr %h
  store ptr %do, ptr %dh
  store ptr %do2, ptr %dh2
  call void (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr %c, ptr %dc, ptr %dc2, metadata !"enzyme_dup", ptr %x, ptr %dx, ptr %dx2, metadata !"enzyme_dup", ptr %y, ptr %dy, ptr %dy2, metadata !"enzyme_dup", ptr %h, ptr %dh, ptr %dh2)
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
!6 = !{!7, !7, i64 0}
!7 = !{!"any pointer", !2, i64 0}

; CHECK: 12 12 120

; NUMBER: Enzyme: Cannot use the custom rule of mk for several shadows at once (enzyme_width).
; NUMBER-NEXT: The augmented forward pass mk_aug copies into a shadow a number that the original does not get at the same place. If it says where the program has memory for the shadow, all shadows would share that.

; COPY: Enzyme: Cannot use the custom rule of mk for several shadows at once (enzyme_width).
; COPY-NEXT: The augmented forward pass mk_aug copies into a shadow what can be the address of memory behind a pointer stored in parameter 1 (c), where the original does not hold the same. All shadows would share it.
