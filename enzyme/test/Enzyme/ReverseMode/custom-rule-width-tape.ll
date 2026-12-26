; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify" -S -o %t.ll; fi
; RUN: if [ %llvmver -ge 15 ]; then %lli %t.ll | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;SEEN;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=SEEN; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;SCRATCH;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=SCRATCH; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;MEMBER;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=MEMBER; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;DISTANCE;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=DISTANCE; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;INTEGER;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=INTEGER; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;PASSES;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=PASSES; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;COPY;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=COPY; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;CALLS;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=CALLS; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;LATE;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=LATE; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;PLACE;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=PLACE; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;HALVES;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=HALVES; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;KEY;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=KEY; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;COUNT;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=COUNT; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;LOOP;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=LOOP; fi

; A rule registered from C for one shadow that returns new memory is called once
; per shadow (enzyme_width). The tape holds the result and its shadow. Between
; the passes the program adds to the shadow and can change the result of the last
; call. The reverse pass can free what the tape holds. Each RUN line from the
; third on adds something that would go wrong.

@__enzyme_register_gradient_mk = global [3 x ptr] [ptr @mk, ptr @mk_aug, ptr @mk_rev]

@state = internal global double 0.000000e+00
@count = private constant [3 x i8] c"%n\00"
@text = private constant [10 x i8] c"%g %g %g\0A\00"

declare noalias ptr @malloc(i64)
declare noalias ptr @calloc(i64, i64)
declare void @free(ptr)
declare i32 @printf(ptr, ...)
declare void @__enzyme_autodiff(...)

; An object { x^2, a buffer, unused }
define internal ptr @mk(ptr noalias %c, ptr %x) noinline {
entry:
  %p = call noalias ptr @malloc(i64 24)
  %v = load double, ptr %x
  %r = fmul double %v, %v
  store double %r, ptr %p
  %buf = call noalias ptr @malloc(i64 8)
  %pbuf = getelementptr inbounds i8, ptr %p, i64 8
  store ptr %buf, ptr %pbuf
  ret ptr %p
}

define internal { ptr, ptr, ptr } @mk_aug(ptr noalias %c, ptr noalias %dc, ptr %x, ptr %dx) {
entry:
  %p = call noalias ptr @malloc(i64 24)
  %v = load double, ptr %x
  %r = fmul double %v, %v
  store double %r, ptr %p
  %buf = call noalias ptr @malloc(i64 8)
  %pbuf = getelementptr inbounds i8, ptr %p, i64 8
  store ptr %buf, ptr %pbuf
  %d = call noalias ptr @calloc(i64 24, i64 1)
  %tape = call noalias ptr @malloc(i64 32)
  store ptr %p, ptr %tape
  %taped = getelementptr inbounds i8, ptr %tape, i64 8
  store ptr %d, ptr %taped
  %tapebuf = getelementptr inbounds i8, ptr %tape, i64 16
  store ptr %buf, ptr %tapebuf
;LATE;  %tape2 = getelementptr inbounds i8, ptr %tape, i64 24
;SCRATCH;  %s = load double, ptr %dx
;SCRATCH;  store double %s, ptr @state
; The original has the same number at the same place.
  %c1 = getelementptr inbounds i8, ptr %c, i64 8
  %n = load i32, ptr %c1, !tbaa !4
  %dc1 = getelementptr inbounds i8, ptr %dc, i64 8
  store i32 %n, ptr %dc1
  %dc2 = getelementptr inbounds i8, ptr %dc, i64 16
; An integer of this size can be an address, whatever its type.
;INTEGER;  %n2 = load i64, ptr %c1, !tbaa !6
;INTEGER;  store i64 %n2, ptr %dc2
; Without a type, these can be the two halves of an address.
;HALVES;  %ca = getelementptr inbounds i8, ptr %c, i64 12
;HALVES;  %dca = getelementptr inbounds i8, ptr %dc, i64 20
;HALVES;  %n3 = load i32, ptr %c1
;HALVES;  %n4 = load i32, ptr %ca
;HALVES;  store i32 %n3, ptr %dc2
;HALVES;  store i32 %n4, ptr %dca
; This writes how many bytes it has printed.
;COUNT;  %print = call i32 (ptr, ...) @printf(ptr @count, ptr %c1)
; LLVM can copy a pointer like this.
;COPY;  %c2 = getelementptr inbounds i8, ptr %c, i64 16
;COPY;  %m = load i64, ptr %c2
;COPY;  %dc5 = getelementptr inbounds i8, ptr %dc, i64 32
;COPY;  store i64 %m, ptr %dc5
; The shadow of both elements is one element, which is like the first.
;PLACE;  %s = call noalias ptr @malloc(i64 16)
;PLACE;  %sb = getelementptr inbounds i8, ptr %s, i64 8
;PLACE;  %ds = call noalias ptr @malloc(i64 8)
;PLACE;  store ptr @state, ptr %s
;PLACE;  store ptr null, ptr %sb
;PLACE;  store ptr @state, ptr %ds
;PLACE;  %c3 = getelementptr inbounds i8, ptr %c, i64 24
;PLACE;  %c4 = getelementptr inbounds i8, ptr %c, i64 32
;PLACE;  store ptr %s, ptr %c3
;PLACE;  store ptr %sb, ptr %c4
;PLACE;  %dc3 = getelementptr inbounds i8, ptr %dc, i64 24
;PLACE;  %dc4 = getelementptr inbounds i8, ptr %dc, i64 32
;PLACE;  store ptr %ds, ptr %dc3
;PLACE;  store ptr %ds, ptr %dc4
; The scratch variable is cleared, but what was computed with it stays.
;SCRATCH;  %s1 = load double, ptr @state
;SCRATCH;  store double %s1, ptr %c
;SCRATCH;  store double 0.000000e+00, ptr @state
;DISTANCE;  store ptr %p, ptr %c
; The program can use this memory after the reverse pass, too.
;LATE;  %l = call noalias ptr @calloc(i64 8, i64 1)
;LATE;  store ptr %l, ptr %dc
;LATE;  store ptr %l, ptr %tape2
; The shadow says that this memory is constant.
;PASSES;  store ptr @state, ptr %c
;PASSES;  store ptr @state, ptr %dc
;LOOP;  %bufs = alloca [2 x ptr]
;LOOP;  br label %loop
;LOOP;loop:
;LOOP;  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
;LOOP;  %b = call noalias ptr @malloc(i64 8)
;LOOP;  %bi = getelementptr inbounds [2 x ptr], ptr %bufs, i64 0, i64 %i
;LOOP;  store ptr %b, ptr %bi
;LOOP;  %next = add i64 %i, 1
;LOOP;  %more = icmp ne i64 %next, 2
;LOOP;  br i1 %more, label %loop, label %done
;LOOP;done:
; The distance of two pieces of memory that one instruction allocates.
;LOOP;  %b0 = load i64, ptr %bufs
;LOOP;  %pb1 = getelementptr inbounds i8, ptr %bufs, i64 8
;LOOP;  %b1 = load i64, ptr %pb1
;LOOP;  %by = sub i64 %b1, %b0
;LOOP;  %c3 = getelementptr inbounds i8, ptr %c, i64 24
;LOOP;  store i64 %by, ptr %c3
;LOOP;  %tape3 = getelementptr inbounds i8, ptr %tape, i64 24
;LOOP;  store i64 %b0, ptr %tape3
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
; The program has added to it since the augmented forward pass set it to 0.
;SEEN;  store double %g, ptr @state
  %v = load double, ptr %x
  %v2 = fmul double %v, 2.000000e+00
  %add = fmul double %g, %v2
  %old = load double, ptr %dx
  %new = fadd double %old, %add
  store double %new, ptr %dx
; The address of the result of the last call, less that of this call.
;DISTANCE;  %q = load ptr, ptr %c
;DISTANCE;  %qi = ptrtoint ptr %q to i64
;DISTANCE;  %pi = ptrtoint ptr %p to i64
;DISTANCE;  %by = sub i64 %qi, %pi
;DISTANCE;  %byf = sitofp i64 %by to double
;DISTANCE;  %new2 = fadd double %new, %byf
;DISTANCE;  store double %new2, ptr %dx
; The memory of this call at the distance that the last call has left.
;LOOP;  %tape3 = getelementptr inbounds i8, ptr %tape, i64 24
;LOOP;  %b0 = load ptr, ptr %tape3
;LOOP;  %c3 = getelementptr inbounds i8, ptr %c, i64 24
;LOOP;  %by = load i64, ptr %c3
;LOOP;  %b1 = getelementptr inbounds i8, ptr %b0, i64 %by
;LOOP;  %b1v = load double, ptr %b1
;LOOP;  store double %b1v, ptr %dx
; The program can have kept the address, as an integer.
;KEY;  %key = load i64, ptr %c, !tbaa !6
;KEY;  %pi = ptrtoint ptr %p to i64
;KEY;  %is = icmp eq i64 %key, %pi
;KEY;  %new2 = select i1 %is, double %new, double 0.000000e+00
;KEY;  store double %new2, ptr %dx
; That %dc is __restrict does not say that no other pointer has led there
; in the augmented forward pass.
;PASSES;  %a = load ptr, ptr %dc
;PASSES;  %w = load double, ptr %a
;PASSES;  store double %w, ptr %dx
;PASSES;  store double 0.000000e+00, ptr @state
;LATE;  %tape2 = getelementptr inbounds i8, ptr %tape, i64 24
;LATE;  %l = load ptr, ptr %tape2
;LATE;  store ptr @state, ptr %l
; That it only reads does not say that it reads only the tape itself.
;CALLS;  %r = call double @peek(ptr %tape)
;CALLS;  store double %r, ptr %dx
; The program can have replaced the member of the object that it got.
;MEMBER;  %pbuf = getelementptr inbounds i8, ptr %p, i64 8
;MEMBER;  %member = load ptr, ptr %pbuf
;MEMBER;  call void @free(ptr %member)
  %tapebuf = getelementptr inbounds i8, ptr %tape, i64 16
  %buf = load ptr, ptr %tapebuf
  call void @free(ptr %buf)
  call void @free(ptr %p)
  call void @free(ptr %d)
  call void @free(ptr %tape)
  ret void
}

;CALLS;declare double @peek(ptr nocapture readonly) nounwind readonly willreturn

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
  %c = alloca [5 x double]
  %dc = alloca [5 x double]
  %dc2 = alloca [5 x double]
  %x = alloca double
  %dx = alloca double
  %dx2 = alloca double
  %y = alloca double
  %dy = alloca double
  %dy2 = alloca double
  store [5 x double] zeroinitializer, ptr %c
  store [5 x double] zeroinitializer, ptr %dc
  store [5 x double] zeroinitializer, ptr %dc2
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
!7 = !{!"long", !2, i64 0}

; CHECK: 12 12 120

; SEEN: Enzyme: Cannot use the custom rule of mk for several shadows at once (enzyme_width).
; SEEN-NEXT: The reverse pass mk_rev leaves something in the global variable state that depends on the shadow. All shadows would find that of the last one there.

; SCRATCH: Enzyme: Cannot use the custom rule of mk for several shadows at once (enzyme_width).
; SCRATCH-NEXT: The augmented forward pass mk_aug leaves something in the memory of parameter 1 (c) that depends on the shadow. All shadows would find that of the last one there.

; MEMBER: Enzyme: Cannot use the custom rule of mk for several shadows at once (enzyme_width).
; MEMBER-NEXT: The reverse pass mk_rev uses memory of the original result other than to free an address in the tape. The program gets the original result of the last call only.

; DISTANCE: Enzyme: Cannot use the custom rule of mk for several shadows at once (enzyme_width).
; DISTANCE-NEXT: The reverse pass mk_rev uses memory of the original result other than to free an address in the tape. The program gets the original result of the last call only.

; INTEGER: Enzyme: Cannot use the custom rule of mk for several shadows at once (enzyme_width).
; INTEGER-NEXT: The augmented forward pass mk_aug copies into a shadow what can be the address of memory behind a pointer stored in parameter 1 (c), where the original does not hold the same. All shadows would share it.

; PASSES: Enzyme: Cannot use the custom rule of mk for several shadows at once (enzyme_width).
; PASSES-NEXT: The reverse pass mk_rev reads and writes the global variable state.

; COPY: Enzyme: Cannot use the custom rule of mk for several shadows at once (enzyme_width).
; COPY-NEXT: The augmented forward pass mk_aug copies into a shadow what can be the address of memory behind a pointer stored in parameter 1 (c), where the original does not hold the same. All shadows would share it.

; CALLS: Enzyme: Cannot use the custom rule of mk for several shadows at once (enzyme_width).
; CALLS-NEXT: The reverse pass mk_rev reads and writes memory in the function peek, which Enzyme cannot see into.

; LATE: Enzyme: Cannot use the custom rule of mk for several shadows at once (enzyme_width).
; LATE-NEXT: The reverse pass mk_rev gives a shadow the address of the global variable state. All shadows would share it.

; PLACE: Enzyme: Cannot use the custom rule of mk for several shadows at once (enzyme_width).
; PLACE-NEXT: The augmented forward pass mk_aug gives a shadow the address of the global variable state. All shadows would share it.

; HALVES: Enzyme: Cannot use the custom rule of mk for several shadows at once (enzyme_width).
; HALVES-NEXT: The augmented forward pass mk_aug copies into a shadow what can be the address of memory behind a pointer stored in parameter 1 (c), where the original does not hold the same. All shadows would share it.

; KEY: Enzyme: Cannot use the custom rule of mk for several shadows at once (enzyme_width).
; KEY-NEXT: The reverse pass mk_rev uses memory of the original result other than to free an address in the tape. The program gets the original result of the last call only.

; COUNT: Enzyme: Cannot use the custom rule of mk for several shadows at once (enzyme_width).
; COUNT-NEXT: The augmented forward pass mk_aug reads and writes memory in the function printf, which Enzyme cannot see into.

; LOOP: Enzyme: Cannot use the custom rule of mk for several shadows at once (enzyme_width).
; LOOP-NEXT: The reverse pass mk_rev uses memory of the original result other than to free an address in the tape. The program gets the original result of the last call only.
