; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;ASM;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=ASM; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;STORED;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=STORED; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;TABLE;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=TABLE; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;HALVES;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=HALVES; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;SHADOW;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=SHADOW; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;LEFT;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=LEFT; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;HELPER;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=HELPER; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;ORIGINAL;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=ORIGINAL; fi

; A rule registered from C for one shadow is called once per shadow
; (enzyme_width). All augmented forward passes run before the reverse passes.
; That is right for this rule, which reads the original result back in the
; reverse pass. Each RUN line but the first adds a way in which a call can reach
; what another one wrote without using the parameter: through an address that is
; hidden or stored, or in what the augmented forward pass leaves.

@__enzyme_register_gradient_g = global [3 x ptr] [ptr @g, ptr @g_aug, ptr @g_rev]
@__enzyme_register_gradient_shift = global [3 x ptr] [ptr @shift, ptr @shift_aug, ptr @shift_rev]
@__enzyme_register_gradient_mk = global [3 x ptr] [ptr @mk, ptr @mk_aug, ptr @mk_rev]

@state = internal global double 0.000000e+00
@kept = internal global ptr null
@table = internal constant [2 x ptr] [ptr @state, ptr null]

declare noalias ptr @malloc(i64)
declare noalias ptr @calloc(i64, i64)
declare void @free(ptr)
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
declare void @llvm.memmove.p0.p0.i64(ptr, ptr, i64, i1)

; y = x^2
define internal void @g(ptr noalias %c, ptr noalias %x, ptr noalias %y) {
entry:
  %v = load double, ptr %x
  %r = fmul double %v, %v
  store double %r, ptr %y
  ret void
}

define internal void @g_aug(ptr noalias %c, ptr %dc, ptr noalias %x, ptr %dx, ptr noalias %y, ptr %dy) {
entry:
  %v = load double, ptr %x
;STORED;  store ptr %x, ptr %c
  %r = fmul double %v, %v
  store double %r, ptr %y
;ASM;  %p = call ptr asm "", "=r,0"(ptr %x) #0
;ASM;  store double 0.000000e+00, ptr %p
;STORED;  %p = load ptr, ptr %c
;STORED;  store double 0.000000e+00, ptr %p
;TABLE;  %copy = alloca [2 x ptr]
;TABLE;  call void @llvm.memcpy.p0.p0.i64(ptr %copy, ptr @table, i64 16, i1 false)
;TABLE;  %i = load i64, ptr %c
;TABLE;  %slot = getelementptr inbounds [2 x ptr], ptr %copy, i64 0, i64 %i
;TABLE;  %p = load ptr, ptr %slot
;TABLE;  %n = load double, ptr %p
;TABLE;  %n1 = fadd double %n, 1.000000e+00
;TABLE;  store double %n1, ptr %p
;HALVES;  %a = alloca ptr
;HALVES;  store ptr %x, ptr %a
;HALVES;  %m = call noalias ptr @malloc(i64 8)
;HALVES;  %a1 = getelementptr inbounds i32, ptr %a, i64 1
;HALVES;  %m1 = getelementptr inbounds i32, ptr %m, i64 1
;HALVES;  %h0 = load i32, ptr %a
;HALVES;  store i32 %h0, ptr %m
;HALVES;  %h1 = load i32, ptr %a1
;HALVES;  store i32 %h1, ptr %m1
;HALVES;  %p = load ptr, ptr %m
;HALVES;  store double 0.000000e+00, ptr %p
;SHADOW;  store ptr %y, ptr %dc
;LEFT;  store ptr %dy, ptr @kept
  ret void
}

define internal void @g_rev(ptr noalias %c, ptr %dc, ptr noalias %x, ptr %dx, ptr noalias %y, ptr %dy) {
entry:
  %g = load double, ptr %dy
;LEFT;  %from = load ptr, ptr @kept
;LEFT;  %g2 = load double, ptr %from
  store double 0.000000e+00, ptr %dy
  %r = load double, ptr %y
;SHADOW;  %p = load ptr, ptr %dc
;SHADOW;  store double 0.000000e+00, ptr %p
  %v = load double, ptr %x
  %q = fdiv double %r, %v
  %q2 = fmul double %q, 2.000000e+00
  %dg = fmul double %g, %q2
  %d = load double, ptr %dx
  %d1 = fadd double %d, %dg
  store double %d1, ptr %dx
;LEFT;  %d2 = fadd double %d1, %g2
;LEFT;  store double %d2, ptr %dx
  ret void
}

; out[1] = in[0], out[0] = 7. Only a helper that sets out[0] has a parameter
; that is __restrict, which says nothing of the copy.
define internal void @shift(ptr %out, ptr %in) {
entry:
  call void @shift_aug(ptr %out, ptr %out, ptr %in, ptr %in)
  ret void
}

define internal void @shift_aug(ptr %out, ptr %dout, ptr %in, ptr %din) {
entry:
  %out1 = getelementptr inbounds double, ptr %out, i64 1
  call void @llvm.memmove.p0.p0.i64(ptr %out1, ptr %in, i64 8, i1 false)
  call void @head(ptr %out)
  ret void
}

define internal void @head(ptr noalias %out) {
entry:
  store double 7.000000e+00, ptr %out
  ret void
}

define internal void @shift_rev(ptr %out, ptr %dout, ptr %in, ptr %din) {
entry:
  ret void
}

; An allocator. Its reverse pass gets the memory in the tape and reads it, but
; the program has filled only what the last call returned.
define internal ptr @mk(i64 %n) {
entry:
  %p = call noalias ptr @malloc(i64 %n)
  ret ptr %p
}

define internal { ptr, ptr, ptr } @mk_aug(i64 %n, i64 %dn) {
entry:
  %p = call noalias ptr @malloc(i64 %n)
  %dp = call noalias ptr @calloc(i64 %n, i64 1)
  %r0 = insertvalue { ptr, ptr, ptr } undef, ptr %p, 0
  %r1 = insertvalue { ptr, ptr, ptr } %r0, ptr %p, 1
  %r2 = insertvalue { ptr, ptr, ptr } %r1, ptr %dp, 2
  ret { ptr, ptr, ptr } %r2
}

define internal void @mk_rev(i64 %n, i64 %dn, ptr %p) {
entry:
  %v = load double, ptr %p
  store double %v, ptr @state
  call void @free(ptr %p)
  ret void
}

define void @f(ptr %c, ptr %x, ptr %y) {
entry:
  call void @g(ptr %c, ptr %x, ptr %y)
  ret void
}

define void @fshift(ptr %c, ptr %x, ptr %y) {
entry:
  call void @shift(ptr %y, ptr %x)
  ret void
}

define void @fmk(ptr %c, ptr %x, ptr %y) {
entry:
  %p = call ptr @mk(i64 8)
  %v = load double, ptr %x, !tbaa !0
  store double %v, ptr %p, !tbaa !0
  %w = load double, ptr %p, !tbaa !0
  %r = fmul double %w, %w
  store double %r, ptr %y, !tbaa !0
  ret void
}

define void @caller(ptr %c, ptr %dc, ptr %dc2, ptr %x, ptr %dx, ptr %dx2, ptr %y, ptr %dy, ptr %dy2) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr %c, ptr %dc, ptr %dc2, metadata !"enzyme_dup", ptr %x, ptr %dx, ptr %dx2, metadata !"enzyme_dup", ptr %y, ptr %dy, ptr %dy2)
;HELPER;  call void (...) @__enzyme_autodiff(ptr @fshift, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr %c, ptr %dc, ptr %dc2, metadata !"enzyme_dup", ptr %x, ptr %dx, ptr %dx2, metadata !"enzyme_dup", ptr %y, ptr %dy, ptr %dy2)
;ORIGINAL;  call void (...) @__enzyme_autodiff(ptr @fmk, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr %c, ptr %dc, ptr %dc2, metadata !"enzyme_dup", ptr %x, ptr %dx, ptr %dx2, metadata !"enzyme_dup", ptr %y, ptr %dy, ptr %dy2)
  ret void
}

declare void @__enzyme_autodiff(...)

attributes #0 = { nounwind readnone }

!0 = !{!1, !1, i64 0}
!1 = !{!"double", !2, i64 0}
!2 = !{!"omnipotent char", !3, i64 0}
!3 = !{!"C"}

; CHECK-DAG: define internal void @batchaugment_g(
; CHECK-DAG: define internal void @batchgradient_g(

; ASM: Enzyme: Cannot use the custom rule of g for several shadows at once (enzyme_width).
; ASM-NEXT: The augmented forward pass g_aug reads and writes memory through an address that Enzyme cannot trace.

; STORED: Enzyme: Cannot use the custom rule of g for several shadows at once (enzyme_width).
; STORED: The augmented forward pass g_aug reads and writes the memory of parameter 2 (x).

; TABLE: Enzyme: Cannot use the custom rule of g for several shadows at once (enzyme_width).
; TABLE-NEXT: The augmented forward pass g_aug reads and writes the global variable state.

; HALVES: Enzyme: Cannot use the custom rule of g for several shadows at once (enzyme_width).
; HALVES-NEXT: The augmented forward pass g_aug reads and writes the memory of parameter 2 (x).

; SHADOW: Enzyme: Cannot use the custom rule of g for several shadows at once (enzyme_width).
; SHADOW-NEXT: The augmented forward pass g_aug gives a shadow the address of the memory of parameter 3 (y). All shadows would share it.
; SHADOW-NEXT: Memory for a shadow can be allocated in the rule or be a part of the shadow of an argument.

; LEFT: Enzyme: Cannot use the custom rule of g for several shadows at once (enzyme_width).
; LEFT-NEXT: The augmented forward pass g_aug leaves something in the global variable kept that depends on the shadow. All shadows would find that of the last one there.
; LEFT-NEXT: What a pass keeps for later belongs in the tape or in a shadow, which each shadow has its own of.

; HELPER: Enzyme: Cannot use the custom rule of shift for several shadows at once (enzyme_width).
; HELPER-NEXT: The augmented forward pass shift_aug writes the memory of parameter 1 (out) and reads the memory of parameter 2 (in), which may overlap.

; ORIGINAL: Enzyme: Cannot use the custom rule of mk for several shadows at once (enzyme_width).
; ORIGINAL-NEXT: The reverse pass mk_rev uses memory of the original result other than to free an address in the tape. The program gets the original result of the last call only.
