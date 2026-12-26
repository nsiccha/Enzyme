; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify,preserve-nvvm-end" -S | %lli - | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;SHARED;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=SHARED; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;ORIGINAL;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=ORIGINAL; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;LEFT;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=LEFT; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;INSIDE;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=INSIDE; fi

; Rules registered from C for one shadow are called once per shadow
; (enzyme_width). The program gets the original result of the last call and the
; shadows of all. These rules keep to what that needs: the shadow of the new
; object has its own value, and shares only the weights, which the original has
; at the same place, as the shadow of a constant pointer does. The second rule
; calls the original function. Each RUN line but the first breaks one condition,
; in the first rule or by what it leaves for the second.

%obj = type { ptr, ptr, double }

@__enzyme_register_derivative_make = global [2 x ptr] [ptr @make, ptr @make_fwd]
@__enzyme_register_derivative_apply = global [2 x ptr] [ptr @apply, ptr @apply_fwd]

@weights = internal global [2 x double] [double 3.000000e+00, double 4.000000e+00]
@dweights = internal global [2 x double] zeroinitializer
@tangent = internal global double 0.000000e+00
@fmt = private unnamed_addr constant [13 x i8] c"%g | %g ; %g\00"

declare noalias ptr @malloc(i64)
declare i32 @printf(ptr, ...)
declare void @__enzyme_fwddiff(...)

define internal ptr @make(ptr noalias %x) {
entry:
  %p = call noalias ptr @malloc(i64 24)
  %v = call noalias ptr @malloc(i64 8)
  %n = load double, ptr %x
  store double %n, ptr %v
  store ptr %v, ptr %p
  %w = getelementptr inbounds %obj, ptr %p, i64 0, i32 1
  store ptr @weights, ptr %w
  ret ptr %p
}

define internal { ptr, ptr } @make_fwd(ptr noalias %x, ptr noalias %dx) {
entry:
  %p = call ptr @make(ptr %x)
  %d = call noalias ptr @malloc(i64 24)
  %dv = call noalias ptr @malloc(i64 8)
  %dn = load double, ptr %dx
  store double %dn, ptr %dv
  store ptr %dv, ptr %d
  %dw = getelementptr inbounds %obj, ptr %d, i64 0, i32 1
  store ptr @weights, ptr %dw
;SHARED;  store ptr @dweights, ptr %dw
;ORIGINAL;  %v = load ptr, ptr %p
;ORIGINAL;  store ptr %v, ptr %dw
;LEFT;  store double %dn, ptr @tangent
;INSIDE;  %t = getelementptr inbounds %obj, ptr %p, i64 0, i32 2
;INSIDE;  store double %dn, ptr %t
  %r0 = insertvalue { ptr, ptr } undef, ptr %p, 0
  %r1 = insertvalue { ptr, ptr } %r0, ptr %d, 1
  ret { ptr, ptr } %r1
}

; y = weights[1] * value
define internal void @apply(ptr noalias %p, ptr noalias %y) {
entry:
  %v = load ptr, ptr %p
  %n = load double, ptr %v
  %w = getelementptr inbounds %obj, ptr %p, i64 0, i32 1
  %a = load ptr, ptr %w
  %a1 = getelementptr inbounds double, ptr %a, i64 1
  %f = load double, ptr %a1
  %r = fmul double %n, %f
  store double %r, ptr %y
  ret void
}

define internal void @apply_fwd(ptr noalias %p, ptr noalias %dp, ptr noalias %y, ptr noalias %dy) {
entry:
  call void @apply(ptr %p, ptr %y)
  %dv = load ptr, ptr %dp
  %dn = load double, ptr %dv
  %w = getelementptr inbounds %obj, ptr %p, i64 0, i32 1
  %a = load ptr, ptr %w
  %a1 = getelementptr inbounds double, ptr %a, i64 1
  %f = load double, ptr %a1
  %r = fmul double %dn, %f
  store double %r, ptr %dy
  ret void
}

define void @f(ptr %x, ptr %y) {
entry:
  %p = call ptr @make(ptr %x)
  call void @apply(ptr %p, ptr %y)
  ret void
}

define i32 @main() {
entry:
  %x = alloca double
  %dx = alloca double
  %dx2 = alloca double
  %y = alloca double
  %dy = alloca double
  %dy2 = alloca double
  store double 2.000000e+00, ptr %x
  store double 1.000000e+00, ptr %dx
  store double 1.000000e+01, ptr %dx2
  store double 0.000000e+00, ptr %y
  store double 0.000000e+00, ptr %dy
  store double 0.000000e+00, ptr %dy2
  call void (...) @__enzyme_fwddiff(ptr @f, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr %x, ptr %dx, ptr %dx2, metadata !"enzyme_dup", ptr %y, ptr %dy, ptr %dy2)
  %a = load double, ptr %y
  %b = load double, ptr %dy
  %c = load double, ptr %dy2
  %r = call i32 (ptr, ...) @printf(ptr @fmt, double %a, double %b, double %c)
  ret i32 0
}

; CHECK: 8 | 4 ; 40

; SHARED: Enzyme: Cannot use the custom rule of make for several shadows at once (enzyme_width).
; SHARED-NEXT: The forward derivative make_fwd gives a shadow the address of the global variable dweights. All shadows would share it.
; SHARED-NEXT: Memory for a shadow can be allocated in the rule or be a part of the shadow of an argument.

; ORIGINAL: Enzyme: Cannot use the custom rule of make for several shadows at once (enzyme_width).
; ORIGINAL-NEXT: The forward derivative make_fwd gives a shadow the address of memory of the original result. The program gets the original result of the last call only.

; LEFT: Enzyme: Cannot use the custom rule of make for several shadows at once (enzyme_width).
; LEFT-NEXT: The forward derivative make_fwd leaves something in the global variable tangent that depends on the shadow. All shadows would find that of the last one there.
; LEFT-NEXT: What a pass keeps for later belongs in the tape or in a shadow, which each shadow has its own of.

; INSIDE: Enzyme: Cannot use the custom rule of make for several shadows at once (enzyme_width).
; INSIDE-NEXT: The forward derivative make_fwd leaves something in the original result that depends on the shadow. All shadows would find that of the last one there.
