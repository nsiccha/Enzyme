; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;OVERLAP;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=OVERLAP; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;INPLACE;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=INPLACE; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;GLOBAL;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=GLOBAL; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;CONSTANT;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=CONSTANT; fi

; A rule registered from C for one shadow is called once per shadow
; (enzyme_width), and each call computes the original result again. Where a call
; could read what an earlier one wrote, that is an error.

@__enzyme_register_gradient_scaled = global [3 x ptr] [ptr @scaled, ptr @scaled_aug, ptr @scaled_rev]
@__enzyme_register_gradient_square = global [3 x ptr] [ptr @square, ptr @square_aug, ptr @square_rev]
@__enzyme_register_gradient_twice = global [3 x ptr] [ptr @twice, ptr @twice_aug, ptr @twice_rev]
@__enzyme_register_gradient_coef = global [3 x ptr] [ptr @coef, ptr @coef_aug, ptr @coef_rev]

@calls = internal global i64 0

; y = 3 x. Nothing says that x and y are different memory.
define internal void @scaled(ptr %x, ptr %y) {
entry:
  %v = load double, ptr %x
  %r = fmul double %v, 3.000000e+00
  store double %r, ptr %y
  ret void
}

define internal void @scaled_aug(ptr %x, ptr %dx, ptr %y, ptr %dy) {
entry:
  %v = load double, ptr %x
  %r = fmul double %v, 3.000000e+00
  store double %r, ptr %y
  ret void
}

define internal void @scaled_rev(ptr %x, ptr %dx, ptr %y, ptr %dy) {
entry:
  %c = load double, ptr %dy
  store double 0.000000e+00, ptr %dy
  %g = fmul double %c, 3.000000e+00
  %d = load double, ptr %dx
  %d1 = fadd double %d, %g
  store double %d1, ptr %dx
  ret void
}

; x = x^2 in place.
define internal void @square(ptr %x) {
entry:
  %v = load double, ptr %x
  %r = fmul double %v, %v
  store double %r, ptr %x
  ret void
}

define internal double @square_aug(ptr %x, ptr %dx) {
entry:
  %v = load double, ptr %x
  %r = fmul double %v, %v
  store double %r, ptr %x
  ret double %v
}

define internal void @square_rev(ptr %x, ptr %dx, double %v) {
entry:
  %d = load double, ptr %dx
  %v2 = fmul double %v, 2.000000e+00
  %d1 = fmul double %d, %v2
  store double %d1, ptr %dx
  ret void
}

; A rule that counts its calls.
define internal void @twice(ptr %x, ptr %y) {
entry:
  %v = load double, ptr %x
  %r = fmul double %v, 2.000000e+00
  store double %r, ptr %y
  ret void
}

define internal i64 @twice_aug(ptr noalias %x, ptr %dx, ptr noalias %y, ptr %dy) {
entry:
  %v = load double, ptr %x
  %r = fmul double %v, 2.000000e+00
  store double %r, ptr %y
  %n = load i64, ptr @calls
  %n1 = add i64 %n, 1
  store i64 %n1, ptr @calls
  ret i64 %n
}

define internal void @twice_rev(ptr %x, ptr %dx, ptr %y, ptr %dy, i64 %n) {
entry:
  %c = load double, ptr %dy
  store double 0.000000e+00, ptr %dy
  %g = fmul double %c, 2.000000e+00
  %d = load double, ptr %dx
  %d1 = fadd double %d, %g
  store double %d1, ptr %dx
  ret void
}

; y = c x. The reverse pass adds into the shadow of c without asking whether c
; is constant. Its shadow is then c itself, which the pass also reads.
define internal void @coef(ptr noalias %c, ptr noalias %x, ptr noalias %y) {
entry:
  %cv = load double, ptr %c
  %v = load double, ptr %x
  %r = fmul double %cv, %v
  store double %r, ptr %y
  ret void
}

define internal void @coef_aug(ptr %c, ptr %dc, ptr %x, ptr %dx, ptr %y, ptr %dy) {
entry:
  %cv = load double, ptr %c
  %v = load double, ptr %x
  %r = fmul double %cv, %v
  store double %r, ptr %y
  ret void
}

define internal void @coef_rev(ptr %c, ptr %dc, ptr %x, ptr %dx, ptr %y, ptr %dy) {
entry:
  %g = load double, ptr %dy
  store double 0.000000e+00, ptr %dy
  %v = load double, ptr %x
  %gc = fmul double %g, %v
  %d = load double, ptr %dc
  %d1 = fadd double %d, %gc
  store double %d1, ptr %dc
  %cv = load double, ptr %c
  %gx = fmul double %g, %cv
  %e = load double, ptr %dx
  %e1 = fadd double %e, %gx
  store double %e1, ptr %dx
  ret void
}

; The first call is safe, since %t is this function's own. The second uses the
; same derivative and is not.
define void @twocalls(ptr %x, ptr %y) !dbg !3 {
entry:
  %t = alloca double
  call void @scaled(ptr %x, ptr %t), !dbg !6
  call void @scaled(ptr %t, ptr %y), !dbg !7
  call void @scaled(ptr %x, ptr %y), !dbg !5
  ret void
}

define void @inplace(ptr %x) {
entry:
  call void @square(ptr %x)
  ret void
}

define void @counts(ptr %x, ptr %y) {
entry:
  call void @twice(ptr %x, ptr %y)
  ret void
}

define void @constant(ptr %c, ptr %x, ptr %y) {
entry:
  call void @coef(ptr %c, ptr %x, ptr %y)
  ret void
}

define void @caller(ptr %x, ptr %dx, ptr %dx2, ptr %y, ptr %dy, ptr %dy2, ptr %c) {
entry:
;OVERLAP;  call void (...) @__enzyme_autodiff(ptr @twocalls, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr %x, ptr %dx, ptr %dx2, metadata !"enzyme_dup", ptr %y, ptr %dy, ptr %dy2)
;INPLACE;  call void (...) @__enzyme_autodiff(ptr @inplace, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr %x, ptr %dx, ptr %dx2)
;GLOBAL;  call void (...) @__enzyme_autodiff(ptr @counts, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr %x, ptr %dx, ptr %dx2, metadata !"enzyme_dup", ptr %y, ptr %dy, ptr %dy2)
;CONSTANT;  call void (...) @__enzyme_autodiff(ptr @constant, metadata !"enzyme_width", i64 2, metadata !"enzyme_const", ptr %c, metadata !"enzyme_dup", ptr %x, ptr %dx, ptr %dx2, metadata !"enzyme_dup", ptr %y, ptr %dy, ptr %dy2)
  ret void
}

declare void @__enzyme_autodiff(...)

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2}
!0 = distinct !DICompileUnit(language: DW_LANG_C99, file: !1, producer: "", isOptimized: true, runtimeVersion: 0, emissionKind: FullDebug)
!1 = !DIFile(filename: "rule.c", directory: "/")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = distinct !DISubprogram(name: "twocalls", scope: !1, file: !1, line: 1, type: !4, spFlags: DISPFlagDefinition, unit: !0)
!4 = !DISubroutineType(types: !{null})
!5 = !DILocation(line: 12, column: 3, scope: !3)
!6 = !DILocation(line: 10, column: 3, scope: !3)
!7 = !DILocation(line: 11, column: 3, scope: !3)

; The error is at the third call.
; OVERLAP: error: rule.c:12:3: {{.*}}Enzyme: Cannot use the custom rule of scaled for several shadows at once (enzyme_width).
; OVERLAP-NEXT: The augmented forward pass scaled_aug writes the memory of parameter 2 (y) and reads the memory of parameter 1 (x), which may overlap.
; OVERLAP-NEXT: If the parameters never overlap, declare them __restrict.

; INPLACE: Enzyme: Cannot use the custom rule of square for several shadows at once (enzyme_width).
; INPLACE-NEXT: The augmented forward pass square_aug reads and writes the memory of parameter 1 (x).
; INPLACE-NEXT: A rule that overwrites its input works for one shadow at a time only. Register a version that takes all shadows at once with the text "width_<n>" behind its functions.

; GLOBAL: Enzyme: Cannot use the custom rule of twice for several shadows at once (enzyme_width).
; GLOBAL-NEXT: The augmented forward pass twice_aug reads and writes the global variable calls.

; The constant argument is invalid even for a single lane.
; CONSTANT: Enzyme: Cannot use the custom rule of coef where parameter 1 (c) points to constant memory.
; CONSTANT-SAME: the reverse pass coef_rev gets the address of c itself as dc. It writes there without a check
