; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s; fi

; A registered rule takes a shadow with each integer. The code that calls %f
; passes none for an i8, and the rule must still be used.

@scale_pointer = private unnamed_addr constant [1 x ptr] [ptr @scale]

define void @scale(i8 signext %n, ptr %x) !enzyme_derivative !0 {
entry:
  %v = load double, ptr %x, align 8
  %nf = sitofp i8 %n to double
  %m = fmul fast double %v, %nf
  store double %m, ptr %x, align 8
  ret void
}

declare void @scale_rule(i8 signext, i8 signext, ptr, ptr)

define double @apply(ptr %x, i64 %i) {
entry:
  %slot = getelementptr inbounds [1 x ptr], ptr @scale_pointer, i64 0, i64 %i
  %f = load ptr, ptr %slot, align 8
  call void %f(i8 signext 3, ptr %x)
  %v = load double, ptr %x, align 8
  ret double %v
}

define double @derivative(ptr %x, ptr %dx) {
entry:
  %d = call double (...) @__enzyme_fwddiff(ptr @apply, metadata !"enzyme_dup", ptr %x, ptr %dx, i64 0)
  ret double %d
}

declare double @__enzyme_fwddiff(...)

!0 = !{ptr @scale_rule}

; CHECK: @"_enzyme_forward_scale'" = internal constant ptr @select_fixderivative_scale
; CHECK: define internal double @fwddiffeapply(ptr %x, ptr %"x'", i64 %i)
; CHECK:   call void %{{.+}}(i8 signext 3, ptr %x, ptr %"x'")

; CHECK: define internal void @fixderivative_scale(i8 signext %n, ptr %x, ptr %"x'")
; CHECK:   call void @scale_rule(i8 signext %n, i8 signext %n, ptr %x, ptr %"x'")
