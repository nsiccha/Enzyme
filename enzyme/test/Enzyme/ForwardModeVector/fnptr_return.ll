; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s; fi

; The code that calls %f does not know which function it is, and @square does not
; know who calls it. So the derivative of @square returns the value and the
; derivative, and the call takes both, also where the value is not used.

@square_pointer = private unnamed_addr constant [1 x ptr] [ptr @square]

define double @square(double %x) {
entry:
  %mul = fmul fast double %x, %x
  ret double %mul
}

define double @apply(double %x, i64 %i) {
entry:
  %slot = getelementptr inbounds [1 x ptr], ptr @square_pointer, i64 0, i64 %i
  %f = load ptr, ptr %slot, align 8
  %v = call double %f(double %x)
  ret double %v
}

define [2 x double] @derivative(double %x) {
entry:
  %d = call [2 x double] (...) @__enzyme_fwddiff(ptr @apply, metadata !"enzyme_width", i64 2, double %x, double 1.0, double 2.0, i64 0)
  ret [2 x double] %d
}

declare [2 x double] @__enzyme_fwddiff(...)

; CHECK: define internal [2 x double] @fwddiffe2apply(double %x, [2 x double] %"x'", i64 %i)
; CHECK:   %[[both:.+]] = call { double, [2 x double] } %{{.+}}(double %x, [2 x double] %"x'")
; CHECK:   %[[d:.+]] = extractvalue { double, [2 x double] } %[[both]], 1
; CHECK-NEXT:   ret [2 x double] %[[d]]

; CHECK: define internal { double, [2 x double] } @fwddiffe2square(double %x, [2 x double] %"x'")
