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

define double @derivative(double %x) {
entry:
  %d = call double (...) @__enzyme_fwddiff(ptr @apply, double %x, double 1.0, i64 0)
  ret double %d
}

declare double @__enzyme_fwddiff(...)

; CHECK: @"_enzyme_forward_square'" = internal constant ptr @fwddiffesquare
; CHECK: define internal double @fwddiffeapply(double %x, double %"x'", i64 %i)
; CHECK:   %[[f:.+]] = load ptr, ptr %"f'ipl"
; CHECK-NEXT:   %[[both:.+]] = call { double, double } %[[f]](double %x, double %"x'")
; CHECK:   %[[d:.+]] = extractvalue { double, double } %[[both]], 1
; CHECK-NEXT:   ret double %[[d]]

; CHECK: define internal { double, double } @fwddiffesquare(double %x, double %"x'")
; CHECK:   %mul = fmul fast double %x, %x
; CHECK:   %[[r:.+]] = insertvalue { double, double } undef, double %mul, 0
; CHECK-NEXT:   %[[rd:.+]] = insertvalue { double, double } %[[r]], double %{{.+}}, 1
; CHECK-NEXT:   ret { double, double } %[[rd]]
