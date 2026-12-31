; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -enzyme -early-cse -enzyme-preopt=false -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 12 ]; then %opt < %s %newLoadEnzyme -passes="enzyme,early-cse" -enzyme-preopt=false -S | FileCheck %s ; fi

declare double @fmod(double, double)

define double @tester(double %x, double %y) {
entry:
  %0 = call double @fmod(double %x, double %y)
  ret double %0
}

define double @test_derivative(double %x, double %y) {
entry:
  %0 = tail call double (double (double, double)*, ...) @__enzyme_fwddiff(double (double, double)* nonnull @tester, double %x, double 1.0, double %y, double 1.0)
  ret double %0
}

; Function Attrs: nounwind
declare double @__enzyme_fwddiff(double (double, double)*, ...)


; CHECK: define internal double @fwddiffetester(double %x, double %"x'", double %y, double %"y'") 
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[i0:.+]] = call fast double @fmod(double %x, double %y)
; CHECK-NEXT:   %[[i1:.+]] = fsub fast double %x, %[[i0]]
; CHECK-NEXT:   %[[i2:.+]] = fdiv fast double %[[i1]], %y
; CHECK-NEXT:   %[[i3:.+]] = call fast double @llvm.round.f64(double %[[i2]])
; CHECK-NEXT:   %[[i4:.+]] = {{(fsub fast double \-?0.000000e\+00,|fneg fast double)}} %[[i3]]
; CHECK-NEXT:   %[[i5:.+]] = fmul fast double %"y'", %[[i4]]
; CHECK-NEXT:   %[[i6:.+]] = fadd fast double %"x'", %[[i5]]
; CHECK-NEXT:   ret double %[[i6]]
; CHECK-NEXT: }
