; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s; fi

; An integer of fewer than 16 bits holds no derivative. The code that calls %f
; and the derivative of @scale must agree that none is passed for it.

@scale_pointer = private unnamed_addr constant [1 x ptr] [ptr @scale]

define i1 @scale(i8 signext %n, i1 zeroext %twice, ptr %x, i16 signext %k) {
entry:
  %v = load double, ptr %x, align 8
  %nf = sitofp i8 %n to double
  %m = fmul fast double %v, %nf
  store double %m, ptr %x, align 8
  ret i1 %twice
}

define double @apply(ptr %x, i64 %i) {
entry:
  %slot = getelementptr inbounds [1 x ptr], ptr @scale_pointer, i64 0, i64 %i
  %f = load ptr, ptr %slot, align 8
  %b = call i1 %f(i8 signext 3, i1 zeroext true, ptr %x, i16 signext 7)
  %v = load double, ptr %x, align 8
  %r = select i1 %b, double %v, double 0.000000e+00
  ret double %r
}

define double @derivative(ptr %x, ptr %dx) {
entry:
  %d = call double (...) @__enzyme_fwddiff(ptr @apply, metadata !"enzyme_dup", ptr %x, ptr %dx, i64 0)
  ret double %d
}

declare double @__enzyme_fwddiff(...)

; CHECK: @"_enzyme_forward_scale'" = internal constant ptr @select_fwddiffescale
; CHECK: define internal double @fwddiffeapply(ptr %x, ptr %"x'", i64 %i)
; CHECK:   %[[f:.+]] = load ptr, ptr %"f'ipl"
; CHECK-NEXT:   %[[b:.+]] = call i1 %[[f]](i8 signext 3, i1 zeroext true, ptr %x, ptr %"x'", i16 signext 7, i16 signext 7)
; CHECK:   select fast i1 %[[b]], double %"v'ipl"

; CHECK: define internal i1 @fwddiffescale(i8 signext %n, i1 zeroext %twice, ptr nocapture %x, ptr nocapture %"x'", i16 signext %k, i16 signext %"k'")
; CHECK:   ret i1 %twice
