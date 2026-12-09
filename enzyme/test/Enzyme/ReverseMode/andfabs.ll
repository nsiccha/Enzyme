; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s; fi

; fabs computed on the integer bits, as vectorized code does (Eigen's packet
; abs): x & 0x7FFFFFFFFFFFFFFF. Its adjoint is that of llvm.fabs.

define double @tester(double %x) {
entry:
  %cstx = bitcast double %x to i64
  %absx = and i64 %cstx, 9223372036854775807
  %csty = bitcast i64 %absx to double
  ret double %csty
}

define <2 x double> @vtester(<2 x double> %x) {
entry:
  %cstx = bitcast <2 x double> %x to <2 x i64>
  %absx = and <2 x i64> %cstx, <i64 9223372036854775807, i64 9223372036854775807>
  %csty = bitcast <2 x i64> %absx to <2 x double>
  ret <2 x double> %csty
}

define double @test_derivative(double %x) {
entry:
  %0 = tail call double (...) @__enzyme_autodiff(ptr nonnull @tester, double %x)
  ret double %0
}

define <2 x double> @vtest_derivative(<2 x double> %x) {
entry:
  %0 = tail call <2 x double> (...) @__enzyme_autodiff(ptr nonnull @vtester, <2 x double> %x)
  ret <2 x double> %0
}

declare double @__enzyme_autodiff(...)

; CHECK: define internal { double } @diffetester(double %x, double %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %0 = fcmp {{.*}}olt double %x, 0.000000e+00
; CHECK-NEXT:   %1 = {{(fsub .*double \-0.000000e\+00,|fneg .*double)}} %differeturn
; CHECK-NEXT:   %2 = select {{.*}}i1 %0, double %1, double %differeturn
; CHECK-NEXT:   %3 = insertvalue { double } undef, double %2, 0
; CHECK-NEXT:   ret { double } %3
; CHECK-NEXT: }

; CHECK: define internal { <2 x double> } @diffevtester(<2 x double> %x, <2 x double> %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %0 = fcmp {{.*}}olt <2 x double> %x, zeroinitializer
; CHECK-NEXT:   %1 = {{(fsub .*<2 x double> <double \-0.000000e\+00, double \-0.000000e\+00>,|fneg .*<2 x double>)}} %differeturn
; CHECK-NEXT:   %2 = select {{.*}}<2 x i1> %0, <2 x double> %1, <2 x double> %differeturn
; CHECK-NEXT:   %3 = insertvalue { <2 x double> } undef, <2 x double> %2, 0
; CHECK-NEXT:   ret { <2 x double> } %3
; CHECK-NEXT: }
