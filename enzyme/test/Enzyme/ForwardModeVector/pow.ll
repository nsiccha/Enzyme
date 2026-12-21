; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -enzyme -enzyme-preopt=false -mem2reg -instsimplify -simplifycfg -S | FileCheck %s; fi
; RUN: %opt < %s %newLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s

%struct.Gradients = type { double, double }

; Function Attrs: nounwind
declare %struct.Gradients @__enzyme_fwddiff(double (double, double)*, ...)

; Function Attrs: noinline nounwind readnone uwtable
define double @tester(double %x, double %y) {
entry:
  %0 = tail call fast double @llvm.pow.f64(double %x, double %y)
  ret double %0
}

define %struct.Gradients @test_derivative(double %x, double %y) {
entry:
  %0 = tail call %struct.Gradients (double (double, double)*, ...) @__enzyme_fwddiff(double (double, double)* nonnull @tester, metadata !"enzyme_width", i64 2, double %x, double 1.0, double 0.0, double %y, double 0.0, double 1.0)
  ret %struct.Gradients %0
}

; Function Attrs: nounwind readnone speculatable
declare double @llvm.pow.f64(double, double)


; CHECK: define internal [2 x double] @fwddiffe2tester(double %x, [2 x double] %"x'", double %y, [2 x double] %"y'")
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[isyzero:.+]] = fcmp fast oeq double %y, 0.000000e+00
; CHECK-NEXT:   %[[ym1:.+]] = fsub fast double %y, 1.000000e+00
; CHECK-NEXT:   %[[pym1:.+]] = call fast double @llvm.pow.f64(double %x, double %[[ym1]])
; CHECK-NEXT:   %[[px:.+]] = fmul fast double %y, %[[pym1]]
; CHECK-NEXT:   %[[x0:.+]] = extractvalue [2 x double] %"x'", 0
; CHECK-NEXT:   %[[dx0:.+]] = fmul fast double %[[x0]], %[[px]]
; CHECK-NEXT:   %[[x1:.+]] = extractvalue [2 x double] %"x'", 1
; CHECK-NEXT:   %[[dx1:.+]] = fmul fast double %[[x1]], %[[px]]
; CHECK-NEXT:   %[[gdx0:.+]] = select fast i1 %[[isyzero]], double 0.000000e+00, double %[[dx0]]
; CHECK-NEXT:   %[[gdx1:.+]] = select fast i1 %[[isyzero]], double 0.000000e+00, double %[[dx1]]
; CHECK-NEXT:   %[[isxzero:.+]] = fcmp fast oeq double %x, 0.000000e+00
; CHECK-NEXT:   %[[pxy:.+]] = call fast double @llvm.pow.f64(double %x, double %y)
; CHECK-NEXT:   %[[logx:.+]] = call fast double @llvm.log.f64(double %x)
; CHECK-NEXT:   %[[py:.+]] = fmul fast double %[[pxy]], %[[logx]]
; CHECK-NEXT:   %[[gpy:.+]] = select fast i1 %[[isxzero]], double 0.000000e+00, double %[[py]]
; CHECK-NEXT:   %[[y0:.+]] = extractvalue [2 x double] %"y'", 0
; CHECK-NEXT:   %[[dy0:.+]] = fmul fast double %[[y0]], %[[gpy]]
; CHECK-NEXT:   %[[y1:.+]] = extractvalue [2 x double] %"y'", 1
; CHECK-NEXT:   %[[dy1:.+]] = fmul fast double %[[y1]], %[[gpy]]
; CHECK-NEXT:   %[[r0:.+]] = fadd fast double %[[gdx0]], %[[dy0]]
; CHECK-NEXT:   %[[v0:.+]] = insertvalue [2 x double] undef, double %[[r0]], 0
; CHECK-NEXT:   %[[r1:.+]] = fadd fast double %[[gdx1]], %[[dy1]]
; CHECK-NEXT:   %[[v1:.+]] = insertvalue [2 x double] %[[v0]], double %[[r1]], 1
; CHECK-NEXT:   ret [2 x double] %[[v1]]
; CHECK-NEXT: }
