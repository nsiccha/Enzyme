; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -enzyme-preopt=false -enzyme -mem2reg -instsimplify -simplifycfg -S | FileCheck %s; fi
; RUN: %opt < %s %newLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s

; With runtime activity, the reverse of a function compares a pointer with its
; shadow before it reads the adjoint a store left at the shadow, and for a
; pointer argument it compares the two arguments it was called with.
;
; @square_into only writes through %out and does not capture it, so without
; runtime activity its reverse needs no primal for %out and the caller passes
; undef. With runtime activity that undef reached the comparison: once the
; reverse was inlined, or the constant argument propagated, LLVM folded
; `icmp ne undef, %"out'"` to false and the derivative was dropped without an
; error. @caller branches on the written value, so its reverse pass needs that
; value and the call is split into an augmented forward call and a reverse call
; instead of being run in the reverse pass alone.

declare double @__enzyme_autodiff(...)

define void @square_into(double* nocapture writeonly %out, double* nocapture readonly %x) noinline {
entry:
  %v = load double, double* %x, align 8
  %sq = fmul double %v, %v
  store double %sq, double* %out, align 8
  ret void
}

define double @caller(double* nocapture readonly %x) {
entry:
  %t = alloca double, align 8
  call void @square_into(double* %t, double* %x)
  %r = load double, double* %t, align 8
  %big = fcmp ogt double %r, 1.000000e+00
  br i1 %big, label %scaled, label %done

scaled:
  %r3 = fmul double %r, 3.000000e+00
  br label %done

done:
  %res = phi double [ %r3, %scaled ], [ %r, %entry ]
  ret double %res
}

define void @test(double* %x, double* %dstatic, double* %druntime) {
entry:
  %r0 = call double (...) @__enzyme_autodiff(double (double*)* @caller, metadata !"enzyme_dup", double* %x, double* %dstatic)
  %r1 = call double (...) @__enzyme_autodiff(double (double*)* @caller, metadata !"enzyme_runtime_activity", metadata !"enzyme_dup", double* %x, double* %druntime)
  ret void
}

; Static activity: the reverse of the callee compares nothing, and gets no
; primal for %out.

; CHECK-LABEL: define internal void @diffecaller(
; CHECK: call void @diffesquare_into({{double\*|ptr}} undef, {{double\*|ptr}} %"t'ipa", {{double\*|ptr}} %x, {{double\*|ptr}} %"x'"

; Runtime activity: the reverse call gets the primal the callee compares.

; CHECK-LABEL: define internal void @diffecaller.1(
; CHECK: call void @[[rev:diffesquare_into\.[0-9]+]]({{double\*|ptr}} %t, {{double\*|ptr}} %"t'ipa", {{double\*|ptr}} %x, {{double\*|ptr}} %"x'"

; CHECK: define internal void @[[rev]](
; CHECK: %[[active:.+]] = icmp ne {{double\*|ptr}} %out, %"out'"
; CHECK-NEXT: br i1 %[[active]], label %invertentry_active, label %invertentry_amerge
