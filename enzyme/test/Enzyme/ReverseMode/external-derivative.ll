; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-external-derivative-attributes -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg),verify" -S | FileCheck %s
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg),verify" -S | FileCheck %s --check-prefix=OWN

; A function with the attribute enzyme_external_derivative gets its derivative
; from a provider (EnzymeExternalAugmented and EnzymeExternalGradient), in the
; form each call needs: here the provider of
; -enzyme-external-derivative-attributes, which takes the functions that the
; attributes of the callee name. The caller calls them as it calls a derivative
; it made itself, and makes none of its own.

; Split: the caller needs the value of square and overwrites what gather read,
; so each gets an augmented forward pass and a reverse pass; that of gather
; hands its reverse pass a tape.
; CHECK-LABEL: define internal { double } @diffecaller(
; CHECK: %s = call {{.*}}double @square_augmented(double %x)
; CHECK-NEXT: %g_augmented = call { double, double } @gather_augmented(ptr %p, ptr %"p'")
; CHECK-NEXT: %subcache = extractvalue { double, double } %g_augmented, 0
; CHECK-NEXT: %g = extractvalue { double, double } %g_augmented, 1
; CHECK: call void @gather_reverse(ptr %p, ptr %"p'", double %{{[0-9]+}}, double %subcache)
; CHECK-NEXT: call { double } @square_reverse(double %x, double %{{[0-9]+}})

; Combined: nothing follows the call, so one function runs accumulate and its
; reverse pass.
; CHECK-LABEL: define internal { double } @diffetail(
; CHECK: call { double } @accumulate_combined(ptr %out, ptr %"out'", double %x)

; A provider that has no derivative for a call leaves it to Enzyme.
; CHECK-LABEL: define internal { double } @diffeunprovided(
; CHECK: call { double } @diffecube(double %x, double %differeturn)

; CHECK-NOT: @diffesquare(
; CHECK-NOT: @diffegather(
; CHECK-NOT: @diffeaccumulate(

; Without a provider the attribute changes nothing.
; OWN-LABEL: define internal { double } @diffecaller(
; OWN: call {{.*}}double @augmented_square(double %x)
; OWN: call { double, double } @augmented_gather(ptr %p, ptr %"p'")
; OWN: call void @diffegather(
; OWN: call { double } @diffesquare(
; OWN-LABEL: define internal { double } @diffetail(
; OWN: call { double } @diffeaccumulate(ptr %out, ptr %"out'", double %x)

target triple = "x86_64-unknown-linux-gnu"

declare double @__enzyme_autodiff(...)

define double @square(double %x) #0 {
entry:
  %m = fmul double %x, %x
  ret double %m
}

; The reverse pass needs what gather read, and the caller overwrites it.
define double @gather(ptr %p) #1 {
entry:
  %v = load double, ptr %p
  %m = fmul double %v, %v
  ret double %m
}

define void @accumulate(ptr %out, double %x) #2 {
entry:
  %m = fmul double %x, %x
  %o = load double, ptr %out
  %a = fadd double %o, %m
  store double %a, ptr %out
  ret void
}

define double @cube(double %x) #3 {
entry:
  %m = fmul double %x, %x
  %c = fmul double %m, %x
  ret double %c
}

define double @caller(double %x, ptr %p) {
entry:
  %s = call double @square(double %x)
  %g = call double @gather(ptr %p)
  store double 0.0, ptr %p
  %r = fmul double %s, %g
  ret double %r
}

define void @tail(ptr %out, double %x) {
entry:
  call void @accumulate(ptr %out, double %x)
  ret void
}

define double @unprovided(double %x) {
entry:
  %c = call double @cube(double %x)
  ret double %c
}

define double @dcaller(double %x, ptr %p, ptr %dp) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @caller, double %x, ptr %p, ptr %dp)
  ret double %r
}

define double @dtail(ptr %out, ptr %dout, double %x) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @tail, ptr %out, ptr %dout, double %x)
  ret double %r
}

define double @dunprovided(double %x) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @unprovided, double %x)
  ret double %r
}

; What Enzyme itself would make of each callee for these calls.
declare double @square_augmented(double)
declare { double } @square_reverse(double, double)
declare { double, double } @gather_augmented(ptr, ptr)
declare void @gather_reverse(ptr, ptr, double, double)
declare { double } @accumulate_combined(ptr, ptr, double)

attributes #0 = { noinline nounwind "enzyme_external_derivative" "enzyme_external_augmented"="square_augmented" "enzyme_external_returns"="return" "enzyme_external_reverse"="square_reverse" }
attributes #1 = { noinline nounwind "enzyme_external_derivative" "enzyme_external_augmented"="gather_augmented" "enzyme_external_returns"="tape,return" "enzyme_external_reverse"="gather_reverse" }
attributes #2 = { noinline nounwind "enzyme_external_derivative" "enzyme_external_combined"="accumulate_combined" }
attributes #3 = { noinline nounwind "enzyme_external_derivative" }
