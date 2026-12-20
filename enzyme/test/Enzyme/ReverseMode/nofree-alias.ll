; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,%simplifycfg)" -S | FileCheck %s

; At -O0 clang emits the complete constructor of a class as an alias of its base
; constructor. The version of @setup that frees nothing calls the version of the
; alias' function that frees nothing. An alias that the linker may replace by
; another definition has no such version.

@_ZN1AC1Ev = unnamed_addr alias void (ptr), ptr @_ZN1AC2Ev

declare double @__enzyme_autodiff(ptr, ...)
declare noalias ptr @malloc(i64)
declare void @free(ptr)

define void @_ZN1AC2Ev(ptr %this) {
entry:
  %tmp = call ptr @malloc(i64 8)
  store ptr %tmp, ptr %this, align 8
  call void @free(ptr %tmp)
  ret void
}

define void @setup(ptr %p) noinline "enzyme_inactive" {
entry:
  call void @_ZN1AC1Ev(ptr %p)
  ret void
}

define double @square(double %x, ptr %p) {
entry:
  call void @setup(ptr %p)
  %y = fmul double %x, %x
  ret double %y
}

define double @dsquare(double %x, ptr %p, ptr %dp) {
entry:
  %d = call double (ptr, ...) @__enzyme_autodiff(ptr @square, double %x, ptr %p, ptr %dp)
  ret double %d
}

; CHECK-LABEL: define internal { double } @diffesquare(
; CHECK: call void @nofree_setup(ptr %p)

; CHECK-LABEL: define internal void @nofree_setup(
; CHECK-NEXT: entry:
; CHECK-NEXT: call void @nofree__ZN1AC2Ev(ptr %p)
; CHECK-NEXT: ret void

; CHECK-LABEL: define internal void @nofree__ZN1AC2Ev(
; CHECK-NOT: call void @free
; CHECK: ret void
