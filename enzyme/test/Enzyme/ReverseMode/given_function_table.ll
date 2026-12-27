; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S 2>&1 | FileCheck %s; fi

; Another file defines the table @calls, and the program says where the
; derivatives of its functions are. Only one of the structs in @structs is
; unknown, so the program works if it calls the other one. That is a warning.

@calls = external constant [2 x ptr], !enzyme_shadow !0
@dcalls = external constant [2 x ptr]
@known = private constant { double, ptr } { double 1.000000e+00, ptr @square }
@unknown = external constant { double, ptr }
@structs = private constant [2 x ptr] [ptr @known, ptr @unknown]

define void @through(ptr %x, i64 %i) {
entry:
  %slot = getelementptr inbounds [2 x ptr], ptr @calls, i64 0, i64 %i
  %f = load ptr, ptr %slot, align 8
  call void %f(ptr %x)
  ret void
}

; The structs in the table are defined in another file.
define void @through_structs(ptr %x, i64 %i) {
entry:
  %slot = getelementptr inbounds [2 x ptr], ptr @structs, i64 0, i64 %i
  %s = load ptr, ptr %slot, align 8
  %fp = getelementptr inbounds { double, ptr }, ptr %s, i64 0, i32 1
  %f = load ptr, ptr %fp, align 8
  call void %f(ptr %x)
  ret void
}

define internal void @square(ptr %t) {
entry:
  %v = load double, ptr %t, align 8
  %m = fmul double %v, %v
  store double %m, ptr %t, align 8
  ret void
}

define void @derivatives(ptr %x, ptr %dx, i64 %i) {
entry:
  call void (...) @__enzyme_autodiff(ptr @through, metadata !"enzyme_dup", ptr %x, ptr %dx, i64 %i)
  call void (...) @__enzyme_autodiff(ptr @through_structs, metadata !"enzyme_dup", ptr %x, ptr %dx, i64 %i)
  ret void
}

declare void @__enzyme_autodiff(...)

!0 = !{ptr @dcalls}

; CHECK-NOT: No derivative available
; CHECK: warning: {{.*}}The derivative of this call crashes if it calls a function from "unknown", because another file defines that constant:   call void %f(ptr %x)
; CHECK-NOT: No derivative available

; CHECK: define internal void @diffethrough(ptr %x, ptr %"x'", i64 %i)
; CHECK: getelementptr inbounds [2 x ptr], ptr @dcalls, i64 0, i64 %i
