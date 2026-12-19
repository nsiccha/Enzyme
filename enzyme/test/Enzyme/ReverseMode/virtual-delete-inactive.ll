; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,%simplifycfg)" -S | FileCheck %s

; An inactive object that the program deletes through its virtual destructor is
; freed by that call, which stays in the primal. Reverse must not free it again,
; also where it needs the pointer for the null check of the `delete`. Where
; nothing may free the object, Reverse still does.

declare noalias ptr @_Znwm(i64)
declare void @_ZNSt7__cxx1118basic_stringstreamIcSt11char_traitsIcESaIcEEC1Ev(ptr)
declare void @init(ptr) nofree "enzyme_inactive"

define double @deleted(double %x) {
entry:
  %obj = call noalias ptr @_Znwm(i64 392)
  call void @_ZNSt7__cxx1118basic_stringstreamIcSt11char_traitsIcESaIcEEC1Ev(ptr %obj)
  %vtable = load ptr, ptr %obj, align 8
  %slot = getelementptr inbounds ptr, ptr %vtable, i64 1
  %destroy = load ptr, ptr %slot, align 8
  call void %destroy(ptr %obj)
  %y = fmul double %x, %x
  ret double %y
}

define double @leaked(double %x) {
entry:
  %obj = call noalias ptr @_Znwm(i64 392)
  call void @_ZNSt7__cxx1118basic_stringstreamIcSt11char_traitsIcESaIcEEC1Ev(ptr %obj)
  %y = fmul double %x, %x
  ret double %y
}

; As clang writes it at -O0: the pointer is in a stack slot.
define double @checked(ptr %p) {
entry:
  %slot = alloca ptr, align 8
  %obj = call noalias ptr @_Znwm(i64 392)
  call void @init(ptr %obj)
  store ptr %obj, ptr %slot, align 8
  %x = load double, ptr %p, align 8
  %o = load ptr, ptr %slot, align 8
  %null = icmp eq ptr %o, null
  br i1 %null, label %end, label %delete

delete:
  %vtable = load ptr, ptr %o, align 8
  %entry1 = getelementptr inbounds ptr, ptr %vtable, i64 1
  %destroy = load ptr, ptr %entry1, align 8
  call void %destroy(ptr %o)
  br label %end

end:
  %y = fmul double %x, %x
  ret double %y
}

; The argument of the first call is overwritten before its reverse pass, so both
; calls are differentiated in split mode.
define double @twice(ptr %p) {
entry:
  %a = call double @checked(ptr %p)
  store double %a, ptr %p, align 8
  %b = call double @checked(ptr %p)
  ret double %b
}

declare double @__enzyme_autodiff(ptr, ...)

define double @ddeleted(double %x) {
entry:
  %d = call double (ptr, ...) @__enzyme_autodiff(ptr @deleted, double %x)
  ret double %d
}

define double @dleaked(double %x) {
entry:
  %d = call double (ptr, ...) @__enzyme_autodiff(ptr @leaked, double %x)
  ret double %d
}

define void @dchecked(ptr %p, ptr %dp) {
entry:
  call double (ptr, ...) @__enzyme_autodiff(ptr @checked, ptr %p, ptr %dp)
  ret void
}

define void @dtwice(ptr %p, ptr %dp) {
entry:
  call double (ptr, ...) @__enzyme_autodiff(ptr @twice, ptr %p, ptr %dp)
  ret void
}

; CHECK: define internal { double } @diffedeleted(double %x, double %differeturn)
; CHECK: %obj = call noalias ptr @_Znwm(i64 392)
; CHECK: call void %destroy(ptr %obj)
; CHECK-NOT: call void @_ZdlPv
; CHECK: ret { double }

; CHECK: define internal { double } @diffeleaked(double %x, double %differeturn)
; CHECK: %obj = call noalias ptr @_Znwm(i64 392)
; CHECK: call void @_ZdlPv(ptr {{.*}}%obj)
; CHECK: ret { double }

; CHECK: define internal void @diffechecked(
; CHECK: %obj = call noalias ptr @_Znwm(i64 392)
; CHECK: call void %destroy(ptr %obj)
; CHECK-NOT: call void @_ZdlPv
; CHECK: ret void

; CHECK: define internal {{.*}} @augmented_checked(
; CHECK: %obj = call noalias ptr @_Znwm(i64 392)
; CHECK: call void %destroy(ptr %obj)
; CHECK-NOT: call void @_ZdlPv
; CHECK: ret {

; CHECK: define internal void @diffechecked.{{[0-9]+}}(
; CHECK-NOT: call void %destroy
; CHECK-NOT: call void @_ZdlPv
; CHECK: ret void
