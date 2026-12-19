; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,%simplifycfg)" -S | FileCheck %s

; double f(double x) {
;   auto failure = std::invalid_argument("x must be positive");
;   if (!(x > 0)) throw failure;
;   return x * x;
; }
;
; The exception is built on the differentiated path and thrown on another one.
; Its constructor and destructor run once, on the primal object only.

@.str = private unnamed_addr constant [19 x i8] c"x must be positive\00", align 1
@_ZTISt16invalid_argument = external constant ptr

declare double @__enzyme_autodiff(ptr, ...)
declare double @__enzyme_fwddiff(ptr, ...)
declare void @_ZNSt16invalid_argumentC1EPKc(ptr, ptr)
declare void @_ZNSt16invalid_argumentC1ERKS_(ptr, ptr)
declare void @_ZNSt16invalid_argumentD1Ev(ptr) nounwind
declare ptr @__cxa_allocate_exception(i64)
declare void @__cxa_throw(ptr, ptr, ptr) noreturn
declare i32 @__gxx_personality_v0(...)

define internal double @f(double %x) personality ptr @__gxx_personality_v0 {
entry:
  %failure = alloca [16 x i8], align 8
  call void @_ZNSt16invalid_argumentC1EPKc(ptr %failure, ptr @.str)
  %positive = fcmp ogt double %x, 0.000000e+00
  br i1 %positive, label %good, label %bad

bad:
  %copy = call ptr @__cxa_allocate_exception(i64 16)
  call void @_ZNSt16invalid_argumentC1ERKS_(ptr %copy, ptr %failure)
  invoke void @__cxa_throw(ptr %copy, ptr @_ZTISt16invalid_argument, ptr @_ZNSt16invalid_argumentD1Ev) noreturn
          to label %never unwind label %cleanup

cleanup:
  %lp = landingpad { ptr, i32 }
          cleanup
  call void @_ZNSt16invalid_argumentD1Ev(ptr %failure)
  resume { ptr, i32 } %lp

good:
  %square = fmul double %x, %x
  call void @_ZNSt16invalid_argumentD1Ev(ptr %failure)
  ret double %square

never:
  unreachable
}

define double @df(double %x) {
entry:
  %d = call double (ptr, ...) @__enzyme_autodiff(ptr @f, double %x)
  ret double %d
}

define double @dfwd(double %x) {
entry:
  %d = call double (ptr, ...) @__enzyme_fwddiff(ptr @f, double %x, double 1.000000e+00)
  ret double %d
}

; CHECK: define internal { double } @diffef(double %x, double %differeturn)
; CHECK: call void @_ZNSt16invalid_argumentC1EPKc(ptr %failure, ptr @.str)
; CHECK-NEXT: %positive = fcmp ogt double %x, 0.000000e+00
; CHECK: good:
; CHECK-NEXT: call void @_ZNSt16invalid_argumentD1Ev(ptr %failure)
; CHECK-NOT: call void @_ZNSt16invalid_argument
; CHECK: ret { double }

; CHECK: define internal double @fwddiffef(double %x, double %"x'")
; CHECK: call void @_ZNSt16invalid_argumentC1EPKc(ptr %failure, ptr @.str)
; CHECK-NEXT: %positive = fcmp ogt double %x, 0.000000e+00
; CHECK: good:
; CHECK-NOT: call void @_ZNSt16invalid_argumentC1
; CHECK: call void @_ZNSt16invalid_argumentD1Ev(ptr %failure)
; CHECK-NOT: call void @_ZNSt16invalid_argument
; CHECK: ret double
