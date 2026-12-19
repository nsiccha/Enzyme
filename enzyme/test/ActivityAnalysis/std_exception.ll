; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=foo -S | FileCheck %s

; The members of the standard exception classes touch no active data, under
; libstdc++'s names and libc++'s. A program's own exception class may hold
; active data, and std::exception_ptr may hold such an exception. A deleting
; destructor (D0) also frees the object, so it is not taken for the others.

declare void @_ZNSt16invalid_argumentC1EPKc(ptr, ptr)
declare void @_ZNSt11logic_errorC2ERKS_(ptr, ptr)
declare void @_ZNSt11logic_errorC2EOS_(ptr, ptr)
declare void @_ZNSt13runtime_errorC1ERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEE(ptr, ptr)
declare ptr @_ZNSt13runtime_erroraSERKS_(ptr, ptr)
declare ptr @_ZNKSt13runtime_error4whatEv(ptr)
declare void @_ZNSt9bad_allocD1Ev(ptr)
declare void @_ZNSt16invalid_argumentD1Ev(ptr)
declare void @_ZNSt16invalid_argumentC1B8ne210000EPKc(ptr, ptr)
declare void @_ZNSt3__112system_errorC1ENS_10error_codeEPKc(ptr, i32, ptr, ptr)
declare void @_ZNSt8ios_base7failureB5cxx11D1Ev(ptr)
declare void @_ZNSt3__18ios_base7failureD1Ev(ptr)
declare void @_ZNSt10filesystem7__cxx1116filesystem_errorD1Ev(ptr)
declare void @_ZNSt3__14__fs10filesystem16filesystem_errorD1Ev(ptr)
declare void @_ZNSt15__exception_ptr13exception_ptrC1ERKS0_(ptr, ptr)
declare void @_ZNSt13runtime_errorD0Ev(ptr)
declare void @_ZN7FailureC1Ed(ptr, double)

define double @foo(double %x, ptr %text, ptr %gone) {
entry:
  %e = alloca [64 x i8], align 8
  %o = alloca [64 x i8], align 8
  %p = alloca [64 x i8], align 8
  %q = alloca [64 x i8], align 8
  %own = alloca [64 x i8], align 8
  call void @_ZNSt16invalid_argumentC1EPKc(ptr %e, ptr %text)
  call void @_ZNSt11logic_errorC2ERKS_(ptr %o, ptr %e)
  call void @_ZNSt11logic_errorC2EOS_(ptr %o, ptr %e)
  call void @_ZNSt13runtime_errorC1ERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEE(ptr %o, ptr %text)
  %a = call ptr @_ZNSt13runtime_erroraSERKS_(ptr %o, ptr %e)
  %w = call ptr @_ZNKSt13runtime_error4whatEv(ptr %o)
  call void @_ZNSt9bad_allocD1Ev(ptr %o)
  call void @_ZNSt16invalid_argumentD1Ev(ptr %e)
  call void @_ZNSt16invalid_argumentC1B8ne210000EPKc(ptr %e, ptr %text)
  call void @_ZNSt3__112system_errorC1ENS_10error_codeEPKc(ptr %e, i32 1, ptr %text, ptr %text)
  call void @_ZNSt8ios_base7failureB5cxx11D1Ev(ptr %e)
  call void @_ZNSt3__18ios_base7failureD1Ev(ptr %e)
  call void @_ZNSt10filesystem7__cxx1116filesystem_errorD1Ev(ptr %e)
  call void @_ZNSt3__14__fs10filesystem16filesystem_errorD1Ev(ptr %e)
  call void @_ZNSt15__exception_ptr13exception_ptrC1ERKS0_(ptr %p, ptr %q)
  call void @_ZNSt13runtime_errorD0Ev(ptr %gone)
  call void @_ZN7FailureC1Ed(ptr %own, double %x)
  %y = fmul double %x, %x
  ret double %y
}

; CHECK: entry
; CHECK-NEXT:   %e = alloca [64 x i8], align 8: icv:1 ici:1
; CHECK-NEXT:   %o = alloca [64 x i8], align 8: icv:1 ici:1
; CHECK:   call void @_ZNSt16invalid_argumentC1EPKc(ptr %e, ptr %text): icv:1 ici:1
; CHECK-NEXT:   call void @_ZNSt11logic_errorC2ERKS_(ptr %o, ptr %e): icv:1 ici:1
; CHECK-NEXT:   call void @_ZNSt11logic_errorC2EOS_(ptr %o, ptr %e): icv:1 ici:1
; CHECK-NEXT:   call void @_ZNSt13runtime_errorC1ERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEE(ptr %o, ptr %text): icv:1 ici:1
; CHECK-NEXT:   %a = call ptr @_ZNSt13runtime_erroraSERKS_(ptr %o, ptr %e): icv:1 ici:1
; CHECK-NEXT:   %w = call ptr @_ZNKSt13runtime_error4whatEv(ptr %o): icv:1 ici:1
; CHECK-NEXT:   call void @_ZNSt9bad_allocD1Ev(ptr %o): icv:1 ici:1
; CHECK-NEXT:   call void @_ZNSt16invalid_argumentD1Ev(ptr %e): icv:1 ici:1
; CHECK-NEXT:   call void @_ZNSt16invalid_argumentC1B8ne210000EPKc(ptr %e, ptr %text): icv:1 ici:1
; CHECK-NEXT:   call void @_ZNSt3__112system_errorC1ENS_10error_codeEPKc(ptr %e, i32 1, ptr %text, ptr %text): icv:1 ici:1
; CHECK-NEXT:   call void @_ZNSt8ios_base7failureB5cxx11D1Ev(ptr %e): icv:1 ici:1
; CHECK-NEXT:   call void @_ZNSt3__18ios_base7failureD1Ev(ptr %e): icv:1 ici:1
; CHECK-NEXT:   call void @_ZNSt10filesystem7__cxx1116filesystem_errorD1Ev(ptr %e): icv:1 ici:1
; CHECK-NEXT:   call void @_ZNSt3__14__fs10filesystem16filesystem_errorD1Ev(ptr %e): icv:1 ici:1
; CHECK-NEXT:   call void @_ZNSt15__exception_ptr13exception_ptrC1ERKS0_(ptr %p, ptr %q): icv:{{[01]}} ici:0
; CHECK-NEXT:   call void @_ZNSt13runtime_errorD0Ev(ptr %gone): icv:{{[01]}} ici:0
; CHECK-NEXT:   call void @_ZN7FailureC1Ed(ptr %own, double %x): icv:{{[01]}} ici:0
