; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=f -disable-output 2>&1 | FileCheck %s

; The string comparison and the functions that return the standard library's
; error categories are inactive, and so is what they return.

declare i32 @strcmp(ptr, ptr)
declare ptr @_ZNSt3_V216generic_categoryEv()
declare ptr @_ZNSt3_V215system_categoryEv()
declare ptr @_ZSt17iostream_categoryv()
declare ptr @_ZSt15future_categoryv()
declare ptr @_ZNSt3__116generic_categoryEv()

define void @f(ptr %a, ptr %b) {
entry:
  %order = call i32 @strcmp(ptr %a, ptr %b)
  %generic = call ptr @_ZNSt3_V216generic_categoryEv()
  %system = call ptr @_ZNSt3_V215system_categoryEv()
  %iostream = call ptr @_ZSt17iostream_categoryv()
  %future = call ptr @_ZSt15future_categoryv()
  %libcxx = call ptr @_ZNSt3__116generic_categoryEv()
  ret void
}

; CHECK: %order = call i32 @strcmp(ptr %a, ptr %b): icv:1 ici:1
; CHECK-NEXT: %generic = call ptr @_ZNSt3_V216generic_categoryEv(): icv:1 ici:1
; CHECK-NEXT: %system = call ptr @_ZNSt3_V215system_categoryEv(): icv:1 ici:1
; CHECK-NEXT: %iostream = call ptr @_ZSt17iostream_categoryv(): icv:1 ici:1
; CHECK-NEXT: %future = call ptr @_ZSt15future_categoryv(): icv:1 ici:1
; CHECK-NEXT: %libcxx = call ptr @_ZNSt3__116generic_categoryEv(): icv:1 ici:1
