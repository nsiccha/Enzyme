; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=f -disable-output 2>&1 | FileCheck %s

; A function that returns a reference to a pointer to a stream is not a member of
; the stream class, although its demangled name starts with the class: it gives
; access to the memory that holds the pointer.

; std::ostream& std::ostream::flush()
declare ptr @_ZNSo5flushEv(ptr)
; std::ostream*& std::forward<std::ostream*&>(std::remove_reference<std::ostream*&>::type&)
declare ptr @_ZSt7forwardIRPSoEOT_RNSt16remove_referenceIS2_E4typeE(ptr)

define void @f(ptr %a, ptr %owner) {
entry:
  %stream = call ptr @_ZNSo5flushEv(ptr %a)
  %held = call ptr @_ZSt7forwardIRPSoEOT_RNSt16remove_referenceIS2_E4typeE(ptr %owner)
  store ptr %a, ptr %held, align 8
  ret void
}

; CHECK: %stream = call ptr @_ZNSo5flushEv(ptr %a): icv:1 ici:1
; CHECK-NEXT: %held = call ptr @_ZSt7forwardIRPSoEOT_RNSt16remove_referenceIS2_E4typeE(ptr %owner): icv:0 ici:0
