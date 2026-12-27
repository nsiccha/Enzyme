; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,%simplifycfg)" -S | FileCheck %s

; Helpers of the C and C++ runtimes that unoptimized code calls: each runs once,
; on the primal values, and needs no derivative.

@type = external constant { ptr, ptr }
@vtable = internal unnamed_addr constant { [3 x ptr] } { [3 x ptr] [ptr null, ptr null, ptr @get_deleter] }, align 8
@object = internal global [8 x i8] zeroinitializer, align 8
@__dso_handle = external hidden global i8

declare double @__enzyme_fwddiff(ptr, ...)
declare i32 @strcmp(ptr, ptr)
declare i32 @__cxa_atexit(ptr, ptr, ptr)
declare ptr @_ZSt17iostream_categoryv()
declare void @destroy(ptr)
declare void @_ZNSt7__cxx1118basic_stringstreamIcSt11char_traitsIcESaIcEEC1Ev(ptr)
declare void @_ZNSt7__cxx1118basic_stringstreamIcSt11char_traitsIcESaIcEED1Ev(ptr)

define double @shared(double %x, ptr %block) {
entry:
  store ptr getelementptr inbounds ({ [3 x ptr] }, ptr @vtable, i32 0, i32 0, i32 2), ptr %block, align 8
  %y = fmul double %x, %x
  ret double %y
}

define double @dshared(double %x, ptr %block, ptr %dblock) {
entry:
  %d = call double (ptr, ...) @__enzyme_fwddiff(ptr @shared, double %x, double 1.0, ptr %block, ptr %dblock)
  ret double %d
}

; _M_get_deleter of the control block of a std::shared_ptr. Only its vtable
; reaches it, so nothing tells Enzyme that the comparison's result is a number.
define ptr @get_deleter(ptr %this, ptr %type) {
entry:
  %same = call zeroext i1 @_ZNKSt9type_infoeqERKS_(ptr %type, ptr @type)
  %r = select i1 %same, ptr %this, ptr null
  ret ptr %r
}

; bool std::type_info::operator==(const std::type_info &) const
define zeroext i1 @_ZNKSt9type_infoeqERKS_(ptr %this, ptr %other) {
entry:
  %slot = getelementptr inbounds { ptr, ptr }, ptr %this, i32 0, i32 1
  %name = load ptr, ptr %slot, align 8
  %otherslot = getelementptr inbounds { ptr, ptr }, ptr %other, i32 0, i32 1
  %othername = load ptr, ptr %otherslot, align 8
  %order = call i32 @strcmp(ptr %name, ptr %othername)
  %same = icmp eq i32 %order, 0
  ret i1 %same
}

define double @register(double %x) {
entry:
  %r = call i32 @__cxa_atexit(ptr @destroy, ptr @object, ptr @__dso_handle)
  %y = fmul double %x, %x
  ret double %y
}

define double @dregister(double %x) {
entry:
  %d = call double (ptr, ...) @__enzyme_fwddiff(ptr @register, double %x, double 1.0)
  ret double %d
}

; std::error_code make_error_code(std::io_errc)
define { i32, ptr } @make_error_code(i32 %e) {
entry:
  %code = alloca { i32, ptr }, align 8
  %category = call ptr @_ZSt17iostream_categoryv()
  store i32 %e, ptr %code, align 8
  %slot = getelementptr inbounds { i32, ptr }, ptr %code, i32 0, i32 1
  store ptr %category, ptr %slot, align 8
  %r = load { i32, ptr }, ptr %code, align 8
  ret { i32, ptr } %r
}

define double @category(double %x) {
entry:
  %code = call { i32, ptr } @make_error_code(i32 1)
  %value = extractvalue { i32, ptr } %code, 0
  %failed = icmp ne i32 %value, 0
  %square = fmul double %x, %x
  %y = select i1 %failed, double %square, double %x
  ret double %y
}

define double @dcategory(double %x) {
entry:
  %d = call double (ptr, ...) @__enzyme_fwddiff(ptr @category, double %x, double 1.0)
  ret double %d
}

define double @stream(double %x) {
entry:
  %s = alloca [392 x i8], align 8
  call void @_ZNSt7__cxx1118basic_stringstreamIcSt11char_traitsIcESaIcEEC1Ev(ptr %s)
  call void @_ZNSt7__cxx1118basic_stringstreamIcSt11char_traitsIcESaIcEED1Ev(ptr %s)
  %y = fmul double %x, %x
  ret double %y
}

define double @dstream(double %x) {
entry:
  %d = call double (ptr, ...) @__enzyme_fwddiff(ptr @stream, double %x, double 1.0)
  ret double %d
}

; CHECK-LABEL: define zeroext i1 @_ZNKSt9type_infoeqERKS_(
; CHECK: %order = call i32 @strcmp(ptr %name, ptr %othername)
; CHECK-NEXT: %same = icmp eq i32 %order, 0
; CHECK-NEXT: ret i1 %same
; What is called through a pointer returns its result and the derivative of it.
; CHECK-LABEL: define internal { ptr, ptr } @fwddiffeget_deleter(
; CHECK: %same = call zeroext i1 @_ZNKSt9type_infoeqERKS_(ptr %type, ptr @type)
; CHECK: %[[shadow:.+]] = select i1 %same, ptr %"this'", ptr null
; CHECK-NEXT: %r = select i1 %same, ptr %this, ptr null
; CHECK-NEXT: %[[first:.+]] = insertvalue { ptr, ptr } undef, ptr %r, 0
; CHECK-NEXT: %[[both:.+]] = insertvalue { ptr, ptr } %[[first]], ptr %[[shadow]], 1
; CHECK-NEXT: ret { ptr, ptr } %[[both]]

; CHECK-LABEL: define internal double @fwddifferegister(
; CHECK-NEXT: entry:
; CHECK-NEXT: %r = call i32 @__cxa_atexit(ptr @destroy, ptr @object, ptr @__dso_handle)
; CHECK-NEXT: fmul

; CHECK-LABEL: define internal double @fwddiffecategory(
; CHECK-NEXT: entry:
; CHECK-NEXT: %code = call { i32, ptr } @make_error_code(i32 1)
; CHECK-NEXT: %value = extractvalue { i32, ptr } %code, 0

; CHECK-LABEL: define internal double @fwddiffestream(
; CHECK-NEXT: entry:
; CHECK-NEXT: %s = alloca [392 x i8], align 8
; CHECK-NEXT: call void @_ZNSt7__cxx1118basic_stringstreamIcSt11char_traitsIcESaIcEEC1Ev(ptr %s)
; CHECK-NEXT: call void @_ZNSt7__cxx1118basic_stringstreamIcSt11char_traitsIcESaIcEED1Ev(ptr %s)
; CHECK-NEXT: fmul
