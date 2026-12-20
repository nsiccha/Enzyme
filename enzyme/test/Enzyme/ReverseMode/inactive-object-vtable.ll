; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,%simplifycfg)" -S | FileCheck %s

; Objects that only an inactive constructor initialises, deleted through their
; shadow's vtable: `owner` is a std::unique_ptr that Enzyme takes for active.
;
;   std::unique_ptr<std::exception> e(new std::runtime_error("x"));
;   std::unique_ptr<std::iostream> s(new std::stringstream);
;   void *p = operator new(16); setup(p); std::unique_ptr<Opaque> o((Opaque *)p);

@.str = private unnamed_addr constant [2 x i8] c"x\00", align 1
@_ZTV6Opaque = internal unnamed_addr constant { [4 x ptr] } { [4 x ptr] [ptr null, ptr null, ptr @_ZN6OpaqueD2Ev, ptr @_ZN6OpaqueD0Ev] }, align 8
@_ZTV6Closed = internal unnamed_addr constant { [4 x ptr] } { [4 x ptr] [ptr null, ptr null, ptr @_ZN6ClosedD2Ev, ptr @_ZN6ClosedD2Ev] }, align 8

declare double @__enzyme_autodiff(ptr, ...)
declare noalias nonnull ptr @_Znwm(i64)
declare void @_ZdlPv(ptr)
declare void @_ZNSt13runtime_errorC1EPKc(ptr, ptr)
declare void @_ZNSt7__cxx1118basic_stringstreamIcSt11char_traitsIcESaIcEEC1Ev(ptr)
; No derivative of this destructor can be found.
declare void @_ZN6ClosedD2Ev(ptr)

define internal void @_ZN6OpaqueD2Ev(ptr %this) {
entry:
  ret void
}

define internal void @_ZN6OpaqueD0Ev(ptr %this) {
entry:
  call void @_ZN6OpaqueD2Ev(ptr %this)
  call void @_ZdlPv(ptr %this)
  ret void
}

define internal void @_ZN6OpaqueC2Ev(ptr %this) {
entry:
  %slot = alloca ptr, align 8
  store ptr %this, ptr %slot, align 8
  %self = load ptr, ptr %slot, align 8
  store ptr getelementptr inbounds ({ [4 x ptr] }, ptr @_ZTV6Opaque, i32 0, i32 0, i32 2), ptr %self, align 8
  ret void
}

define internal ptr @placement(i64 %size, ptr %p) {
entry:
  ret ptr %p
}

define void @setup(ptr %p) noinline "enzyme_inactive" {
entry:
  %object = call ptr @placement(i64 8, ptr %p)
  call void @_ZN6OpaqueC2Ev(ptr %object)
  ret void
}

define void @setup_closed(ptr %p) noinline "enzyme_inactive" {
entry:
  store ptr getelementptr inbounds ({ [4 x ptr] }, ptr @_ZTV6Closed, i32 0, i32 0, i32 2), ptr %p, align 8
  ret void
}

; It stores the vtable pointer, as a destructor does, and frees the object.
define void @teardown(ptr %p) noinline "enzyme_inactive" {
entry:
  call void @_ZN6OpaqueC2Ev(ptr %p)
  call void @_ZdlPv(ptr %p)
  ret void
}

define internal void @delete(ptr %owner) noinline {
entry:
  %object = load ptr, ptr %owner, align 8
  %vtable = load ptr, ptr %object, align 8
  %slot = getelementptr inbounds ptr, ptr %vtable, i64 1
  %method = load ptr, ptr %slot, align 8
  call void %method(ptr %object)
  ret void
}

define double @exception(double %x) {
entry:
  %owner = alloca ptr, align 8
  %object = call noalias nonnull ptr @_Znwm(i64 16)
  call void @_ZNSt13runtime_errorC1EPKc(ptr %object, ptr @.str)
  store ptr %object, ptr %owner, align 8
  call void @delete(ptr %owner)
  %y = fmul double %x, %x
  ret double %y
}

define double @stream(double %x) {
entry:
  %owner = alloca ptr, align 8
  %object = call noalias nonnull ptr @_Znwm(i64 392)
  call void @_ZNSt7__cxx1118basic_stringstreamIcSt11char_traitsIcESaIcEEC1Ev(ptr %object)
  store ptr %object, ptr %owner, align 8
  call void @delete(ptr %owner)
  %y = fmul double %x, %x
  ret double %y
}

define double @own(double %x) {
entry:
  %owner = alloca ptr, align 8
  %object = call noalias nonnull ptr @_Znwm(i64 16)
  call void @setup(ptr %object)
  store ptr %object, ptr %owner, align 8
  call void @delete(ptr %owner)
  %y = fmul double %x, %x
  ret double %y
}

define double @closed(double %x) {
entry:
  %owner = alloca ptr, align 8
  %object = call noalias nonnull ptr @_Znwm(i64 16)
  call void @setup_closed(ptr %object)
  store ptr %object, ptr %owner, align 8
  call void @delete(ptr %owner)
  %y = fmul double %x, %x
  ret double %y
}

; A store through a select does not prove that the argument is readable.
; When %p is null, only %local is constructed.
define void @setup_optional(ptr %p) noinline "enzyme_inactive" {
entry:
  %local = alloca ptr, align 8
  %null = icmp eq ptr %p, null
  %dest = select i1 %null, ptr %local, ptr %p
  call void @_ZN6OpaqueC2Ev(ptr %dest)
  ret void
}

define double @ended(double %x, ptr %p, ptr %q) {
entry:
  call void @setup_optional(ptr %q)
  call void @teardown(ptr %p)
  %y = fmul double %x, %x
  ret double %y
}

define double @dexception(double %x) {
  %d = call double (ptr, ...) @__enzyme_autodiff(ptr @exception, double %x)
  ret double %d
}
define double @dstream(double %x) {
  %d = call double (ptr, ...) @__enzyme_autodiff(ptr @stream, double %x)
  ret double %d
}
define double @down(double %x) {
  %d = call double (ptr, ...) @__enzyme_autodiff(ptr @own, double %x)
  ret double %d
}
define double @dclosed(double %x) {
  %d = call double (ptr, ...) @__enzyme_autodiff(ptr @closed, double %x)
  ret double %d
}
define double @dended(double %x, ptr %p, ptr %dp, ptr %q, ptr %dq) {
  %d = call double (ptr, ...) @__enzyme_autodiff(ptr @ended, double %x, ptr %p, ptr %dp, ptr %q, ptr %dq)
  ret double %d
}

; CHECK: @__enzyme_inactive_exception_shadow_reverse = internal constant [6 x ptr] [ptr null, ptr null, ptr null, ptr @"_enzyme_reverse___enzyme_inactive_virtual_destructor'", ptr @"_enzyme_reverse___enzyme_inactive_virtual_deleting_destructor'", ptr @"_enzyme_reverse___enzyme_inactive_virtual_what'"]
; CHECK: @__enzyme_inactive_stream_shadow_reverse = internal constant [5 x ptr] [ptr null, ptr null, ptr null, ptr @"_enzyme_reverse___enzyme_inactive_virtual_destructor'", ptr @"_enzyme_reverse___enzyme_inactive_virtual_deleting_destructor'"]

; CHECK-LABEL: define internal { double } @diffeexception(
; CHECK: %"object'mi" = call {{.*}}ptr @_Znwm(i64 16)
; CHECK: %object = call {{.*}}ptr @_Znwm(i64 16)
; CHECK: %[[slot:.+]] = getelementptr inbounds i8, ptr %"object'mi", i64 0
; CHECK-NEXT: store ptr getelementptr inbounds ({{.*}}@__enzyme_inactive_exception_shadow_reverse{{.*}}), ptr %[[slot]], align 8
; CHECK-NEXT: call void @_ZNSt13runtime_errorC1EPKc(ptr %object, ptr @.str)
; CHECK-NEXT: store ptr %"object'mi", ptr %"owner'ipa", align 8
; CHECK-NEXT: store ptr %object, ptr %owner, align 8

; The reverse pass frees the object, so the deleting destructor only ends it.
; CHECK-LABEL: define internal ptr @augmented___enzyme_inactive_virtual_deleting_destructor(ptr nonnull %this, ptr %"this'")
; CHECK-NEXT: entry:
; CHECK-NEXT: %vtable = load ptr, ptr %this, align 8
; CHECK-NEXT: %[[slot:.+]] = getelementptr inbounds ptr, ptr %vtable, i64 0
; CHECK-NEXT: %method = load ptr, ptr %[[slot]], align 8
; CHECK-NEXT: call void %method(ptr %this)
; CHECK-NEXT: ret ptr null

; The shadow of the text that what() returns is the text.
; CHECK-LABEL: define internal { ptr, ptr, ptr } @augmented___enzyme_inactive_virtual_what(
; CHECK: %[[text:.+]] = call {{.*}}ptr %method(ptr %this)
; CHECK-NEXT: %[[primal:.+]] = getelementptr inbounds { ptr, ptr, ptr }, ptr %[[ret:.+]], i32 0, i32 1
; CHECK-NEXT: store ptr %[[text]], ptr %[[primal]], align 8
; CHECK-NEXT: %[[dual:.+]] = getelementptr inbounds { ptr, ptr, ptr }, ptr %[[ret]], i32 0, i32 2
; CHECK-NEXT: store ptr %[[text]], ptr %[[dual]], align 8

; CHECK-LABEL: define internal { double } @diffestream(
; CHECK: %"object'mi" = call {{.*}}ptr @_Znwm(i64 392)
; CHECK: %object = call {{.*}}ptr @_Znwm(i64 392)
; CHECK: %[[slot:.+]] = getelementptr inbounds i8, ptr %"object'mi", i64 0
; CHECK-NEXT: store ptr getelementptr inbounds ({{.*}}@__enzyme_inactive_stream_shadow_reverse{{.*}}), ptr %[[slot]], align 8
; CHECK-NEXT: %[[second:.+]] = getelementptr inbounds i8, ptr %"object'mi", i64 16
; CHECK-NEXT: store ptr getelementptr inbounds ({{.*}}@__enzyme_inactive_stream_shadow_reverse{{.*}}), ptr %[[second]], align 8
; CHECK-NEXT: call void @_ZNSt7__cxx1118basic_stringstreamIcSt11char_traitsIcESaIcEEC1Ev(ptr %object)
; CHECK-NEXT: store ptr %"object'mi", ptr %"owner'ipa", align 8
; CHECK-NEXT: store ptr %object, ptr %owner, align 8

; CHECK-LABEL: define internal { double } @diffeown(
; CHECK: %"object'mi" = call {{.*}}ptr @_Znwm(i64 16)
; CHECK: %object = call {{.*}}ptr @_Znwm(i64 16)
; CHECK: call void @nofree_setup(ptr %object)
; CHECK-NEXT: %vtable = load ptr, ptr %object, align 8
; CHECK-NEXT: %[[old:.+]] = load ptr, ptr %"object'mi", align 8
; CHECK-NEXT: %[[found:.+]] = icmp eq ptr %vtable, getelementptr inbounds ({{.*}}@_ZTV6Opaque, {{.*}})
; CHECK-NEXT: %[[new:.+]] = select i1 %[[found]], ptr getelementptr inbounds ({{.*}}@_ZTV6Opaque_shadow, {{.*}}), ptr %[[old]]
; CHECK-NEXT: %[[inactive:.+]] = icmp eq ptr %"object'mi", %object
; CHECK-NEXT: %[[stored:.+]] = select i1 %[[inactive]], ptr %vtable, ptr %[[new]]
; CHECK-NEXT: store ptr %[[stored]], ptr %"object'mi", align 8
; CHECK-NEXT: store ptr %"object'mi", ptr %"owner'ipa", align 8
; CHECK-NEXT: store ptr %object, ptr %owner, align 8

; The vtable has a method without a derivative.
; CHECK-LABEL: define internal { double } @diffeclosed(
; CHECK: %"object'mi" = call {{.*}}ptr @_Znwm(i64 16)
; CHECK: %object = call {{.*}}ptr @_Znwm(i64 16)
; CHECK: call void @nofree_setup_closed(ptr %object)
; CHECK-NEXT: store ptr %"object'mi", ptr %"owner'ipa", align 8
; CHECK-NEXT: store ptr %object, ptr %owner, align 8

; Neither a conditional store nor a possible free allows reading the argument.
; CHECK-LABEL: define internal { double } @diffeended(
; CHECK-NEXT: entry:
; CHECK-NEXT: call void @nofree_setup_optional(ptr %q)
; CHECK-NEXT: call void @nofree_teardown(ptr %p)
; CHECK-NEXT: fmul
