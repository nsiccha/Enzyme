; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-julia-addr-load -passes="enzyme" -S | FileCheck %s; fi

; Reduced from Enzyme.jl on Julia 1.10:
;   dispatch(v) = (a = v[1]; push!(Ref{Any}(v)[], 0.0); a * a)
; differentiated in split mode, here because @julia_top multiplies the results
; of the functions it calls.
;
; Julia calls most runtime functions through @julia.call, whose first argument
; is the function. @ijl_apply_generic may run any code, so also a push!, as in
; julia_array_grow_shadow_address_callee.ll. The augmented primal of
; @julia_dispatch therefore keeps the address of the shadow's storage in the
; tape. It counted as a call of @julia.call, which resizes nothing, and the
; reverse function read the address of the storage that the reverse of the
; push! frees. A builtin function such as @jl_f_isdefined runs no other code:
; the reverse function of @julia_builtin reloads the shadow pointer.
source_filename = "start"
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128-ni:10:11:12:13"
target triple = "x86_64-linux-gnu"

declare ptr addrspace(10) @julia.call(ptr, ptr addrspace(10), ...) #2

declare ptr addrspace(10) @ijl_apply_generic(ptr addrspace(10), ptr, i32)

declare ptr addrspace(10) @jl_f_isdefined(ptr addrspace(10), ptr, i32)

declare double @__enzyme_autodiff(...)

define double @dtop(ptr addrspace(10) %x, ptr addrspace(10) %dx) {
  %r = call double (...) @__enzyme_autodiff(ptr @julia_top, metadata !"enzyme_dup", ptr addrspace(10) %x, ptr addrspace(10) %dx)
  ret double %r
}

define double @julia_top(ptr addrspace(10) %x) {
  %d = call fastcc double @julia_dispatch(ptr addrspace(10) %x)
  %b = call fastcc double @julia_builtin(ptr addrspace(10) %x)
  %r = fmul double %d, %b
  ret double %r
}

; Function Attrs: noinline
define internal fastcc double @julia_dispatch(ptr addrspace(10) nocapture nofree noundef nonnull align 16 dereferenceable(40) "enzyme_type"="{[-1]:Pointer, [-1,0]:Pointer, [-1,0,-1]:Float@double, [-1,8]:Integer, [-1,9]:Integer, [-1,10]:Integer, [-1,11]:Integer, [-1,12]:Integer, [-1,13]:Integer, [-1,14]:Integer, [-1,15]:Integer, [-1,16]:Integer, [-1,17]:Integer, [-1,18]:Integer, [-1,19]:Integer, [-1,20]:Integer, [-1,21]:Integer, [-1,22]:Integer, [-1,23]:Integer, [-1,24]:Integer, [-1,25]:Integer, [-1,26]:Integer, [-1,27]:Integer, [-1,28]:Integer, [-1,29]:Integer, [-1,30]:Integer, [-1,31]:Integer, [-1,32]:Integer, [-1,33]:Integer, [-1,34]:Integer, [-1,35]:Integer, [-1,36]:Integer, [-1,37]:Integer, [-1,38]:Integer, [-1,39]:Integer}" %x) unnamed_addr #0 {
top:
  %v1 = addrspacecast ptr addrspace(10) %x to ptr addrspace(11)
  %arrayptr = load ptr addrspace(13), ptr addrspace(11) %v1, align 16, !tbaa !0, !enzyme_type !5
  %first = load double, ptr addrspace(13) %arrayptr, align 8, !tbaa !8, !enzyme_type !11
  %r = call ptr addrspace(10) (ptr, ptr addrspace(10), ...) @julia.call(ptr @ijl_apply_generic, ptr addrspace(10) null, ptr addrspace(10) %x) #1
  %sq = fmul double %first, %first
  ret double %sq
}

; Function Attrs: noinline
define internal fastcc double @julia_builtin(ptr addrspace(10) nocapture nofree noundef nonnull align 16 dereferenceable(40) "enzyme_type"="{[-1]:Pointer, [-1,0]:Pointer, [-1,0,-1]:Float@double, [-1,8]:Integer, [-1,9]:Integer, [-1,10]:Integer, [-1,11]:Integer, [-1,12]:Integer, [-1,13]:Integer, [-1,14]:Integer, [-1,15]:Integer, [-1,16]:Integer, [-1,17]:Integer, [-1,18]:Integer, [-1,19]:Integer, [-1,20]:Integer, [-1,21]:Integer, [-1,22]:Integer, [-1,23]:Integer, [-1,24]:Integer, [-1,25]:Integer, [-1,26]:Integer, [-1,27]:Integer, [-1,28]:Integer, [-1,29]:Integer, [-1,30]:Integer, [-1,31]:Integer, [-1,32]:Integer, [-1,33]:Integer, [-1,34]:Integer, [-1,35]:Integer, [-1,36]:Integer, [-1,37]:Integer, [-1,38]:Integer, [-1,39]:Integer}" %x) unnamed_addr #0 {
top:
  %v1 = addrspacecast ptr addrspace(10) %x to ptr addrspace(11)
  %arrayptr = load ptr addrspace(13), ptr addrspace(11) %v1, align 16, !tbaa !0, !enzyme_type !5
  %first = load double, ptr addrspace(13) %arrayptr, align 8, !tbaa !8, !enzyme_type !11
  %r = call ptr addrspace(10) (ptr, ptr addrspace(10), ...) @julia.call(ptr @jl_f_isdefined, ptr addrspace(10) null, ptr addrspace(10) %x) #1
  %sq = fmul double %first, %first
  ret double %sq
}

attributes #0 = { noinline }
attributes #1 = { "enzyme_inactive" }
attributes #2 = { nofree }

!0 = !{!1, !1, i64 0}
!1 = !{!"jtbaa_arrayptr", !2, i64 0}
!2 = !{!"jtbaa_array", !3, i64 0}
!3 = !{!"jtbaa", !4, i64 0}
!4 = !{!"jtbaa"}
!5 = !{!"Unknown", i32 -1, !6}
!6 = !{!"Pointer", i32 -1, !7}
!7 = !{!"Float@double"}
!8 = !{!9, !9, i64 0}
!9 = !{!"jtbaa_arraybuf", !10, i64 0}
!10 = !{!"jtbaa_data", !3, i64 0}
!11 = !{!"Unknown", i32 -1, !7}

; CHECK-LABEL: define internal fastcc { double, double } @augmented_julia_builtin(
; CHECK-NOT: %"arrayptr'ipa"
; CHECK: @julia.call(ptr @jl_f_isdefined,
; CHECK-LABEL: define internal fastcc void @diffejulia_builtin(
; CHECK: %"arrayptr'ipl" = load ptr addrspace(13), ptr addrspace(11) %"v1'ipc", align 16
; CHECK: %[[bprev:.+]] = load double, ptr addrspace(13) %"arrayptr'ipl", align 8
; CHECK-NEXT: %[[bsum:.+]] = fadd fast double %[[bprev]], %{{.+}}
; CHECK-NEXT: store double %[[bsum]], ptr addrspace(13) %"arrayptr'ipl", align 8

; CHECK-LABEL: define internal fastcc { { ptr, double }, double } @augmented_julia_dispatch(
; CHECK: %"arrayptr'ipa" = load ptr, ptr addrspace(11) %"v1'ipc", align 8
; CHECK-NEXT: %[[slot:.+]] = getelementptr inbounds { ptr, double }, ptr %{{.+}}, i32 0, i32 0
; CHECK-NEXT: store ptr %"arrayptr'ipa", ptr %[[slot]], align 8
; CHECK: @julia.call(ptr @ijl_apply_generic,
; CHECK-LABEL: define internal fastcc void @diffejulia_dispatch(
; CHECK: %"arrayptr'ipa" = extractvalue { ptr, double } %tapeArg, 0
; CHECK-NEXT: %[[old:.+]] = addrspacecast ptr %"arrayptr'ipa" to ptr addrspace(13)
; CHECK-NOT: load ptr addrspace(13), ptr addrspace(11) %"v1'ipc"
; CHECK: %[[prev:.+]] = load double, ptr addrspace(13) %[[old]], align 8
; CHECK-NEXT: %[[sum:.+]] = fadd fast double %[[prev]], %{{.+}}
; CHECK-NEXT: store double %[[sum]], ptr addrspace(13) %[[old]], align 8
