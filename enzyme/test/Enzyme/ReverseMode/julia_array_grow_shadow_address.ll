; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-julia-addr-load -passes="enzyme" -S | FileCheck %s; fi

; Reduced from Enzyme.jl on Julia 1.10:
;   grow1!(v) = (push!(v, v[1]); sum(abs2, v))
; differentiated in split mode, here because @julia_top uses the result of
; @julia_grow again.
;
; On Julia 1.10 an array's data pointer lives in its header, and
; ijl_array_grow_end may move the array to new storage and write the new address
; there. The load of v[1] before the push reads the storage the array had then,
; and its reverse must add the adjoint of v[1] into the shadow storage of that
; time. The reverse function cannot reload that shadow pointer from the shadow
; header, which names the storage the push moved the shadow to; nor can the tape
; hold a derived Julia pointer. The augmented primal stores the shadow pointer's
; address as an integer, read from the shadow header field, and the reverse
; function rebuilds the pointer from a reload of the field, offset by the
; difference of the two addresses.
source_filename = "start"
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128-ni:10:11:12:13"
target triple = "x86_64-linux-gnu"

declare void @ijl_array_grow_end(ptr addrspace(10), i64)

declare double @__enzyme_autodiff(...)

define double @dtop(ptr addrspace(10) %x, ptr addrspace(10) %dx) {
  %r = call double (...) @__enzyme_autodiff(ptr @julia_top, metadata !"enzyme_dup", ptr addrspace(10) %x, ptr addrspace(10) %dx)
  ret double %r
}

define double @julia_top(ptr addrspace(10) %x) {
  %r = call fastcc double @julia_grow(ptr addrspace(10) %x)
  %r2 = fmul double %r, %r
  ret double %r2
}

; Function Attrs: noinline
define internal fastcc double @julia_grow(ptr addrspace(10) nocapture nofree noundef nonnull align 16 dereferenceable(40) "enzyme_type"="{[-1]:Pointer, [-1,0]:Pointer, [-1,0,-1]:Float@double, [-1,8]:Integer, [-1,9]:Integer, [-1,10]:Integer, [-1,11]:Integer, [-1,12]:Integer, [-1,13]:Integer, [-1,14]:Integer, [-1,15]:Integer, [-1,16]:Integer, [-1,17]:Integer, [-1,18]:Integer, [-1,19]:Integer, [-1,20]:Integer, [-1,21]:Integer, [-1,22]:Integer, [-1,23]:Integer, [-1,24]:Integer, [-1,25]:Integer, [-1,26]:Integer, [-1,27]:Integer, [-1,28]:Integer, [-1,29]:Integer, [-1,30]:Integer, [-1,31]:Integer, [-1,32]:Integer, [-1,33]:Integer, [-1,34]:Integer, [-1,35]:Integer, [-1,36]:Integer, [-1,37]:Integer, [-1,38]:Integer, [-1,39]:Integer}" %x) unnamed_addr #0 {
top:
  %v1 = addrspacecast ptr addrspace(10) %x to ptr addrspace(11)
  %arrayptr = load ptr addrspace(13), ptr addrspace(11) %v1, align 16, !tbaa !0, !enzyme_type !5
  %first = load double, ptr addrspace(13) %arrayptr, align 8, !tbaa !8, !enzyme_type !11
  call void @ijl_array_grow_end(ptr addrspace(10) %x, i64 1) #1
  %v2 = addrspacecast ptr addrspace(10) %x to ptr addrspace(11)
  %arrayptr2 = load ptr addrspace(13), ptr addrspace(11) %v2, align 16, !tbaa !0, !enzyme_type !5
  %last = getelementptr inbounds double, ptr addrspace(13) %arrayptr2, i64 1
  store double %first, ptr addrspace(13) %last, align 8, !tbaa !8
  %sq = fmul double %first, %first
  ret double %sq
}

attributes #0 = { noinline }
attributes #1 = { "enzyme_inactive" }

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

; The augmented primal reads the shadow header field as an integer before the
; grow and stores it in the tape.
; CHECK: define internal fastcc { { i64, double }, double } @augmented_julia_grow(
; CHECK: %"arrayptr'ipa" = load i64, ptr addrspace(11) %"v1'ipc", align 8
; CHECK-NEXT: %[[slot:.+]] = getelementptr inbounds { i64, double }, ptr %{{.+}}, i32 0, i32 0
; CHECK-NEXT: store i64 %"arrayptr'ipa", ptr %[[slot]], align 8
; CHECK: call void @ijl_array_grow_end(ptr addrspace(10) %x, i64 1)

; The reverse function reloads the shadow pointer and the field, and offsets the
; reload by the difference to the address the tape kept.
; CHECK: define internal fastcc void @diffejulia_grow({{.*}}, { i64, double } %tapeArg)
; CHECK: %"arrayptr'ipa" = extractvalue { i64, double } %tapeArg, 0
; CHECK-NEXT: %"arrayptr'ipl" = load ptr addrspace(13), ptr addrspace(11) %"v1'ipc", align 16
; CHECK-NEXT: %"arrayptr'ipa1" = load i64, ptr addrspace(11) %"v1'ipc", align 8
; CHECK-NEXT: %[[off:.+]] = sub i64 %"arrayptr'ipa", %"arrayptr'ipa1"
; CHECK-NEXT: %[[old:.+]] = getelementptr i8, ptr addrspace(13) %"arrayptr'ipl", i64 %[[off]]

; The adjoint of v[1] goes into the storage the load read before the grow.
; CHECK: inverttop:
; CHECK: %[[prev:.+]] = load double, ptr addrspace(13) %[[old]], align 8
; CHECK-NEXT: %[[sum:.+]] = fadd fast double %[[prev]], %{{.+}}
; CHECK-NEXT: store double %[[sum]], ptr addrspace(13) %[[old]], align 8
; CHECK-NEXT: ret void
