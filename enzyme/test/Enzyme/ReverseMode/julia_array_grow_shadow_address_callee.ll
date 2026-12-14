; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-julia-addr-load -passes="enzyme" -S | FileCheck %s; fi

; Reduced from Enzyme.jl on Julia 1.10:
;   @noinline pack!(v) = push!(v, 0.0)
;   grow1!(v) = (a = v[1]; pack!(v); a * a)
; differentiated in split mode, here because @julia_top multiplies the results
; of the functions it calls.
;
; As in julia_array_grow_shadow_address.ll, the load of v[1] reads the storage
; the array has before it grows, and the reverse of that load must add the
; adjoint of v[1] into the shadow storage of that time. Here the grow happens in
; a function of its own that Julia did not inline, @julia_push. Its reverse puts
; the shadow back on that storage and frees the storage the grow moved the
; shadow to, so a shadow pointer the reverse function of @julia_grow reloaded
; from the shadow header at its start would name freed memory. The augmented
; primal keeps the shadow pointer's address in the tape, as for a grow in the
; same function. So does @julia_dispatch for a call of an external function that
; may write memory, as Julia's dynamic dispatch, which may run a push!. A call
; that writes the header but cannot reach a resize, @julia_set in @julia_nogrow,
; which only rewrites the length, leaves the shadow pointer to be reloaded as
; before. So do calls that may write memory on paths that end in an error, in
; @julia_checked itself and in @julia_check, which it calls: no reverse runs
; after them. Julia builds the messages of its bounds and dimension errors there.
source_filename = "start"
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128-ni:10:11:12:13"
target triple = "x86_64-linux-gnu"

declare void @ijl_array_grow_end(ptr addrspace(10), i64)

declare void @jl_opaque(ptr addrspace(10))

declare double @__enzyme_autodiff(...)

define double @dtop(ptr addrspace(10) %x, ptr addrspace(10) %dx) {
  %r = call double (...) @__enzyme_autodiff(ptr @julia_top, metadata !"enzyme_dup", ptr addrspace(10) %x, ptr addrspace(10) %dx)
  ret double %r
}

define double @julia_top(ptr addrspace(10) %x) {
  %r = call fastcc double @julia_grow(ptr addrspace(10) %x)
  %s = call fastcc double @julia_nogrow(ptr addrspace(10) %x)
  %d = call fastcc double @julia_dispatch(ptr addrspace(10) %x)
  %c = call fastcc double @julia_checked(ptr addrspace(10) %x)
  %rs = fmul double %r, %s
  %r2 = fmul double %rs, %d
  %r3 = fmul double %r2, %c
  ret double %r3
}

; Function Attrs: noinline
define internal fastcc double @julia_grow(ptr addrspace(10) nocapture nofree noundef nonnull align 16 dereferenceable(40) "enzyme_type"="{[-1]:Pointer, [-1,0]:Pointer, [-1,0,-1]:Float@double, [-1,8]:Integer, [-1,9]:Integer, [-1,10]:Integer, [-1,11]:Integer, [-1,12]:Integer, [-1,13]:Integer, [-1,14]:Integer, [-1,15]:Integer, [-1,16]:Integer, [-1,17]:Integer, [-1,18]:Integer, [-1,19]:Integer, [-1,20]:Integer, [-1,21]:Integer, [-1,22]:Integer, [-1,23]:Integer, [-1,24]:Integer, [-1,25]:Integer, [-1,26]:Integer, [-1,27]:Integer, [-1,28]:Integer, [-1,29]:Integer, [-1,30]:Integer, [-1,31]:Integer, [-1,32]:Integer, [-1,33]:Integer, [-1,34]:Integer, [-1,35]:Integer, [-1,36]:Integer, [-1,37]:Integer, [-1,38]:Integer, [-1,39]:Integer}" %x) unnamed_addr #0 {
top:
  %v1 = addrspacecast ptr addrspace(10) %x to ptr addrspace(11)
  %arrayptr = load ptr addrspace(13), ptr addrspace(11) %v1, align 16, !tbaa !0, !enzyme_type !5
  %first = load double, ptr addrspace(13) %arrayptr, align 8, !tbaa !8, !enzyme_type !11
  call fastcc void @julia_push(ptr addrspace(10) %x)
  %sq = fmul double %first, %first
  ret double %sq
}

; Function Attrs: noinline
define internal fastcc void @julia_push(ptr addrspace(10) nocapture nofree noundef nonnull align 16 dereferenceable(40) "enzyme_type"="{[-1]:Pointer, [-1,0]:Pointer, [-1,0,-1]:Float@double, [-1,8]:Integer, [-1,9]:Integer, [-1,10]:Integer, [-1,11]:Integer, [-1,12]:Integer, [-1,13]:Integer, [-1,14]:Integer, [-1,15]:Integer, [-1,16]:Integer, [-1,17]:Integer, [-1,18]:Integer, [-1,19]:Integer, [-1,20]:Integer, [-1,21]:Integer, [-1,22]:Integer, [-1,23]:Integer, [-1,24]:Integer, [-1,25]:Integer, [-1,26]:Integer, [-1,27]:Integer, [-1,28]:Integer, [-1,29]:Integer, [-1,30]:Integer, [-1,31]:Integer, [-1,32]:Integer, [-1,33]:Integer, [-1,34]:Integer, [-1,35]:Integer, [-1,36]:Integer, [-1,37]:Integer, [-1,38]:Integer, [-1,39]:Integer}" %x) unnamed_addr #0 {
top:
  call void @ijl_array_grow_end(ptr addrspace(10) %x, i64 1) #1
  %v2 = addrspacecast ptr addrspace(10) %x to ptr addrspace(11)
  %arrayptr2 = load ptr addrspace(13), ptr addrspace(11) %v2, align 16, !tbaa !0, !enzyme_type !5
  %last = getelementptr inbounds double, ptr addrspace(13) %arrayptr2, i64 1
  store double 0.000000e+00, ptr addrspace(13) %last, align 8, !tbaa !8
  ret void
}

; Function Attrs: noinline
define internal fastcc double @julia_nogrow(ptr addrspace(10) nocapture nofree noundef nonnull align 16 dereferenceable(40) "enzyme_type"="{[-1]:Pointer, [-1,0]:Pointer, [-1,0,-1]:Float@double, [-1,8]:Integer, [-1,9]:Integer, [-1,10]:Integer, [-1,11]:Integer, [-1,12]:Integer, [-1,13]:Integer, [-1,14]:Integer, [-1,15]:Integer, [-1,16]:Integer, [-1,17]:Integer, [-1,18]:Integer, [-1,19]:Integer, [-1,20]:Integer, [-1,21]:Integer, [-1,22]:Integer, [-1,23]:Integer, [-1,24]:Integer, [-1,25]:Integer, [-1,26]:Integer, [-1,27]:Integer, [-1,28]:Integer, [-1,29]:Integer, [-1,30]:Integer, [-1,31]:Integer, [-1,32]:Integer, [-1,33]:Integer, [-1,34]:Integer, [-1,35]:Integer, [-1,36]:Integer, [-1,37]:Integer, [-1,38]:Integer, [-1,39]:Integer}" %x) unnamed_addr #0 {
top:
  %v1 = addrspacecast ptr addrspace(10) %x to ptr addrspace(11)
  %arrayptr = load ptr addrspace(13), ptr addrspace(11) %v1, align 16, !tbaa !0, !enzyme_type !5
  %first = load double, ptr addrspace(13) %arrayptr, align 8, !tbaa !8, !enzyme_type !11
  call fastcc void @julia_set(ptr addrspace(10) %x)
  %sq = fmul double %first, %first
  ret double %sq
}

; Function Attrs: noinline
define internal fastcc void @julia_set(ptr addrspace(10) nocapture nofree noundef nonnull align 16 dereferenceable(40) "enzyme_type"="{[-1]:Pointer, [-1,0]:Pointer, [-1,0,-1]:Float@double, [-1,8]:Integer, [-1,9]:Integer, [-1,10]:Integer, [-1,11]:Integer, [-1,12]:Integer, [-1,13]:Integer, [-1,14]:Integer, [-1,15]:Integer, [-1,16]:Integer, [-1,17]:Integer, [-1,18]:Integer, [-1,19]:Integer, [-1,20]:Integer, [-1,21]:Integer, [-1,22]:Integer, [-1,23]:Integer, [-1,24]:Integer, [-1,25]:Integer, [-1,26]:Integer, [-1,27]:Integer, [-1,28]:Integer, [-1,29]:Integer, [-1,30]:Integer, [-1,31]:Integer, [-1,32]:Integer, [-1,33]:Integer, [-1,34]:Integer, [-1,35]:Integer, [-1,36]:Integer, [-1,37]:Integer, [-1,38]:Integer, [-1,39]:Integer}" %x) unnamed_addr #0 {
top:
  %v2 = addrspacecast ptr addrspace(10) %x to ptr addrspace(11)
  %arrayptr2 = load ptr addrspace(13), ptr addrspace(11) %v2, align 16, !tbaa !0, !enzyme_type !5
  %last = getelementptr inbounds double, ptr addrspace(13) %arrayptr2, i64 1
  store double 0.000000e+00, ptr addrspace(13) %last, align 8, !tbaa !8
  %lenp = getelementptr inbounds i8, ptr addrspace(11) %v2, i64 8
  store i64 2, ptr addrspace(11) %lenp, align 8, !tbaa !12
  ret void
}

; Function Attrs: noinline
define internal fastcc double @julia_dispatch(ptr addrspace(10) nocapture nofree noundef nonnull align 16 dereferenceable(40) "enzyme_type"="{[-1]:Pointer, [-1,0]:Pointer, [-1,0,-1]:Float@double, [-1,8]:Integer, [-1,9]:Integer, [-1,10]:Integer, [-1,11]:Integer, [-1,12]:Integer, [-1,13]:Integer, [-1,14]:Integer, [-1,15]:Integer, [-1,16]:Integer, [-1,17]:Integer, [-1,18]:Integer, [-1,19]:Integer, [-1,20]:Integer, [-1,21]:Integer, [-1,22]:Integer, [-1,23]:Integer, [-1,24]:Integer, [-1,25]:Integer, [-1,26]:Integer, [-1,27]:Integer, [-1,28]:Integer, [-1,29]:Integer, [-1,30]:Integer, [-1,31]:Integer, [-1,32]:Integer, [-1,33]:Integer, [-1,34]:Integer, [-1,35]:Integer, [-1,36]:Integer, [-1,37]:Integer, [-1,38]:Integer, [-1,39]:Integer}" %x) unnamed_addr #0 {
top:
  %v1 = addrspacecast ptr addrspace(10) %x to ptr addrspace(11)
  %arrayptr = load ptr addrspace(13), ptr addrspace(11) %v1, align 16, !tbaa !0, !enzyme_type !5
  %first = load double, ptr addrspace(13) %arrayptr, align 8, !tbaa !8, !enzyme_type !11
  call void @jl_opaque(ptr addrspace(10) %x) #1
  %sq = fmul double %first, %first
  ret double %sq
}

; Function Attrs: noinline
define internal fastcc double @julia_checked(ptr addrspace(10) nocapture nofree noundef nonnull align 16 dereferenceable(40) "enzyme_type"="{[-1]:Pointer, [-1,0]:Pointer, [-1,0,-1]:Float@double, [-1,8]:Integer, [-1,9]:Integer, [-1,10]:Integer, [-1,11]:Integer, [-1,12]:Integer, [-1,13]:Integer, [-1,14]:Integer, [-1,15]:Integer, [-1,16]:Integer, [-1,17]:Integer, [-1,18]:Integer, [-1,19]:Integer, [-1,20]:Integer, [-1,21]:Integer, [-1,22]:Integer, [-1,23]:Integer, [-1,24]:Integer, [-1,25]:Integer, [-1,26]:Integer, [-1,27]:Integer, [-1,28]:Integer, [-1,29]:Integer, [-1,30]:Integer, [-1,31]:Integer, [-1,32]:Integer, [-1,33]:Integer, [-1,34]:Integer, [-1,35]:Integer, [-1,36]:Integer, [-1,37]:Integer, [-1,38]:Integer, [-1,39]:Integer}" %x) unnamed_addr #0 {
top:
  %v1 = addrspacecast ptr addrspace(10) %x to ptr addrspace(11)
  %arrayptr = load ptr addrspace(13), ptr addrspace(11) %v1, align 16, !tbaa !0, !enzyme_type !5
  %first = load double, ptr addrspace(13) %arrayptr, align 8, !tbaa !8, !enzyme_type !11
  %bad = call fastcc i1 @julia_check(ptr addrspace(10) %x)
  br i1 %bad, label %error, label %done

error:
  call void @jl_opaque(ptr addrspace(10) %x) #1
  unreachable

done:
  %sq = fmul double %first, %first
  ret double %sq
}

; Function Attrs: noinline
define internal fastcc i1 @julia_check(ptr addrspace(10) nocapture nofree noundef nonnull align 16 dereferenceable(40) "enzyme_type"="{[-1]:Pointer, [-1,0]:Pointer, [-1,0,-1]:Float@double, [-1,8]:Integer, [-1,9]:Integer, [-1,10]:Integer, [-1,11]:Integer, [-1,12]:Integer, [-1,13]:Integer, [-1,14]:Integer, [-1,15]:Integer, [-1,16]:Integer, [-1,17]:Integer, [-1,18]:Integer, [-1,19]:Integer, [-1,20]:Integer, [-1,21]:Integer, [-1,22]:Integer, [-1,23]:Integer, [-1,24]:Integer, [-1,25]:Integer, [-1,26]:Integer, [-1,27]:Integer, [-1,28]:Integer, [-1,29]:Integer, [-1,30]:Integer, [-1,31]:Integer, [-1,32]:Integer, [-1,33]:Integer, [-1,34]:Integer, [-1,35]:Integer, [-1,36]:Integer, [-1,37]:Integer, [-1,38]:Integer, [-1,39]:Integer}" %x) unnamed_addr #0 {
top:
  %v2 = addrspacecast ptr addrspace(10) %x to ptr addrspace(11)
  %lenp = getelementptr inbounds i8, ptr addrspace(11) %v2, i64 8
  %len = load i64, ptr addrspace(11) %lenp, align 8, !tbaa !12
  %empty = icmp eq i64 %len, 0
  br i1 %empty, label %error, label %done

error:
  call void @jl_opaque(ptr addrspace(10) %x) #1
  unreachable

done:
  store i64 2, ptr addrspace(11) %lenp, align 8, !tbaa !12
  %odd = icmp eq i64 %len, 3
  ret i1 %odd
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
!12 = !{!13, !13, i64 0}
!13 = !{!"jtbaa_arraylen", !2, i64 0}

; Calls that may write memory only before an error, in the function and in a
; function it calls: no address in the tape, and the reverse function reloads
; the shadow pointer as before.
; CHECK-LABEL: define internal fastcc { double, double } @augmented_julia_checked(
; CHECK-NOT: %"arrayptr'ipa"
; CHECK: call fastcc i1 @augmented_julia_check(
; CHECK: call void @jl_opaque(ptr addrspace(10) %x)
; CHECK-LABEL: define internal fastcc void @diffejulia_checked(
; CHECK: %"arrayptr'ipl" = load ptr addrspace(13), ptr addrspace(11) %"v1'ipc", align 16
; CHECK: call fastcc void @diffejulia_check(
; CHECK: %[[cprev:.+]] = load double, ptr addrspace(13) %"arrayptr'ipl", align 8
; CHECK-NEXT: %[[csum:.+]] = fadd fast double %[[cprev]], %{{.+}}
; CHECK-NEXT: store double %[[csum]], ptr addrspace(13) %"arrayptr'ipl", align 8

; A call of an external function that writes memory: the augmented primal
; keeps the shadow address in the tape, and the reverse function rebuilds the
; shadow pointer from it.
; CHECK-LABEL: define internal fastcc { { ptr, double }, double } @augmented_julia_dispatch(
; CHECK: %"arrayptr'ipa" = load ptr, ptr addrspace(11) %"v1'ipc", align 8
; CHECK-NEXT: %[[dslot:.+]] = getelementptr inbounds { ptr, double }, ptr %{{.+}}, i32 0, i32 0
; CHECK-NEXT: store ptr %"arrayptr'ipa", ptr %[[dslot]], align 8
; CHECK: call void @jl_opaque(ptr addrspace(10) %x)
; CHECK-LABEL: define internal fastcc void @diffejulia_dispatch(
; CHECK: %"arrayptr'ipa" = extractvalue { ptr, double } %tapeArg, 0
; CHECK-NEXT: %[[dold:.+]] = addrspacecast ptr %"arrayptr'ipa" to ptr addrspace(13)
; CHECK-NOT: load ptr addrspace(13), ptr addrspace(11) %"v1'ipc"
; CHECK: %[[dprev:.+]] = load double, ptr addrspace(13) %[[dold]], align 8
; CHECK-NEXT: %[[dsum:.+]] = fadd fast double %[[dprev]], %{{.+}}
; CHECK-NEXT: store double %[[dsum]], ptr addrspace(13) %[[dold]], align 8

; A call that cannot reach a resize: no address in the tape, and the reverse
; function reloads the shadow pointer as before.
; CHECK-LABEL: define internal fastcc { double, double } @augmented_julia_nogrow(
; CHECK-NOT: %"arrayptr'ipa"
; CHECK: call fastcc void @augmented_julia_set(
; CHECK-LABEL: define internal fastcc void @diffejulia_nogrow(
; CHECK: %"arrayptr'ipl" = load ptr addrspace(13), ptr addrspace(11) %"v1'ipc", align 16
; CHECK: call fastcc void @diffejulia_set(
; CHECK: %[[nprev:.+]] = load double, ptr addrspace(13) %"arrayptr'ipl", align 8
; CHECK-NEXT: %[[nsum:.+]] = fadd fast double %[[nprev]], %{{.+}}
; CHECK-NEXT: store double %[[nsum]], ptr addrspace(13) %"arrayptr'ipl", align 8

; A call of a function that grows the array: the augmented primal reads the
; shadow header field as an untracked pointer before the call and stores it in
; the tape.
; CHECK-LABEL: define internal fastcc { { ptr, double }, double } @augmented_julia_grow(
; CHECK: %"arrayptr'ipa" = load ptr, ptr addrspace(11) %"v1'ipc", align 8
; CHECK-NEXT: %[[slot:.+]] = getelementptr inbounds { ptr, double }, ptr %{{.+}}, i32 0, i32 0
; CHECK-NEXT: store ptr %"arrayptr'ipa", ptr %[[slot]], align 8
; CHECK: call fastcc void @augmented_julia_push(ptr addrspace(10) %x, ptr addrspace(10) %"x'")

; The reverse function casts the address the tape kept back to a derived
; pointer, and adds the adjoint of v[1] there after the reverse of the call,
; which put the shadow back on that storage.
; CHECK-LABEL: define internal fastcc void @diffejulia_grow(
; CHECK: %"arrayptr'ipa" = extractvalue { ptr, double } %tapeArg, 0
; CHECK-NEXT: %[[old:.+]] = addrspacecast ptr %"arrayptr'ipa" to ptr addrspace(13)
; CHECK-NOT: load ptr addrspace(13), ptr addrspace(11) %"v1'ipc"
; CHECK: call fastcc void @diffejulia_push(ptr addrspace(10) %x, ptr addrspace(10) %"x'")
; CHECK: %[[prev:.+]] = load double, ptr addrspace(13) %[[old]], align 8
; CHECK-NEXT: %[[sum:.+]] = fadd fast double %[[prev]], %{{.+}}
; CHECK-NEXT: store double %[[sum]], ptr addrspace(13) %[[old]], align 8
; CHECK-NEXT: ret void
