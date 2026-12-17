; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-julia-addr-load -passes="enzyme" -S | FileCheck %s; fi

; Reduced from Enzyme.jl on Julia 1.10:
;   p = 2 .* x
;   a = c ? p[1] : 0.0  # with a bounds check
;   f(...)              # BLAS, or a call Julia dispatches at run time
;   return a * a
; differentiated in split mode, here because @julia_top multiplies the results
; of the functions it calls.
;
; Only the bounds check's error path passes the fresh array p on, so Enzyme does
; not keep p's shadow for the reverse pass: the reverse function allocates it
; anew. Alias analysis does count p as captured there, so the call after the
; guarded load may resize p for all it knows, as in
; julia_array_grow_shadow_address_callee.ll. The tape must not keep the address
; of the shadow's storage for that reason. It would be the storage of the
; augmented primal's shadow, while the reverse of the guarded load adds the
; adjoint of p[1] into the new shadow. The reverse of the store into p would
; then read zero from the old one, and the derivative is lost without an error.
;
; In @julia_merged the load reads either a fresh array or the argument %x. The
; shadow of %x is the caller's, so the address from the tape may be needed, and
; one load cannot both take the pointer from the tape and reload it from a new
; shadow. The tape then keeps the shadow of the fresh array as well.
source_filename = "start"
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128-ni:10:11:12:13"
target triple = "x86_64-linux-gnu"

; Function Attrs: mustprogress nofree nounwind willreturn
declare noalias nonnull ptr addrspace(10) @julia.gc_alloc_obj(ptr, i64, ptr addrspace(10)) #2

declare void @jl_opaque()

declare void @ijl_bounds_error_ints(ptr addrspace(12))

declare double @__enzyme_autodiff(...)

define double @dtop(ptr addrspace(10) %x, ptr addrspace(10) %dx, i1 %c, i1 %inbounds) {
  %r = call double (...) @__enzyme_autodiff(ptr @julia_top, metadata !"enzyme_dup", ptr addrspace(10) %x, ptr addrspace(10) %dx, metadata !"enzyme_const", i1 %c, metadata !"enzyme_const", i1 %inbounds)
  ret double %r
}

define double @julia_top(ptr addrspace(10) %x, i1 %c, i1 %inbounds) {
  %r = call fastcc double @julia_guarded(ptr addrspace(10) %x, i1 %c, i1 %inbounds)
  %s = call fastcc double @julia_merged(ptr addrspace(10) %x, i1 %c)
  %rs = fmul double %r, %s
  ret double %rs
}

; Function Attrs: noinline
define internal fastcc double @julia_guarded(ptr addrspace(10) nocapture noundef nonnull readonly align 16 dereferenceable(40) "enzyme_type"="{[-1]:Pointer, [-1,0]:Pointer, [-1,0,-1]:Float@double, [-1,8]:Integer, [-1,9]:Integer, [-1,10]:Integer, [-1,11]:Integer, [-1,12]:Integer, [-1,13]:Integer, [-1,14]:Integer, [-1,15]:Integer, [-1,16]:Integer, [-1,17]:Integer, [-1,18]:Integer, [-1,19]:Integer, [-1,20]:Integer, [-1,21]:Integer, [-1,22]:Integer, [-1,23]:Integer, [-1,24]:Integer, [-1,25]:Integer, [-1,26]:Integer, [-1,27]:Integer, [-1,28]:Integer, [-1,29]:Integer, [-1,30]:Integer, [-1,31]:Integer, [-1,32]:Integer, [-1,33]:Integer, [-1,34]:Integer, [-1,35]:Integer, [-1,36]:Integer, [-1,37]:Integer, [-1,38]:Integer, [-1,39]:Integer}" %x, i1 %c, i1 %inbounds) unnamed_addr #0 {
top:
  %xa = addrspacecast ptr addrspace(10) %x to ptr addrspace(11)
  %xd = load ptr addrspace(13), ptr addrspace(11) %xa, align 16, !tbaa !0, !enzyme_type !5
  %xv = load double, ptr addrspace(13) %xd, align 8, !tbaa !8, !enzyme_type !11
  %p = call noalias nonnull "enzyme_type"="{[-1]:Pointer, [-1,0]:Pointer, [-1,0,-1]:Float@double, [-1,8]:Integer, [-1,9]:Integer, [-1,10]:Integer, [-1,11]:Integer, [-1,12]:Integer, [-1,13]:Integer, [-1,14]:Integer, [-1,15]:Integer, [-1,16]:Integer, [-1,17]:Integer, [-1,18]:Integer, [-1,19]:Integer, [-1,20]:Integer, [-1,21]:Integer, [-1,22]:Integer, [-1,23]:Integer, [-1,24]:Integer, [-1,25]:Integer, [-1,26]:Integer, [-1,27]:Integer, [-1,28]:Integer, [-1,29]:Integer, [-1,30]:Integer, [-1,31]:Integer, [-1,32]:Integer, [-1,33]:Integer, [-1,34]:Integer, [-1,35]:Integer, [-1,36]:Integer, [-1,37]:Integer, [-1,38]:Integer, [-1,39]:Integer}" ptr addrspace(10) @julia.gc_alloc_obj(ptr null, i64 40, ptr addrspace(10) null), !enzyme_active !12
  %pa = addrspacecast ptr addrspace(10) %p to ptr addrspace(11), !enzyme_active !12
  %pd = load ptr addrspace(13), ptr addrspace(11) %pa, align 16, !tbaa !0, !enzyme_type !5, !enzyme_active !12
  %tw = fmul double %xv, 2.000000e+00
  store double %tw, ptr addrspace(13) %pd, align 8, !tbaa !8
  br i1 %c, label %check, label %done

check:
  br i1 %inbounds, label %read, label %error

error:
  %pe = addrspacecast ptr addrspace(10) %p to ptr addrspace(12)
  call void @ijl_bounds_error_ints(ptr addrspace(12) %pe) #3
  unreachable

read:
  %ra = addrspacecast ptr addrspace(10) %p to ptr addrspace(11), !enzyme_active !12
  %rd = load ptr addrspace(13), ptr addrspace(11) %ra, align 16, !tbaa !0, !enzyme_type !5, !enzyme_active !12
  %rv = load double, ptr addrspace(13) %rd, align 8, !tbaa !8, !enzyme_type !11
  br label %done

done:
  %a = phi double [ %rv, %read ], [ 0.000000e+00, %top ]
  call void @jl_opaque() #1
  %sq = fmul double %a, %a
  ret double %sq
}

; Function Attrs: noinline
define internal fastcc double @julia_merged(ptr addrspace(10) nocapture noundef nonnull readonly align 16 dereferenceable(40) "enzyme_type"="{[-1]:Pointer, [-1,0]:Pointer, [-1,0,-1]:Float@double, [-1,8]:Integer, [-1,9]:Integer, [-1,10]:Integer, [-1,11]:Integer, [-1,12]:Integer, [-1,13]:Integer, [-1,14]:Integer, [-1,15]:Integer, [-1,16]:Integer, [-1,17]:Integer, [-1,18]:Integer, [-1,19]:Integer, [-1,20]:Integer, [-1,21]:Integer, [-1,22]:Integer, [-1,23]:Integer, [-1,24]:Integer, [-1,25]:Integer, [-1,26]:Integer, [-1,27]:Integer, [-1,28]:Integer, [-1,29]:Integer, [-1,30]:Integer, [-1,31]:Integer, [-1,32]:Integer, [-1,33]:Integer, [-1,34]:Integer, [-1,35]:Integer, [-1,36]:Integer, [-1,37]:Integer, [-1,38]:Integer, [-1,39]:Integer}" %x, i1 %c) unnamed_addr #0 {
top:
  %xa = addrspacecast ptr addrspace(10) %x to ptr addrspace(11)
  %xd = load ptr addrspace(13), ptr addrspace(11) %xa, align 16, !tbaa !0, !enzyme_type !5
  %xv = load double, ptr addrspace(13) %xd, align 8, !tbaa !8, !enzyme_type !11
  br i1 %c, label %fresh, label %pick

fresh:
  %p = call noalias nonnull "enzyme_type"="{[-1]:Pointer, [-1,0]:Pointer, [-1,0,-1]:Float@double, [-1,8]:Integer, [-1,9]:Integer, [-1,10]:Integer, [-1,11]:Integer, [-1,12]:Integer, [-1,13]:Integer, [-1,14]:Integer, [-1,15]:Integer, [-1,16]:Integer, [-1,17]:Integer, [-1,18]:Integer, [-1,19]:Integer, [-1,20]:Integer, [-1,21]:Integer, [-1,22]:Integer, [-1,23]:Integer, [-1,24]:Integer, [-1,25]:Integer, [-1,26]:Integer, [-1,27]:Integer, [-1,28]:Integer, [-1,29]:Integer, [-1,30]:Integer, [-1,31]:Integer, [-1,32]:Integer, [-1,33]:Integer, [-1,34]:Integer, [-1,35]:Integer, [-1,36]:Integer, [-1,37]:Integer, [-1,38]:Integer, [-1,39]:Integer}" ptr addrspace(10) @julia.gc_alloc_obj(ptr null, i64 40, ptr addrspace(10) null), !enzyme_active !12
  %pa = addrspacecast ptr addrspace(10) %p to ptr addrspace(11), !enzyme_active !12
  %pd = load ptr addrspace(13), ptr addrspace(11) %pa, align 16, !tbaa !0, !enzyme_type !5, !enzyme_active !12
  %tw = fmul double %xv, 2.000000e+00
  store double %tw, ptr addrspace(13) %pd, align 8, !tbaa !8
  br label %pick

pick:
  %q = phi ptr addrspace(10) [ %p, %fresh ], [ %x, %top ], !enzyme_active !12
  %qa = addrspacecast ptr addrspace(10) %q to ptr addrspace(11), !enzyme_active !12
  %qd = load ptr addrspace(13), ptr addrspace(11) %qa, align 16, !tbaa !0, !enzyme_type !5, !enzyme_active !12
  %qv = load double, ptr addrspace(13) %qd, align 8, !tbaa !8, !enzyme_type !11
  call void @jl_opaque() #1
  %sq = fmul double %qv, %qv
  ret double %sq
}

attributes #0 = { noinline }
attributes #1 = { "enzyme_inactive" }
attributes #2 = { mustprogress nofree nounwind willreturn "enzyme_no_escaping_allocation" }
attributes #3 = { noreturn }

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
!12 = !{}

; The tape keeps the shadow of the fresh array, as a tracked pointer, beside the
; address.
; CHECK: define internal fastcc { {{.*}}, double } @augmented_julia_merged(
; CHECK: %"p'mi" = call {{.*}}ptr addrspace(10) @julia.gc_alloc_obj(
; CHECK: store ptr addrspace(10) %"p'mi", ptr %{{.+}}, align 8
; CHECK: store ptr %"qd'ipa", ptr %{{.+}}, align 8

; The reverse function takes both from the tape.
; CHECK: define internal fastcc void @diffejulia_merged(
; CHECK-NOT: %"p'mi" = call
; CHECK: %"p'mi" = extractvalue {{.*}} %tapeArg
; CHECK: %"qd'ipa" = extractvalue {{.*}} %tapeArg
; CHECK: ret void

; The tape keeps the address for the argument %x only.
; CHECK: define internal fastcc { { ptr, double }, double } @augmented_julia_guarded(
; CHECK-NOT: %"pd'ipa"
; CHECK-NOT: %"rd'ipa"
; CHECK: ret { { ptr, double }, double }

; The reverse function allocates the shadow of p, and both the reverse of the
; store and that of the guarded load use the data pointer of that shadow.
; CHECK: define internal fastcc void @diffejulia_guarded({{.*}}, { ptr, double } %tapeArg)
; CHECK: %"p'mi" = call {{.*}}ptr addrspace(10) @julia.gc_alloc_obj(
; CHECK: %"pa'ipc" = addrspacecast ptr addrspace(10) %"p'mi" to ptr addrspace(11)
; CHECK: %"pd'ipl" = load ptr addrspace(13), ptr addrspace(11) %"pa'ipc"
; CHECK: inverttop:
; CHECK-NEXT: load double, ptr addrspace(13) %"pd'ipl"
; CHECK: invertread:
; CHECK: %[[ra:.+]] = addrspacecast ptr addrspace(10) %"p'mi" to ptr addrspace(11)
; CHECK-NEXT: %[[rd:.+]] = load ptr addrspace(13), ptr addrspace(11) %[[ra]]
; CHECK: store double %{{.+}}, ptr addrspace(13) %[[rd]]
; CHECK: invertdone:
