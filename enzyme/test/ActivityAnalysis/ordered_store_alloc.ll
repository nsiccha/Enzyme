; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -print-activity-analysis -activity-analysis-func=f -o /dev/null -opaque-pointers | FileCheck %s; fi
; RUN: %opt < %s %newLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=f -S -opaque-pointers | FileCheck %s
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -print-activity-analysis -activity-analysis-func=g -o /dev/null -opaque-pointers | FileCheck %s --check-prefix=UNORDERED; fi
; RUN: %opt < %s %newLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=g -S -opaque-pointers | FileCheck %s --check-prefix=UNORDERED
; RUN: %opt < %s %newLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=h -S -opaque-pointers | FileCheck %s --check-prefix=ACTIVE

; Julia's `Ref{Any}(c)`: a fresh object whose field is set through a cast of the
; allocation, then read by a call with an active argument. In @f the store is
; ordered, so alias analysis also counts it as a read: the memory search of %ref
; evaluates it and finds the stored @callable inactive while %ref itself is still
; being decided. Once the search proves that the stored value is inactive,
; %ref and %slot must agree. In @h an active value must reach the shadow
; of the object through the cast, even with an ordered store.
@callable = external addrspace(10) global {}, !enzyme_inactive !0
@reftype = external addrspace(10) global {}, !enzyme_inactive !0

define double @f(ptr addrspace(10) %x) {
entry:
  %pgcstack = call ptr @julia.get_pgcstack() #0
  %ref = call noalias nonnull ptr addrspace(10) @julia.gc_alloc_obj(ptr %pgcstack, i64 8, ptr addrspace(10) @reftype)
  %slot = addrspacecast ptr addrspace(10) %ref to ptr addrspace(11)
  store atomic ptr addrspace(10) @callable, ptr addrspace(11) %slot release, align 8
  %r = call double @use(ptr addrspace(10) %x, ptr addrspace(10) %ref)
  ret double %r
}

; With an unordered store, the store is evaluated only after %ref, and %ref is
; then found inactive again, together with %slot.
define double @g(ptr addrspace(10) %x) {
entry:
  %pgcstack = call ptr @julia.get_pgcstack() #0
  %ref = call noalias nonnull ptr addrspace(10) @julia.gc_alloc_obj(ptr %pgcstack, i64 8, ptr addrspace(10) @reftype)
  %slot = addrspacecast ptr addrspace(10) %ref to ptr addrspace(11)
  store atomic ptr addrspace(10) @callable, ptr addrspace(11) %slot unordered, align 8
  %r = call double @use(ptr addrspace(10) %x, ptr addrspace(10) %ref)
  ret double %r
}

define double @h(ptr addrspace(10) %x) {
entry:
  %pgcstack = call ptr @julia.get_pgcstack() #0
  %ref = call noalias nonnull ptr addrspace(10) @julia.gc_alloc_obj(ptr %pgcstack, i64 8, ptr addrspace(10) @reftype)
  %slot = addrspacecast ptr addrspace(10) %ref to ptr addrspace(11)
  store atomic ptr addrspace(10) %x, ptr addrspace(11) %slot release, align 8
  %r = call double @use(ptr addrspace(10) %x, ptr addrspace(10) %ref)
  ret double %r
}

declare ptr @julia.get_pgcstack()
declare noalias nonnull ptr addrspace(10) @julia.gc_alloc_obj(ptr, i64, ptr addrspace(10))
declare double @use(ptr addrspace(10), ptr addrspace(10) nocapture readonly)

attributes #0 = { "enzyme_inactive" }

!0 = !{}

; CHECK: ptr addrspace(10) %x: icv:0
; CHECK-NEXT: entry
; CHECK-NEXT:   %pgcstack = call ptr @julia.get_pgcstack() #0: icv:1 ici:1
; CHECK-NEXT:   %ref = call noalias nonnull ptr addrspace(10) @julia.gc_alloc_obj(ptr %pgcstack, i64 8, ptr addrspace(10) @reftype): icv:1 ici:1
; CHECK-NEXT:   %slot = addrspacecast ptr addrspace(10) %ref to ptr addrspace(11): icv:1 ici:1

; UNORDERED: ptr addrspace(10) %x: icv:0
; UNORDERED-NEXT: entry
; UNORDERED-NEXT:   %pgcstack = call ptr @julia.get_pgcstack() #0: icv:1 ici:1
; UNORDERED-NEXT:   %ref = call noalias nonnull ptr addrspace(10) @julia.gc_alloc_obj(ptr %pgcstack, i64 8, ptr addrspace(10) @reftype): icv:1 ici:1
; UNORDERED-NEXT:   %slot = addrspacecast ptr addrspace(10) %ref to ptr addrspace(11): icv:1 ici:1

; ACTIVE: ptr addrspace(10) %x: icv:0
; ACTIVE: %ref = call noalias nonnull ptr addrspace(10) @julia.gc_alloc_obj({{.*}}): icv:0
; ACTIVE-NEXT: %slot = addrspacecast ptr addrspace(10) %ref to ptr addrspace(11): icv:0
; ACTIVE-NEXT: store atomic ptr addrspace(10) %x, ptr addrspace(11) %slot release, align 8: icv:1 ici:0
