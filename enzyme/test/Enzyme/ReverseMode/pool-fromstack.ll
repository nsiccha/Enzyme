; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-pool-allocations=true -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg),verify" -S | FileCheck %s
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg),verify" -S | FileCheck %s --check-prefix=OFF

; Before splitting a derivative, Enzyme moves the function's allocas to the
; heap. The slot here is filled by a call, so the reverse pass cannot recreate
; it: the augmented pass passes the slot on its tape and the reverse pass frees
; it. That allocation is the derivative's, so with -enzyme-pool-allocations its
; free, made where Enzyme frees the program's own allocations in the reverse
; pass, returns it to the pool as well, as the tape's does.

target triple = "x86_64-unknown-linux-gnu"

define double @twice(ptr %p) noinline {
entry:
  %a = load double, ptr %p, align 8
  %b = fmul double %a, %a
  ret double %b
}

define void @fill(ptr %slot, ptr %x) noinline {
entry:
  %v = load double, ptr %x, align 8
  store double %v, ptr %slot, align 8
  ret void
}

; The slot is an alloca that a call fills, so the split derivative cannot
; recreate its contents in the reverse pass: it moves the slot to the heap,
; keeps it for the reverse pass of @twice and frees it there.
define double @square_slot(ptr %x) {
entry:
  %slot = alloca double, align 8
  call void @fill(ptr %slot, ptr %x)
  %r = call double @twice(ptr %slot)
  store double 0.000000e+00, ptr %x, align 8
  ret double %r
}

declare { ptr, double } @__enzyme_augmentfwd(ptr, ...)
declare void @__enzyme_reverse(ptr, ...)

define void @gradient(ptr %x, ptr %dx) {
  %aug = call { ptr, double } (ptr, ...) @__enzyme_augmentfwd(ptr @square_slot, metadata !"enzyme_allocated", i64 -1, metadata !"enzyme_dup", ptr %x, ptr %dx)
  %tape = extractvalue { ptr, double } %aug, 0
  call void (ptr, ...) @__enzyme_reverse(ptr @square_slot, metadata !"enzyme_allocated", i64 -1, metadata !"enzyme_dup", ptr %x, ptr %dx, double 1.000000e+00, ptr %tape)
  ret void
}

; CHECK-LABEL: define internal { ptr, double } @augmented_square_slot(
; CHECK: %[[TAPE:[^ ]+]] = {{.*}}call {{.*}}ptr @__enzyme_pool1_alloc(i64
; CHECK: %[[SLOT:[^ ]+]] = {{.*}}call {{.*}}ptr @__enzyme_pool1_alloc(i64 8)
; CHECK: store ptr %[[SLOT]], ptr %[[TAPE]]
; CHECK-NOT: @malloc(
; CHECK: ret { ptr, double }

; CHECK-LABEL: define internal void @diffesquare_slot(
; CHECK-NOT: @free(
; CHECK: %[[RSLOT:[^ ]+]] = load ptr, ptr %tapeArg
; CHECK-NOT: @free(
; CHECK: call void @__enzyme_pool1_free(ptr nonnull %tapeArg)
; CHECK-NOT: @free(
; CHECK: call void @__enzyme_pool1_free(ptr %[[RSLOT]])
; CHECK-NOT: @free(
; CHECK: {{^}}}

; OFF-LABEL: define internal { ptr, double } @augmented_square_slot(
; OFF: %[[TAPE:[^ ]+]] = {{.*}}call {{.*}}ptr @malloc(i64
; OFF: %[[SLOT:[^ ]+]] = {{.*}}call {{.*}}ptr @malloc(i64 8)
; OFF: store ptr %[[SLOT]], ptr %[[TAPE]]
; OFF-LABEL: define internal void @diffesquare_slot(
; OFF: call void @free(ptr
; OFF: call void @free(ptr
