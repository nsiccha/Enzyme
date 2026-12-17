; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s; fi

; A function that fills a new array through one call and then updates it
; through another writes only memory new to it: the first call writes the
; storage the array's fresh field names, not the field, so the second still
; writes that storage. A later call to it cannot overwrite what an earlier
; call read.

declare void @__enzyme_autodiff(...)
declare noalias ptr @enzyme_allocator(i64) #0
declare void @consume(ptr) readonly nofree "enzyme_inactive"

define internal double @sqdist(ptr %arr, double %m) {
entry:
  %data = load ptr, ptr %arr
  %np = getelementptr inbounds i8, ptr %arr, i64 8
  %n = load i64, ptr %np
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %acc = phi double [ 0.0, %entry ], [ %acc.next, %loop ]
  %p = getelementptr inbounds double, ptr %data, i64 %i
  %y = load double, ptr %p
  %d = fsub double %y, %m
  %sq = fmul double %d, %d
  %acc.next = fadd double %acc, %sq
  %inc = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %inc, %n
  br i1 %done, label %exit, label %loop
exit:
  ret double %acc.next
}

; Writes the array its first argument names from the second's first element,
; and returns the array, as a Julia function that fills an array does: alias
; analysis then takes the call to capture the array, and so to write it.
define internal ptr @fill(ptr %out, ptr %arr) #1 {
entry:
  %src = load ptr, ptr %arr
  %x = load double, ptr %src
  %dst = load ptr, ptr %out
  store double %x, ptr %dst
  ret ptr %out
}

; Doubles the first element of the array its argument names.
define internal void @scale(ptr %out) #1 {
entry:
  %dst = load ptr, ptr %out
  %x = load double, ptr %dst
  %y = fmul double %x, 2.0
  store double %y, ptr %dst
  ret void
}

define internal noalias ptr @makefactors(ptr %arr) #1 {
entry:
  %new = call noalias ptr @enzyme_allocator(i64 8)
  %filled = call ptr @fill(ptr %new, ptr %arr)
  call void @scale(ptr %new)
  ret ptr %new
}

define double @f(ptr %arr, double %m) {
entry:
  %r = call double @sqdist(ptr %arr, double %m)
  %new = call ptr @makefactors(ptr %arr)
  call void @consume(ptr %new)
  ret double %r
}

define void @test(ptr %arr, double %m) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_const", ptr %arr, double %m)
  ret void
}

attributes #0 = { inaccessiblememonly "enzyme_allocator"="0" "enzyme_fresh_pointer"="0" "enzyme_inactive" }
attributes #1 = { "enzyme_inactive" }

; CHECK: define internal void @augmented_sqdist(
; CHECK-NOT: malloc
; CHECK: }
; CHECK: define internal { double } @diffesqdist(
; CHECK: %y_unwrap = load double
