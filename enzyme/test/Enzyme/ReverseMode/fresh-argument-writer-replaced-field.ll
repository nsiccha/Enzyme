; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s; fi

; A call that writes only the storage another new array names leaves the
; header of this array as it was, unless that other array's field was replaced
; first. Here it holds the header of this array, so the call that "fills" the
; other array points this one at the caller's input, and the later factoring
; call writes that input. A later call to the function can then overwrite what
; an earlier call read.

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

; Stores the data pointer of src into the storage dst names.
define internal void @fill(ptr nocapture readonly %dst, ptr nocapture readonly %src) #1 {
entry:
  %d = load ptr, ptr %dst
  %s = load ptr, ptr %src
  store ptr %s, ptr %d
  ret void
}

; Writes the storage out names.
define internal void @factor(ptr nocapture readonly %out) #1 {
entry:
  %data = load ptr, ptr %out
  store double 2.0, ptr %data
  ret void
}

define internal noalias ptr @makefactors(ptr %arr) #1 {
entry:
  %new = call noalias ptr @enzyme_allocator(i64 8)
  %other = call noalias ptr @enzyme_allocator(i64 8)
  store ptr %new, ptr %other
  call void @fill(ptr %other, ptr %arr)
  call void @factor(ptr %new)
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

; CHECK: define internal {{.*}} @augmented_sqdist(
; CHECK: call {{.*}} @malloc(
