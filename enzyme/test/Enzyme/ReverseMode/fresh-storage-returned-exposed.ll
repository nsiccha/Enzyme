; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s; fi

; A function with a body returns a new array whose storage it made the input's
; data before the call. A store into that storage after the call overwrites
; what the call read, so what it read is cached: the function's promise covers
; the array's field, not where else the storage it points to went.

declare void @__enzyme_autodiff(...)
declare noalias ptr @enzyme_allocator(i64) #0
declare void @free(ptr)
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

; Returns a new array after making its storage the input's data.
define internal noalias ptr @initexpose(ptr %arr) #1 {
entry:
  %new = call noalias ptr @enzyme_allocator(i64 8), !enzyme_deallocator_fn !0
  %dst = load ptr, ptr %new
  store double 0.0, ptr %dst
  store ptr %dst, ptr %arr
  ret ptr %new
}

define double @f(ptr %arr, double %m) {
entry:
  %new = call ptr @initexpose(ptr %arr)
  %r = call double @sqdist(ptr %arr, double %m)
  %d = load ptr, ptr %new
  store double 1.0, ptr %d
  call void @consume(ptr %new)
  ret double %r
}

define void @test(ptr %arr, double %m) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_const", ptr %arr, double %m)
  ret void
}

attributes #0 = { inaccessiblememonly "enzyme_allocator"="0" "enzyme_deallocator"="-1" "enzyme_fresh_pointer"="0" "enzyme_inactive" }
attributes #1 = { "enzyme_inactive" }

!0 = !{ptr @free}

; CHECK: define internal {{.*}} @augmented_sqdist(
; CHECK: call {{.*}} @malloc(
