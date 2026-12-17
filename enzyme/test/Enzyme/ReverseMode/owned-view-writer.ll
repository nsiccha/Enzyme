; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s; fi

; A function that factors part of a new array through a view of it, passed by
; reference through a stack slot, writes only memory new to it: the slot's
; field holds the array when the factoring call runs, so the storage that call
; writes is the array's. A later call to it cannot overwrite what an earlier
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

declare void @lapack_factor(ptr nocapture) argmemonly nofree nounwind "enzyme_inactive"

; Factors the elements of the view it receives by reference: a struct whose
; first field holds the parent array and whose second holds an offset. Like
; LAPACK.potrf! on a reshaped view in Julia, it loads the parent, then the
; parent's data pointer, and passes the elements to an argmemonly routine.
define internal void @factorview(ptr nocapture readonly %view) #1 {
entry:
  %parent = load ptr, ptr %view
  %offp = getelementptr inbounds i8, ptr %view, i64 8
  %off = load i64, ptr %offp
  %data = load ptr, ptr %parent
  %p = getelementptr inbounds double, ptr %data, i64 %off
  call void @lapack_factor(ptr %p)
  ret void
}

; Builds a view of the whole array its argument names and factors it.
define internal void @factor(ptr %out) #1 {
entry:
  %view = alloca { ptr, i64 }
  store ptr %out, ptr %view
  %offp = getelementptr inbounds i8, ptr %view, i64 8
  store i64 0, ptr %offp
  call void @factorview(ptr %view)
  ret void
}

define internal noalias ptr @makefactors(ptr %arr) #1 {
entry:
  %new = call noalias ptr @enzyme_allocator(i64 8)
  %dst = load ptr, ptr %new
  store double 1.0, ptr %dst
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

; CHECK: define internal void @augmented_sqdist(
; CHECK-NOT: malloc
; CHECK: }
; CHECK: define internal { double } @diffesqdist(
; CHECK: %y_unwrap = load double
