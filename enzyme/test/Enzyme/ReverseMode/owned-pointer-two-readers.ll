; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s; fi

; The same write follows both calls. Its target is fresh for the first
; reader, but the second reads the very array the write changes. Reusing
; the loaded pointer's source must not reuse the answer for the first call.
declare void @__enzyme_autodiff(...)
declare noalias ptr @malloc(i64)
declare void @consume(ptr) readonly nofree "enzyme_inactive"

define internal double @sqdist(ptr %arr, double %m) readonly {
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

define double @f(ptr %arr, double %m, i1 %c) {
entry:
  %r = call double @sqdist(ptr %arr, double %m)
  %obj = call noalias ptr @malloc(i64 24)
  %inline = getelementptr inbounds i8, ptr %obj, i64 16
  store ptr %inline, ptr %obj
  %np = getelementptr inbounds i8, ptr %obj, i64 8
  store i64 1, ptr %np
  store double 3.0, ptr %inline
  %s = call double @sqdist(ptr %obj, double %m)
  br i1 %c, label %write, label %exit
write:
  %buffer = load ptr, ptr %obj
  store double 0.0, ptr %buffer
  call void @consume(ptr %buffer)
  br label %exit
exit:
  %sum = fadd double %r, %s
  ret double %sum
}

define void @test(ptr %arr, double %m, i1 %c) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_const", ptr %arr, double %m, i1 %c)
  ret void
}

; CHECK-LABEL: define internal {{.*}} @diffef(
; CHECK: call void @augmented_sqdist{{.*}}({{.*}}%arr,
; CHECK: call { i64, {{.*}} } @augmented_sqdist{{.*}}({{.*}}%obj,

; The owner cannot repeat, but the load can. The store after it changes
; the data pointer for the next iteration to point into the input.
define double @repeat(ptr %arr, double %m, i64 %n) {
entry:
  %r = call double @sqdist(ptr %arr, double %m)
  %input = load ptr, ptr %arr
  %obj = call noalias ptr @malloc(i64 16)
  %inline = getelementptr inbounds i8, ptr %obj, i64 8
  store ptr %inline, ptr %obj
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %buffer = load ptr, ptr %obj
  store double 0.0, ptr %buffer
  store ptr %input, ptr %obj
  %inc = add nuw i64 %i, 1
  %done = icmp eq i64 %inc, %n
  br i1 %done, label %exit, label %loop
exit:
  ret double %r
}

define void @test_repeat(ptr %arr, double %m, i64 %n) {
entry:
  call void (...) @__enzyme_autodiff(ptr @repeat, metadata !"enzyme_const", ptr %arr, double %m, i64 %n)
  ret void
}

; CHECK-LABEL: define internal {{.*}} @differepeat(
; CHECK: call { i64, {{.*}} } @augmented_sqdist{{.*}}({{.*}}%arr,
