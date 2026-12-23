; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s; fi

; Two calls precede one write through the merged header of an array allocated
; on either of two branches. Whether the header still names the storage of that
; array at the write is the same question for both calls. In @kept it does, so
; neither call caches what it read. @replaced stores the input's data pointer
; into the header first, so both calls do.
; In @cycle the write comes before the call in the loop body: it follows the
; call only around the loop.

declare void @__enzyme_autodiff(...)
declare noalias ptr @enzyme_allocator(i64) #0
declare void @consume(ptr) readonly nofree "enzyme_inactive"
declare void @free(ptr)

define internal double @kept_first(ptr %arr, double %m) {
entry:
  %data = load ptr, ptr %arr
  %y = load double, ptr %data
  %d = fsub double %y, %m
  %sq = fmul double %d, %d
  ret double %sq
}

define internal double @kept_second(ptr %arr, double %m) {
entry:
  %data = load ptr, ptr %arr
  %y = load double, ptr %data
  %d = fsub double %y, %m
  %sq = fmul double %d, %d
  ret double %sq
}

define internal double @replaced_first(ptr %arr, double %m) {
entry:
  %data = load ptr, ptr %arr
  %y = load double, ptr %data
  %d = fsub double %y, %m
  %sq = fmul double %d, %d
  ret double %sq
}

define internal double @replaced_second(ptr %arr, double %m) {
entry:
  %data = load ptr, ptr %arr
  %y = load double, ptr %data
  %d = fsub double %y, %m
  %sq = fmul double %d, %d
  ret double %sq
}

define internal double @cycle_call(ptr %data, double %m) {
entry:
  %y = load double, ptr %data
  %d = fsub double %y, %m
  %sq = fmul double %d, %d
  ret double %sq
}

define double @kept(ptr %arr, double %m, i1 %c) {
entry:
  %r1 = call double @kept_first(ptr %arr, double %m)
  %r2 = call double @kept_second(ptr %arr, double %m)
  br i1 %c, label %a, label %b
a:
  %out.a = call noalias ptr @enzyme_allocator(i64 8), !enzyme_deallocator_fn !0
  br label %join
b:
  %out.b = call noalias ptr @enzyme_allocator(i64 16), !enzyme_deallocator_fn !0
  br label %join
join:
  %out = phi ptr [ %out.a, %a ], [ %out.b, %b ]
  %dst = load ptr, ptr %out
  store double 1.0, ptr %dst
  call void @consume(ptr %out)
  %r = fadd double %r1, %r2
  ret double %r
}

define double @replaced(ptr %arr, double %m, i1 %c) {
entry:
  %data = load ptr, ptr %arr
  %r1 = call double @replaced_first(ptr %arr, double %m)
  %r2 = call double @replaced_second(ptr %arr, double %m)
  br i1 %c, label %a, label %b
a:
  %out.a = call noalias ptr @enzyme_allocator(i64 8), !enzyme_deallocator_fn !0
  br label %join
b:
  %out.b = call noalias ptr @enzyme_allocator(i64 16), !enzyme_deallocator_fn !0
  br label %join
join:
  %out = phi ptr [ %out.a, %a ], [ %out.b, %b ]
  store ptr %data, ptr %out
  %dst = load ptr, ptr %out
  store double 1.0, ptr %dst
  call void @consume(ptr %out)
  %r = fadd double %r1, %r2
  ret double %r
}

define double @cycle(ptr %data, double %m, i64 %n) {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %acc = phi double [ 0.0, %entry ], [ %acc.next, %loop ]
  %x = load double, ptr %data
  %h = fmul double %x, 5.000000e-01
  store double %h, ptr %data
  %r = call double @cycle_call(ptr %data, double %m)
  %acc.next = fadd double %acc, %r
  %inc = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %inc, %n
  br i1 %done, label %exit, label %loop
exit:
  ret double %acc.next
}

define void @test(ptr %arr, ptr %data, double %m, i1 %c, i64 %n) {
entry:
  call void (...) @__enzyme_autodiff(ptr @kept, metadata !"enzyme_const", ptr %arr, double %m, metadata !"enzyme_const", i1 %c)
  call void (...) @__enzyme_autodiff(ptr @replaced, metadata !"enzyme_const", ptr %arr, double %m, metadata !"enzyme_const", i1 %c)
  call void (...) @__enzyme_autodiff(ptr @cycle, metadata !"enzyme_const", ptr %data, double %m, i64 %n)
  ret void
}

attributes #0 = { inaccessiblememonly "enzyme_allocator"="0" "enzyme_deallocator"="-1" "enzyme_fresh_pointer"="0" "enzyme_inactive" }

!0 = !{ptr @free}

; CHECK: define internal void @augmented_kept_second(
; CHECK-NEXT: entry:
; CHECK-NEXT: ret void
; CHECK: define internal { double } @diffekept_second(
; CHECK: %y = load double

; CHECK: define internal void @augmented_kept_first(
; CHECK-NEXT: entry:
; CHECK-NEXT: ret void
; CHECK: define internal { double } @diffekept_first(
; CHECK: %y = load double

; CHECK: define internal double @augmented_replaced_second(
; CHECK: %d = fsub double %y, %m
; CHECK-NEXT: ret double %d
; CHECK: define internal { double } @differeplaced_second(ptr {{.*}}, double %m, double %differeturn, double %d)

; CHECK: define internal double @augmented_replaced_first(
; CHECK: %d = fsub double %y, %m
; CHECK-NEXT: ret double %d
; CHECK: define internal { double } @differeplaced_first(ptr {{.*}}, double %m, double %differeturn, double %d)

; CHECK: define internal double @augmented_cycle_call(
; CHECK: %d = fsub double %y, %m
; CHECK-NEXT: ret double %d
; CHECK: define internal { double } @diffecycle_call(ptr {{.*}}, double %m, double %differeturn, double %d)
