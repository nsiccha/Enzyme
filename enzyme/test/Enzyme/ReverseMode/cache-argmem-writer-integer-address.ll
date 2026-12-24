; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s; fi

; scale writes only memory of its arguments, as filled in
; cache-argmem-writer-after-call.ll does, but it receives the address as an
; integer, as a Julia function receives a Ptr before Julia 1.12. An integer may
; be the address of any memory, here of the vector that squares read before. So
; the augmented squares keeps its elements.

declare void @__enzyme_autodiff(...)

; Returns the sum of the squares of the n doubles at y.
define internal double @squares(ptr %y, i64 %n) noinline {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %s = phi double [ 0.0, %entry ], [ %s.next, %loop ]
  %yp = getelementptr inbounds double, ptr %y, i64 %i
  %yv = load double, ptr %yp
  %sq = fmul double %yv, %yv
  %s.next = fadd double %s, %sq
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop
exit:
  ret double %s.next
}

; Multiplies the n doubles at the address by 3.
define internal void @scale(i64 %address, i64 %n) noinline {
entry:
  %y = inttoptr i64 %address to ptr
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %yp = getelementptr inbounds double, ptr %y, i64 %i
  %yv = load double, ptr %yp
  %scaled = fmul double %yv, 3.0
  store double %scaled, ptr %yp
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
}

define double @body(ptr %y, i64 %n) {
entry:
  %before = call double @squares(ptr %y, i64 %n)
  %address = ptrtoint ptr %y to i64
  call void @scale(i64 %address, i64 %n)
  %after = call double @squares(ptr %y, i64 %n)
  %sum = fadd double %before, %after
  ret double %sum
}

define void @test(ptr %y, ptr %dy, i64 %n) {
entry:
  call void (...) @__enzyme_autodiff(ptr @body, ptr %y, ptr %dy, i64 %n)
  ret void
}

; CHECK: define internal {{.*}} @augmented_squares(
; CHECK-NOT: {{^}}}{{$}}
; CHECK: = tail call noalias nonnull ptr @malloc(i64 %mallocsize), !enzyme_cache_alloc
