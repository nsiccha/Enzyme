; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s; fi

; %blk lives in the entry block, but its lifetime is one iteration of %loop,
; so it is rematerialized in each iteration of the reverse. The trip count of
; the inner loop %scale is loaded from %blk after the call. @f overwrites %m
; after @colscale, so @colscale is differentiated in split mode and %pv is
; cached for every iteration of both loops. %len differs between iterations of
; %loop and %blk holds it only within an iteration: the cache of %pv must not
; be sized by a load of %blk hoisted to the entry block, before %blk is
; written.

%Col = type { ptr, i64 }

define void @sub_sq(ptr %dst, ptr %w) {
entry:
  %data = load ptr, ptr %dst, align 8
  %rowsp = getelementptr inbounds i8, ptr %dst, i64 8
  %rows = load i64, ptr %rowsp, align 8
  %c = icmp sgt i64 %rows, 0
  br i1 %c, label %loop, label %exit

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %pi = getelementptr inbounds double, ptr %data, i64 %i
  %wi = getelementptr inbounds double, ptr %w, i64 %i
  %v = load double, ptr %pi, align 8
  %wv = load double, ptr %wi, align 8
  %sq = fmul double %wv, %wv
  %nv = fsub double %v, %sq
  store double %nv, ptr %pi, align 8
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, %rows
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

define void @colscale(ptr %m, ptr %w, i64 %n) {
entry:
  %blk = alloca %Col, align 8
  %rowsp = getelementptr inbounds i8, ptr %blk, i64 8
  br label %loop

loop:
  %k = phi i64 [ 0, %entry ], [ %k.next, %latch ]
  %k.next = add nuw nsw i64 %k, 1
  call void @llvm.lifetime.start.p0(i64 16, ptr %blk)
  %rs = sub i64 %n, %k.next
  %row = mul i64 %k, %n
  %dk = add i64 %row, %k
  %dp = getelementptr inbounds double, ptr %m, i64 %dk
  %below = getelementptr inbounds double, ptr %dp, i64 1
  store ptr %below, ptr %blk, align 8
  store i64 %rs, ptr %rowsp, align 8
  call void @sub_sq(ptr %blk, ptr %w)
  %p = load ptr, ptr %blk, align 8
  %len = load i64, ptr %rowsp, align 8
  %x = load double, ptr %dp, align 8
  %has = icmp sgt i64 %len, 0
  br i1 %has, label %scale, label %latch

scale:
  %j = phi i64 [ 0, %loop ], [ %j.next, %scale ]
  %pj = getelementptr inbounds double, ptr %p, i64 %j
  %pv = load double, ptr %pj, align 8
  %pd = fmul double %pv, %x
  store double %pd, ptr %pj, align 8
  %j.next = add nuw nsw i64 %j, 1
  %jd = icmp eq i64 %j.next, %len
  br i1 %jd, label %latch, label %scale

latch:
  call void @llvm.lifetime.end.p0(i64 16, ptr %blk)
  %kd = icmp eq i64 %k.next, %n
  br i1 %kd, label %exit, label %loop

exit:
  ret void
}

define double @f(ptr %m, ptr %w, i64 %n) {
entry:
  call void @colscale(ptr %m, ptr %w, i64 %n)
  %v = load double, ptr %m, align 8
  %v2 = fmul double %v, %v
  store double %v2, ptr %m, align 8
  %last = getelementptr inbounds double, ptr %m, i64 1
  %l = load double, ptr %last, align 8
  %r = fadd double %v2, %l
  ret double %r
}

define void @dsquare(ptr %m, ptr %dm, ptr %w, ptr %dw, i64 %n) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @f, ptr %m, ptr %dm, ptr %w, ptr %dw, i64 %n)
  ret void
}

declare double @__enzyme_autodiff(...)
declare void @llvm.lifetime.start.p0(i64, ptr)
declare void @llvm.lifetime.end.p0(i64, ptr)

; The inner trip count is reloaded from %blk inside %loop, where %blk holds
; this iteration's contents, and never in the entry block before %blk is
; written, neither for the cache in the augmented primal nor in the reverse.

; CHECK-LABEL: define internal {{.*}} @augmented_colscale(
; CHECK-NEXT: entry:
; CHECK-NOT: load i64, ptr %rowsp,
; CHECK: {{^}}loop:
; CHECK: store i64 %rs, ptr %rowsp,
; CHECK: %len = load i64, ptr %rowsp,

; CHECK-LABEL: define internal void @diffecolscale(
; CHECK-NEXT: entry:
; CHECK-NOT: load i64, ptr %rowsp,
; CHECK: {{^}}loop:
; CHECK: %len = load i64, ptr %rowsp,
