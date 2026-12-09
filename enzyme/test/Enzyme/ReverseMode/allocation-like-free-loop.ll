; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | %FileCheck %s; fi

; A program's own allocator, registered with __enzyme_allocation_like, whose
; deallocator the program also calls: each iteration takes a block from the
; workspace, uses it and gives it back, so the next iteration can reuse it.
; The deallocator takes the workspace first and the block second ("0,-1").
; Enzyme treats its calls as frees: it frees each shadow block with the same
; deallocator and workspace, and asks for no derivative of the deallocator.
;
;   double f(struct ws *w, const double *x, long n) {
;     double s = 0;
;     for (long k = 0; k < n; ++k) {
;       double *t = ws_alloc(w, sizeof(double));
;       *t = x[k] * x[k];
;       s += *t;
;       ws_free(w, t);
;     }
;     return s;
;   }

@.str = private unnamed_addr constant [5 x i8] c"0,-1\00"
@__enzyme_allocation_like = global [4 x ptr] [ptr @ws_alloc, ptr inttoptr (i64 1 to ptr), ptr @.str, ptr @ws_free]

declare ptr @ws_alloc(ptr, i64)
declare void @ws_free(ptr, ptr)

define double @f(ptr %ws, ptr %x, i64 %n) {
entry:
  br label %loop

loop:
  %k = phi i64 [ 0, %entry ], [ %k.next, %loop ]
  %s = phi double [ 0.000000e+00, %entry ], [ %s.next, %loop ]
  %t = call ptr @ws_alloc(ptr %ws, i64 8)
  %xk.p = getelementptr inbounds double, ptr %x, i64 %k
  %xk = load double, ptr %xk.p, align 8
  %sq = fmul double %xk, %xk
  store double %sq, ptr %t, align 8
  %tv = load double, ptr %t, align 8
  call void @ws_free(ptr %ws, ptr %t)
  %s.next = fadd double %s, %tv
  %k.next = add nuw nsw i64 %k, 1
  %more = icmp slt i64 %k.next, %n
  br i1 %more, label %loop, label %exit

exit:
  ret double %s.next
}

declare double @__enzyme_autodiff(...)

define double @df(ptr %ws, ptr %x, ptr %dx, i64 %n) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_const", ptr %ws, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i64 %n)
  ret double %r
}

; The program's call goes through a forwarding function that takes the block
; first and is registered as "free".
; CHECK-LABEL: define double @f(
; CHECK: call void @ws_free.enzyme_free(ptr %t, ptr %ws)

; CHECK-LABEL: define {{.*}}void @ws_free.enzyme_free(ptr %0, ptr %1)
; CHECK-NEXT: entry:
; CHECK-NEXT:   call void @ws_free(ptr %1, ptr %0)
; CHECK-NEXT:   ret void

; Each iteration's shadow block comes from the workspace and goes back to it.
; CHECK-LABEL: define internal void @diffef(
; CHECK: %"t'mi" = call {{.*}}ptr @ws_alloc(ptr %ws, i64 8)
; CHECK: call void @ws_free(ptr {{(nonnull )?}}%ws, ptr %"t'mi")
