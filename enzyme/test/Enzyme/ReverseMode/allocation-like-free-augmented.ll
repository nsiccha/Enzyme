; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | %FileCheck %s; fi

; The augmented forward pass of a callee allocates the shadow of a block that
; holds pointers, from the program's own allocator, and initializes it there;
; the callee's reverse pass makes that shadow again. The forward shadow never
; reaches the tape, so the augmented pass gives it back where the primal
; block is given back, with the deallocator's other argument (the workspace):
; otherwise every call of the callee would leak one block.
;
;   double inner(struct ws *w, const double *x, long n) {
;     const double **rows = ws_alloc(w, n * sizeof(double *));
;     for (long i = 0; i < n; ++i) rows[i] = x + i;
;     double s = 0;
;     for (long i = 0; i < n; ++i) s += *rows[i] * *rows[n - 1 - i];
;     ws_free(w, rows);
;     return s;
;   }

@.str = private unnamed_addr constant [5 x i8] c"0,-1\00"
@__enzyme_allocation_like = global [4 x ptr] [ptr @ws_alloc, ptr inttoptr (i64 1 to ptr), ptr @.str, ptr @ws_free]

declare ptr @ws_alloc(ptr, i64)
declare void @ws_free(ptr, ptr)
declare double @llvm.fmuladd.f64(double, double, double)

define double @inner(ptr %ws, ptr %x, i64 %n) noinline {
entry:
  %bytes = shl i64 %n, 3
  %rows = call ptr @ws_alloc(ptr %ws, i64 %bytes)
  br label %fill

fill:
  %i = phi i64 [ 0, %entry ], [ %i.next, %fill ]
  %xi = getelementptr inbounds double, ptr %x, i64 %i
  %slot = getelementptr inbounds ptr, ptr %rows, i64 %i
  store ptr %xi, ptr %slot, align 8
  %i.next = add nuw nsw i64 %i, 1
  %fill.more = icmp slt i64 %i.next, %n
  br i1 %fill.more, label %fill, label %sum

sum:
  %j = phi i64 [ 0, %fill ], [ %j.next, %sum ]
  %s = phi double [ 0.000000e+00, %fill ], [ %s.next, %sum ]
  %a.slot = getelementptr inbounds ptr, ptr %rows, i64 %j
  %a.p = load ptr, ptr %a.slot, align 8
  %a = load double, ptr %a.p, align 8
  %nj = xor i64 %j, -1
  %rj = add i64 %nj, %n
  %b.slot = getelementptr inbounds ptr, ptr %rows, i64 %rj
  %b.p = load ptr, ptr %b.slot, align 8
  %b = load double, ptr %b.p, align 8
  %s.next = call double @llvm.fmuladd.f64(double %a, double %b, double %s)
  %j.next = add nuw nsw i64 %j, 1
  %sum.more = icmp slt i64 %j.next, %n
  br i1 %sum.more, label %sum, label %exit

exit:
  call void @ws_free(ptr %ws, ptr %rows)
  ret double %s.next
}

define double @outer(ptr %ws, ptr %x, i64 %n, i64 %iters) {
entry:
  br label %loop

loop:
  %k = phi i64 [ 0, %entry ], [ %k.next, %loop ]
  %s = phi double [ 0.000000e+00, %entry ], [ %s.next, %loop ]
  %v = call double @inner(ptr %ws, ptr %x, i64 %n)
  %k.next = add nuw nsw i64 %k, 1
  %w = sitofp i64 %k.next to double
  %s.next = call double @llvm.fmuladd.f64(double %v, double %w, double %s)
  %more = icmp slt i64 %k.next, %iters
  br i1 %more, label %loop, label %exit

exit:
  ret double %s.next
}

declare double @__enzyme_autodiff(...)

define double @douter(ptr %ws, ptr %x, ptr %dx, i64 %n, i64 %iters) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @outer, metadata !"enzyme_const", ptr %ws, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i64 %n, metadata !"enzyme_const", i64 %iters)
  ret double %r
}

; CHECK-LABEL: define internal {{.*}}@augmented_inner(
; CHECK-DAG: %"rows'mi" = call {{.*}}ptr @ws_alloc(ptr %ws, i64 %bytes)
; CHECK-DAG: %rows = call {{.*}}ptr @ws_alloc(ptr %ws, i64 %bytes)
; CHECK: call void @ws_free.enzyme_free(ptr %rows, ptr %ws)
; CHECK-NEXT: call void @ws_free.enzyme_free(ptr %"rows'mi", ptr %ws)

; The reverse pass makes and frees its own shadow.
; CHECK-LABEL: define internal void @diffeinner(
; CHECK: %"rows'mi" = call {{.*}}ptr @ws_alloc(ptr %ws, i64 %bytes)
; CHECK: call void @ws_free(ptr {{(nonnull )?}}%ws, ptr %"rows'mi")
