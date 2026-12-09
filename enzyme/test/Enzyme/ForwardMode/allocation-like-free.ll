; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | %FileCheck %s; fi

; Forward mode frees each shadow with the free that frees its primal. Here one
; function gives a block back to the program's own allocator, whose
; deallocator takes the block first and the workspace second ("-1,0"), and
; frees another with the C library's free. Each free gets its own checked-free
; helper: one keyed only on the name "free" would serve both, with the other
; function's argument list.
;
;   double f(struct ws *w, const double *x, long n) {
;     double *a = ws_alloc(w, n * sizeof(double));
;     double *b = malloc(n * sizeof(double));
;     for (long i = 0; i < n; ++i) { a[i] = x[i] * x[i]; b[i] = a[i] * x[i]; }
;     double s = 0;
;     for (long i = 0; i < n; ++i) s += a[i] * b[i];
;     free(b);
;     ws_release(a, w);
;     return s;
;   }

@.str = private unnamed_addr constant [5 x i8] c"-1,0\00"
@__enzyme_allocation_like = global [4 x ptr] [ptr @ws_alloc, ptr inttoptr (i64 1 to ptr), ptr @.str, ptr @ws_release]

declare ptr @ws_alloc(ptr, i64)
declare void @ws_release(ptr, ptr)
declare noalias ptr @malloc(i64)
declare void @free(ptr)

define double @f(ptr %ws, ptr %x, i64 %n) {
entry:
  %bytes = shl i64 %n, 3
  %a = call ptr @ws_alloc(ptr %ws, i64 %bytes)
  %b = call ptr @malloc(i64 %bytes)
  br label %fill

fill:
  %i = phi i64 [ 0, %entry ], [ %i.next, %fill ]
  %xi.p = getelementptr inbounds double, ptr %x, i64 %i
  %xi = load double, ptr %xi.p, align 8
  %ai = fmul double %xi, %xi
  %ai.p = getelementptr inbounds double, ptr %a, i64 %i
  store double %ai, ptr %ai.p, align 8
  %bi = fmul double %ai, %xi
  %bi.p = getelementptr inbounds double, ptr %b, i64 %i
  store double %bi, ptr %bi.p, align 8
  %i.next = add nuw nsw i64 %i, 1
  %fill.more = icmp slt i64 %i.next, %n
  br i1 %fill.more, label %fill, label %sum

sum:
  %j = phi i64 [ 0, %fill ], [ %j.next, %sum ]
  %s = phi double [ 0.000000e+00, %fill ], [ %s.next, %sum ]
  %aj.p = getelementptr inbounds double, ptr %a, i64 %j
  %aj = load double, ptr %aj.p, align 8
  %bj.p = getelementptr inbounds double, ptr %b, i64 %j
  %bj = load double, ptr %bj.p, align 8
  %p = fmul double %aj, %bj
  %s.next = fadd double %s, %p
  %j.next = add nuw nsw i64 %j, 1
  %sum.more = icmp slt i64 %j.next, %n
  br i1 %sum.more, label %sum, label %exit

exit:
  call void @free(ptr %b)
  call void @ws_release(ptr %a, ptr %ws)
  ret double %s.next
}

declare double @__enzyme_fwddiff(...)

define double @df(ptr %ws, ptr %x, ptr %dx, i64 %n) {
entry:
  %r = call double (...) @__enzyme_fwddiff(ptr @f, metadata !"enzyme_const", ptr %ws, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i64 %n)
  ret double %r
}

; CHECK-LABEL: define internal double @fwddiffef(
; CHECK: call void @free(ptr %b)
; CHECK: call void @ws_release(ptr %a, ptr %ws)

; CHECK-LABEL: define internal void @__enzyme_checked_free_1(ptr {{.*}}%0, ptr {{.*}}%1)
; CHECK: call void @free(ptr %1)

; CHECK-LABEL: define internal void @__enzyme_checked_free_1_ws_release(ptr {{.*}}%0, ptr {{.*}}%1, ptr %2)
; CHECK: call void @ws_release(ptr %1, ptr %2)
