; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | %FileCheck %s; fi

; A free-list workspace defined in the module, registered as an allocator
; whose deallocator ws_give(block, workspace) is "free". Word 0 of a block
; holds its size class while the block is in use and the list link while it
; waits on a list. Enzyme does not differentiate either body, so neither may
; decide a derivative:
;   - @scaled reads an enzyme_const scale, then gives back the block it
;     took. Whether that free can overwrite the scale is not decided from
;     the deallocator's body, in which one word is both an integer and a
;     pointer.
;   - @in_context keeps the enzyme_const workspace in a context beside the
;     blocks taken from it. A call that gives a block back neither reads nor
;     publishes the workspace pointer, also when its body is visible.
;
;   struct ws { void *head[48]; };
;   void *ws_take(struct ws *w, size_t bytes) {
;     long c = 4; while (((size_t)1 << c) < bytes + 16) ++c;
;     void *b = w->head[c];
;     if (b) w->head[c] = *(void **)b; else b = malloc((size_t)1 << c);
;     *(long *)b = c; return (char *)b + 16;
;   }
;   void ws_give(void *p, struct ws *w) {
;     void *b = (char *)p - 16; long c = *(long *)b;
;     *(void **)b = w->head[c]; w->head[c] = b;
;   }
;   double scaled(struct ws *w, const double *x, const double *scale) {
;     double *t = ws_take(w, sizeof(double));
;     *t = *x * *scale;
;     double r = *t;
;     ws_give(t, w);
;     return r;
;   }
;   struct owner { struct owner *next; double v; };
;   struct context { struct owner *first; struct ws *w; };
;   double *take_value(struct context *ctx) {
;     struct owner *o = ws_take(ctx->w, sizeof(struct owner));
;     o->next = ctx->first; ctx->first = o; return &o->v;
;   }
;   void release_all(struct context *ctx) {
;     for (struct owner *o = ctx->first; o;) {
;       struct owner *nx = o->next; ws_give(o, ctx->w); o = nx;
;     }
;     ctx->first = 0;
;   }
;   double in_context(struct ws *w, const double *x, long n) {
;     struct context ctx = {0, w};
;     double s = 0;
;     for (long k = 0; k < n; ++k) {
;       double *v = take_value(&ctx); *v = x[k] * x[k]; s += *v * x[k];
;     }
;     release_all(&ctx);
;     return s;
;   }

%struct.context = type { ptr, ptr }
%struct.owner = type { ptr, double }

@.str = private unnamed_addr constant [5 x i8] c"free\00"
@__enzyme_function_like = global [2 x ptr] [ptr @ws_give, ptr @.str]
@.str.1 = private unnamed_addr constant [5 x i8] c"-1,0\00"
@__enzyme_allocation_like = global [4 x ptr] [ptr @ws_take, ptr inttoptr (i64 1 to ptr), ptr @.str.1, ptr @ws_give]

declare noalias ptr @malloc(i64)
declare double @llvm.fmuladd.f64(double, double, double)

define ptr @ws_take(ptr %w, i64 %bytes) noinline {
entry:
  %need = add i64 %bytes, 16
  br label %class

class:
  %c = phi i64 [ 4, %entry ], [ %c.next, %class ]
  %size = shl nuw i64 1, %c
  %small = icmp ult i64 %size, %need
  %c.next = add nuw nsw i64 %c, 1
  br i1 %small, label %class, label %found

found:
  %head = getelementptr inbounds [48 x ptr], ptr %w, i64 0, i64 %c
  %b.list = load ptr, ptr %head, align 8
  %empty = icmp eq ptr %b.list, null
  br i1 %empty, label %fresh, label %pop

pop:
  %link = load ptr, ptr %b.list, align 8
  store ptr %link, ptr %head, align 8
  br label %done

fresh:
  %b.new = call ptr @malloc(i64 %size)
  br label %done

done:
  %b = phi ptr [ %b.list, %pop ], [ %b.new, %fresh ]
  store i64 %c, ptr %b, align 8
  %p = getelementptr inbounds i8, ptr %b, i64 16
  ret ptr %p
}

define void @ws_give(ptr %p, ptr %w) noinline {
entry:
  %b = getelementptr inbounds i8, ptr %p, i64 -16
  %c = load i64, ptr %b, align 8
  %head = getelementptr inbounds [48 x ptr], ptr %w, i64 0, i64 %c
  %first = load ptr, ptr %head, align 8
  store ptr %first, ptr %b, align 8
  store ptr %b, ptr %head, align 8
  ret void
}

define double @scaled(ptr %w, ptr %x, ptr %scale) {
entry:
  %t = call ptr @ws_take(ptr %w, i64 8)
  %xv = load double, ptr %x, align 8
  %c = load double, ptr %scale, align 8
  %v = fmul double %xv, %c
  store double %v, ptr %t, align 8
  %r = load double, ptr %t, align 8
  call void @ws_give(ptr %t, ptr %w)
  ret double %r
}

define ptr @take_value(ptr %ctx) noinline {
entry:
  %w.p = getelementptr inbounds %struct.context, ptr %ctx, i64 0, i32 1
  %w = load ptr, ptr %w.p, align 8
  %o = call ptr @ws_take(ptr %w, i64 16)
  %first = load ptr, ptr %ctx, align 8
  store ptr %first, ptr %o, align 8
  store ptr %o, ptr %ctx, align 8
  %v = getelementptr inbounds %struct.owner, ptr %o, i64 0, i32 1
  ret ptr %v
}

define void @release_all(ptr %ctx) noinline {
entry:
  %first = load ptr, ptr %ctx, align 8
  %none = icmp eq ptr %first, null
  br i1 %none, label %exit, label %loop

loop:
  %o = phi ptr [ %first, %entry ], [ %next, %loop ]
  %next = load ptr, ptr %o, align 8
  %w.p = getelementptr inbounds %struct.context, ptr %ctx, i64 0, i32 1
  %w = load ptr, ptr %w.p, align 8
  call void @ws_give(ptr %o, ptr %w)
  %last = icmp eq ptr %next, null
  br i1 %last, label %exit, label %loop

exit:
  store ptr null, ptr %ctx, align 8
  ret void
}

define double @in_context(ptr %w, ptr %x, i64 %n) {
entry:
  %ctx = alloca %struct.context, align 8
  store ptr null, ptr %ctx, align 8
  %w.p = getelementptr inbounds %struct.context, ptr %ctx, i64 0, i32 1
  store ptr %w, ptr %w.p, align 8
  br label %loop

loop:
  %k = phi i64 [ 0, %entry ], [ %k.next, %loop ]
  %s = phi double [ 0.000000e+00, %entry ], [ %s.next, %loop ]
  %v = call ptr @take_value(ptr %ctx)
  %xk.p = getelementptr inbounds double, ptr %x, i64 %k
  %xk = load double, ptr %xk.p, align 8
  %sq = fmul double %xk, %xk
  store double %sq, ptr %v, align 8
  %xk2 = load double, ptr %xk.p, align 8
  %s.next = call double @llvm.fmuladd.f64(double %sq, double %xk2, double %s)
  %k.next = add nuw nsw i64 %k, 1
  %more = icmp slt i64 %k.next, %n
  br i1 %more, label %loop, label %exit

exit:
  call void @release_all(ptr %ctx)
  ret double %s.next
}

declare double @__enzyme_autodiff(...)

define double @dscaled(ptr %w, ptr %x, ptr %dx, ptr %scale) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @scaled, metadata !"enzyme_const", ptr %w, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %scale)
  ret double %r
}

define double @din_context(ptr %w, ptr %x, ptr %dx, i64 %n) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @in_context, metadata !"enzyme_const", ptr %w, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i64 %n)
  ret double %r
}

; CHECK-LABEL: define internal void @diffescaled(
; CHECK: %"t'mi" = call {{.*}}ptr @ws_take(ptr %w, i64 8)
; CHECK: call void @ws_give(ptr {{(nonnull )?}}%"t'mi", ptr %w)
; CHECK-NEXT: ret void

; The workspace slot of the context is proven to hold only the enzyme_const
; workspace, so the request is differentiated from the marked copies.
; CHECK-LABEL: define internal void @diffein_context.constplaces(ptr "enzyme_constant_argument_data" %w,

; CHECK-LABEL: define internal {{.*}}@augmented_take_value.constplaces(
; CHECK-DAG: %"o'mi" = call {{.*}}ptr @ws_take(ptr %w, i64 16)
; CHECK-DAG: %o = call {{.*}}ptr @ws_take(ptr %w, i64 16)

; CHECK-LABEL: define internal void @diffetake_value.constplaces(
; CHECK-DAG: call void @ws_give(ptr {{(nonnull )?}}%"o'mi", ptr %w)
; CHECK-DAG: call void @ws_give(ptr %o, ptr %w)
