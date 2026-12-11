; RUN: if [ %llvmver -ge 16 ]; then %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S %s -o %t 2>&1 | %FileCheck %s --allow-empty && %lli %t; fi
;
; The differentiated function owns its arrays: each is one allocation, an
; owner header followed by the elements, and the owners are linked newest
; first through the context. One array holds the active doubles. Another holds
; views whose data pointers come from the enzyme_const rows and are only read
; as gather indices, at every 16 bytes after the header. Static activity sees
; one pointer through which both arrays are reached, so the constant pointers
; are stored into memory from which active pointers may be read back.
;
; The proof follows the views array as a strided field after the header, and
; a pointer walked through the doubles in steps of 64 bytes as one strided
; location instead of one offset per pass, which used to give up on every
; allocation linked to it. Without the proof this request is refused with
; "Mismatched activity" for the store of a row's data pointer. The program
; checks the gradient and that the rows are unchanged. (Storing the null
; first owner into the context, an integer, stays a warning.)
;
; CHECK-NOT: Mismatched activity for:   store ptr
; CHECK-NOT: error:
;
; // Arrays owned by the differentiated call, one allocation each, linked newest
; // first through an owner header in front of the elements. One array holds
; // active doubles; another holds views whose data pointers come from an
; // enzyme_const argument and are only read as gather indices.
; #include <stdlib.h>
; extern int enzyme_const, enzyme_dup;
; double __enzyme_autodiff(void *, ...);
; struct view { const long *data; long n; };
; struct owner { struct owner *next; unsigned long bytes; };
; struct context { struct owner *first; };
; __attribute__((noinline)) static double *doubles(struct context *c, long n) {
;   struct owner *o = malloc(16 + n * sizeof(double));
;   o->next = c->first; o->bytes = n * sizeof(double); c->first = o;
;   double *data = (double *)((char *)o + 16);
;   for (long i = 0; i < n; i++) data[i] = 0;
;   return data;
; }
; __attribute__((noinline)) static struct view *views(struct context *c, long n) {
;   struct owner *o = malloc(16 + n * sizeof(struct view));
;   o->next = c->first; o->bytes = n * sizeof(struct view); c->first = o;
;   struct view *data = (struct view *)((char *)o + 16);
;   for (long i = 0; i < n; i++) data[i] = (struct view){0, 0};
;   return data;
; }
; __attribute__((noinline)) static double gathered(const double *x, const struct view *rows, long n) {
;   double total = 0;
;   for (long r = 0; r < n; r++)
;     for (long j = 0; j < rows[r].n; j++) {
;       double v = x[rows[r].data[j]];
;       total += v * v;
;     }
;   return total;
; }
; double f(const double *x, const struct view *in, long n) {
;   struct context c = {0};
;   double *owned = doubles(&c, n);
;   for (long i = 0; i < n; i++) owned[i] = x[i];
;   struct view *rows = views(&c, n);
;   for (long r = 0; r < n; r++) rows[r] = (struct view){in[r].data, in[r].n};
;   // A pointer walk over the owned doubles, unrolled by eight.
;   double total = 0;
;   for (const double *p = owned; p + 8 <= owned + n; p += 8)
;     total += p[0] + p[1] + p[2] + p[3] + p[4] + p[5] + p[6] + p[7];
;   total += gathered(owned, rows, n);
;   while (c.first) { struct owner *next = c.first->next; free(c.first); c.first = next; }
;   return total;
; }
; int main(void) {
;   enum { N = 17 };
;   double x[N], dx[N] = {0}, expected[N] = {0};
;   long idx[2 * N];
;   struct view in[N];
;   for (long j = 0; j < N; j++) x[j] = 0.5 + 0.125 * j;
;   for (long j = 0; j < N; j++) {
;     idx[2 * j] = j; idx[2 * j + 1] = (j + 1) % N;
;     in[j] = (struct view){idx + 2 * j, 2};
;     expected[j] += 2 * x[j]; expected[(j + 1) % N] += 2 * x[(j + 1) % N];
;   }
;   for (long j = 0; j < N / 8 * 8; j++) expected[j] += 1;
;   __enzyme_autodiff((void *)f, enzyme_dup, x, dx, enzyme_const, in, enzyme_const, (long)N);
;   for (long j = 0; j < N; j++) {
;     double d = dx[j] - expected[j];
;     if (d > 1e-12 || d < -1e-12 || in[j].data != idx + 2 * j || in[j].n != 2) return 1;
;     if (idx[2 * j] != j || idx[2 * j + 1] != (j + 1) % N) return 2;
;   }
;   return 0;
; }

; ModuleID = 'owned-views.c'
source_filename = "owned-views.c"
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-linux-gnu"

%struct.context = type { ptr }
%struct.view = type { ptr, i64 }
%struct.owner = type { ptr, i64 }

@enzyme_dup = external local_unnamed_addr global i32, align 4
@enzyme_const = external local_unnamed_addr global i32, align 4

; Function Attrs: nounwind uwtable
define dso_local double @f(ptr nocapture noundef readonly %x, ptr nocapture noundef readonly %in, i64 noundef %n) #0 {
entry:
  %c = alloca %struct.context, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %c) #9
  store i64 0, ptr %c, align 8
  %call = call fastcc ptr @doubles(ptr noundef nonnull %c, i64 noundef %n)
  %cmp73 = icmp sgt i64 %n, 0
  br i1 %cmp73, label %for.body.preheader, label %for.cond.cleanup.thread

for.body.preheader:                               ; preds = %entry
  %call92 = ptrtoint ptr %call to i64
  %x93 = ptrtoint ptr %x to i64
  %min.iters.check = icmp ult i64 %n, 6
  %0 = sub i64 %call92, %x93
  %diff.check = icmp ult i64 %0, 32
  %or.cond = or i1 %min.iters.check, %diff.check
  br i1 %or.cond, label %for.body.preheader95, label %vector.ph

vector.ph:                                        ; preds = %for.body.preheader
  %n.vec = and i64 %n, 9223372036854775804
  br label %vector.body

vector.body:                                      ; preds = %vector.body, %vector.ph
  %index = phi i64 [ 0, %vector.ph ], [ %index.next, %vector.body ]
  %1 = getelementptr inbounds double, ptr %x, i64 %index
  %2 = getelementptr inbounds double, ptr %1, i64 2
  %wide.load = load <2 x double>, ptr %1, align 8, !tbaa !5
  %wide.load94 = load <2 x double>, ptr %2, align 8, !tbaa !5
  %3 = getelementptr inbounds double, ptr %call, i64 %index
  %4 = getelementptr inbounds double, ptr %3, i64 2
  store <2 x double> %wide.load, ptr %3, align 8, !tbaa !5
  store <2 x double> %wide.load94, ptr %4, align 8, !tbaa !5
  %index.next = add nuw i64 %index, 4
  %5 = icmp eq i64 %index.next, %n.vec
  br i1 %5, label %middle.block, label %vector.body, !llvm.loop !9

middle.block:                                     ; preds = %vector.body
  %cmp.n = icmp eq i64 %n.vec, %n
  br i1 %cmp.n, label %for.cond.cleanup, label %for.body.preheader95

for.body.preheader95:                             ; preds = %for.body.preheader, %middle.block
  %i.074.ph = phi i64 [ 0, %for.body.preheader ], [ %n.vec, %middle.block ]
  %xtraiter = and i64 %n, 3
  %lcmp.mod.not = icmp eq i64 %xtraiter, 0
  br i1 %lcmp.mod.not, label %for.body.prol.loopexit, label %for.body.prol

for.body.prol:                                    ; preds = %for.body.preheader95, %for.body.prol
  %i.074.prol = phi i64 [ %inc.prol, %for.body.prol ], [ %i.074.ph, %for.body.preheader95 ]
  %prol.iter = phi i64 [ %prol.iter.next, %for.body.prol ], [ 0, %for.body.preheader95 ]
  %arrayidx.prol = getelementptr inbounds double, ptr %x, i64 %i.074.prol
  %6 = load double, ptr %arrayidx.prol, align 8, !tbaa !5
  %arrayidx1.prol = getelementptr inbounds double, ptr %call, i64 %i.074.prol
  store double %6, ptr %arrayidx1.prol, align 8, !tbaa !5
  %inc.prol = add nuw nsw i64 %i.074.prol, 1
  %prol.iter.next = add i64 %prol.iter, 1
  %prol.iter.cmp.not = icmp eq i64 %prol.iter.next, %xtraiter
  br i1 %prol.iter.cmp.not, label %for.body.prol.loopexit, label %for.body.prol, !llvm.loop !13

for.body.prol.loopexit:                           ; preds = %for.body.prol, %for.body.preheader95
  %i.074.unr = phi i64 [ %i.074.ph, %for.body.preheader95 ], [ %inc.prol, %for.body.prol ]
  %7 = sub nsw i64 %i.074.ph, %n
  %8 = icmp ugt i64 %7, -4
  br i1 %8, label %for.cond.cleanup, label %for.body

for.cond.cleanup.thread:                          ; preds = %entry
  %call286 = call fastcc ptr @views(ptr noundef nonnull %c, i64 noundef %n)
  br label %for.cond.cleanup19

for.cond.cleanup:                                 ; preds = %for.body.prol.loopexit, %for.body, %middle.block
  %call2 = call fastcc ptr @views(ptr noundef nonnull %c, i64 noundef %n)
  br i1 %cmp73, label %for.body6.preheader, label %for.cond.cleanup19

for.body6.preheader:                              ; preds = %for.cond.cleanup
  %xtraiter96 = and i64 %n, 1
  %9 = icmp eq i64 %n, 1
  br i1 %9, label %for.cond16.preheader.unr-lcssa, label %for.body6.preheader.new

for.body6.preheader.new:                          ; preds = %for.body6.preheader
  %unroll_iter = and i64 %n, 9223372036854775806
  br label %for.body6

for.body:                                         ; preds = %for.body.prol.loopexit, %for.body
  %i.074 = phi i64 [ %inc.3, %for.body ], [ %i.074.unr, %for.body.prol.loopexit ]
  %arrayidx = getelementptr inbounds double, ptr %x, i64 %i.074
  %10 = load double, ptr %arrayidx, align 8, !tbaa !5
  %arrayidx1 = getelementptr inbounds double, ptr %call, i64 %i.074
  store double %10, ptr %arrayidx1, align 8, !tbaa !5
  %inc = add nuw nsw i64 %i.074, 1
  %arrayidx.1 = getelementptr inbounds double, ptr %x, i64 %inc
  %11 = load double, ptr %arrayidx.1, align 8, !tbaa !5
  %arrayidx1.1 = getelementptr inbounds double, ptr %call, i64 %inc
  store double %11, ptr %arrayidx1.1, align 8, !tbaa !5
  %inc.1 = add nuw nsw i64 %i.074, 2
  %arrayidx.2 = getelementptr inbounds double, ptr %x, i64 %inc.1
  %12 = load double, ptr %arrayidx.2, align 8, !tbaa !5
  %arrayidx1.2 = getelementptr inbounds double, ptr %call, i64 %inc.1
  store double %12, ptr %arrayidx1.2, align 8, !tbaa !5
  %inc.2 = add nuw nsw i64 %i.074, 3
  %arrayidx.3 = getelementptr inbounds double, ptr %x, i64 %inc.2
  %13 = load double, ptr %arrayidx.3, align 8, !tbaa !5
  %arrayidx1.3 = getelementptr inbounds double, ptr %call, i64 %inc.2
  store double %13, ptr %arrayidx1.3, align 8, !tbaa !5
  %inc.3 = add nuw nsw i64 %i.074, 4
  %exitcond.not.3 = icmp eq i64 %inc.3, %n
  br i1 %exitcond.not.3, label %for.cond.cleanup, label %for.body, !llvm.loop !15

for.cond16.preheader.unr-lcssa:                   ; preds = %for.body6, %for.body6.preheader
  %r.076.unr = phi i64 [ 0, %for.body6.preheader ], [ %inc14.1, %for.body6 ]
  %lcmp.mod97.not = icmp eq i64 %xtraiter96, 0
  br i1 %lcmp.mod97.not, label %for.cond16.preheader, label %for.body6.epil

for.body6.epil:                                   ; preds = %for.cond16.preheader.unr-lcssa
  %arrayidx7.epil = getelementptr inbounds %struct.view, ptr %call2, i64 %r.076.unr
  %arrayidx8.epil = getelementptr inbounds %struct.view, ptr %in, i64 %r.076.unr
  %14 = load ptr, ptr %arrayidx8.epil, align 8, !tbaa !16
  %n12.epil = getelementptr inbounds %struct.view, ptr %in, i64 %r.076.unr, i32 1
  %15 = load i64, ptr %n12.epil, align 8, !tbaa !20
  store ptr %14, ptr %arrayidx7.epil, align 8, !tbaa.struct !21
  %.compoundliteral.sroa.2.0.arrayidx7.sroa_idx.epil = getelementptr inbounds i8, ptr %arrayidx7.epil, i64 8
  store i64 %15, ptr %.compoundliteral.sroa.2.0.arrayidx7.sroa_idx.epil, align 8, !tbaa.struct !24
  br label %for.cond16.preheader

for.cond16.preheader:                             ; preds = %for.cond16.preheader.unr-lcssa, %for.body6.epil
  %add.ptr17 = getelementptr inbounds double, ptr %call, i64 %n
  %cmp18.not78 = icmp slt i64 %n, 8
  br i1 %cmp18.not78, label %for.cond.cleanup19, label %for.body20.preheader

for.body20.preheader:                             ; preds = %for.cond16.preheader
  %add.ptr77 = getelementptr inbounds double, ptr %call, i64 8
  br label %for.body20

for.body6:                                        ; preds = %for.body6, %for.body6.preheader.new
  %r.076 = phi i64 [ 0, %for.body6.preheader.new ], [ %inc14.1, %for.body6 ]
  %niter = phi i64 [ 0, %for.body6.preheader.new ], [ %niter.next.1, %for.body6 ]
  %arrayidx7 = getelementptr inbounds %struct.view, ptr %call2, i64 %r.076
  %arrayidx8 = getelementptr inbounds %struct.view, ptr %in, i64 %r.076
  %16 = load ptr, ptr %arrayidx8, align 8, !tbaa !16
  %n12 = getelementptr inbounds %struct.view, ptr %in, i64 %r.076, i32 1
  %17 = load i64, ptr %n12, align 8, !tbaa !20
  store ptr %16, ptr %arrayidx7, align 8, !tbaa.struct !21
  %.compoundliteral.sroa.2.0.arrayidx7.sroa_idx = getelementptr inbounds i8, ptr %arrayidx7, i64 8
  store i64 %17, ptr %.compoundliteral.sroa.2.0.arrayidx7.sroa_idx, align 8, !tbaa.struct !24
  %inc14 = or i64 %r.076, 1
  %arrayidx7.1 = getelementptr inbounds %struct.view, ptr %call2, i64 %inc14
  %arrayidx8.1 = getelementptr inbounds %struct.view, ptr %in, i64 %inc14
  %18 = load ptr, ptr %arrayidx8.1, align 8, !tbaa !16
  %n12.1 = getelementptr inbounds %struct.view, ptr %in, i64 %inc14, i32 1
  %19 = load i64, ptr %n12.1, align 8, !tbaa !20
  store ptr %18, ptr %arrayidx7.1, align 8, !tbaa.struct !21
  %.compoundliteral.sroa.2.0.arrayidx7.sroa_idx.1 = getelementptr inbounds i8, ptr %arrayidx7.1, i64 8
  store i64 %19, ptr %.compoundliteral.sroa.2.0.arrayidx7.sroa_idx.1, align 8, !tbaa.struct !24
  %inc14.1 = add nuw nsw i64 %r.076, 2
  %niter.next.1 = add i64 %niter, 2
  %niter.ncmp.1 = icmp eq i64 %niter.next.1, %unroll_iter
  br i1 %niter.ncmp.1, label %for.cond16.preheader.unr-lcssa, label %for.body6, !llvm.loop !25

for.cond.cleanup19:                               ; preds = %for.body20, %for.cond.cleanup, %for.cond.cleanup.thread, %for.cond16.preheader
  %call28791 = phi ptr [ %call2, %for.cond16.preheader ], [ %call2, %for.cond.cleanup ], [ %call286, %for.cond.cleanup.thread ], [ %call2, %for.body20 ]
  %total.0.lcssa = phi double [ 0.000000e+00, %for.cond16.preheader ], [ 0.000000e+00, %for.cond.cleanup ], [ 0.000000e+00, %for.cond.cleanup.thread ], [ %add35, %for.body20 ]
  %call39 = tail call fastcc double @gathered(ptr noundef %call, ptr noundef %call28791, i64 noundef %n)
  %.pr = load ptr, ptr %c, align 8, !tbaa !26
  %tobool.not82 = icmp eq ptr %.pr, null
  br i1 %tobool.not82, label %while.end, label %while.body

for.body20:                                       ; preds = %for.body20.preheader, %for.body20
  %add.ptr81 = phi ptr [ %add.ptr, %for.body20 ], [ %add.ptr77, %for.body20.preheader ]
  %p.080 = phi ptr [ %add.ptr81, %for.body20 ], [ %call, %for.body20.preheader ]
  %total.079 = phi double [ %add35, %for.body20 ], [ 0.000000e+00, %for.body20.preheader ]
  %20 = load double, ptr %p.080, align 8, !tbaa !5
  %arrayidx22 = getelementptr inbounds double, ptr %p.080, i64 1
  %21 = load double, ptr %arrayidx22, align 8, !tbaa !5
  %add = fadd double %20, %21
  %arrayidx23 = getelementptr inbounds double, ptr %p.080, i64 2
  %22 = load double, ptr %arrayidx23, align 8, !tbaa !5
  %add24 = fadd double %add, %22
  %arrayidx25 = getelementptr inbounds double, ptr %p.080, i64 3
  %23 = load double, ptr %arrayidx25, align 8, !tbaa !5
  %add26 = fadd double %add24, %23
  %arrayidx27 = getelementptr inbounds double, ptr %p.080, i64 4
  %24 = load double, ptr %arrayidx27, align 8, !tbaa !5
  %add28 = fadd double %add26, %24
  %arrayidx29 = getelementptr inbounds double, ptr %p.080, i64 5
  %25 = load double, ptr %arrayidx29, align 8, !tbaa !5
  %add30 = fadd double %add28, %25
  %arrayidx31 = getelementptr inbounds double, ptr %p.080, i64 6
  %26 = load double, ptr %arrayidx31, align 8, !tbaa !5
  %add32 = fadd double %add30, %26
  %arrayidx33 = getelementptr inbounds double, ptr %p.080, i64 7
  %27 = load double, ptr %arrayidx33, align 8, !tbaa !5
  %add34 = fadd double %add32, %27
  %add35 = fadd double %total.079, %add34
  %add.ptr = getelementptr inbounds double, ptr %add.ptr81, i64 8
  %cmp18.not = icmp ugt ptr %add.ptr, %add.ptr17
  br i1 %cmp18.not, label %for.cond.cleanup19, label %for.body20, !llvm.loop !28

while.body:                                       ; preds = %for.cond.cleanup19, %while.body
  %28 = phi ptr [ %29, %while.body ], [ %.pr, %for.cond.cleanup19 ]
  %29 = load ptr, ptr %28, align 8, !tbaa !29
  tail call void @free(ptr noundef nonnull %28) #9
  %tobool.not = icmp eq ptr %29, null
  br i1 %tobool.not, label %while.end, label %while.body, !llvm.loop !31

while.end:                                        ; preds = %while.body, %for.cond.cleanup19
  %add40 = fadd double %total.0.lcssa, %call39
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %c) #9
  ret double %add40
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.start.p0(i64 immarg, ptr nocapture) #1

; Function Attrs: mustprogress nocallback nofree nounwind willreturn memory(argmem: write)
declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg) #2

; Function Attrs: mustprogress nofree noinline nounwind willreturn memory(write, argmem: readwrite, inaccessiblemem: readwrite) uwtable
define internal fastcc noundef ptr @doubles(ptr nocapture noundef %c, i64 noundef %n) unnamed_addr #3 {
entry:
  %mul = shl i64 %n, 3
  %add = add i64 %mul, 16
  %call = tail call noalias ptr @malloc(i64 noundef %add) #10
  %0 = load ptr, ptr %c, align 8, !tbaa !26
  store ptr %0, ptr %call, align 8, !tbaa !29
  %bytes = getelementptr inbounds %struct.owner, ptr %call, i64 0, i32 1
  store i64 %mul, ptr %bytes, align 8, !tbaa !32
  store ptr %call, ptr %c, align 8, !tbaa !26
  %add.ptr = getelementptr i8, ptr %call, i64 16
  %cmp12 = icmp sgt i64 %n, 0
  br i1 %cmp12, label %for.body.preheader, label %for.cond.cleanup

for.body.preheader:                               ; preds = %entry
  tail call void @llvm.memset.p0.i64(ptr align 8 %add.ptr, i8 0, i64 %mul, i1 false), !tbaa !5
  br label %for.cond.cleanup

for.cond.cleanup:                                 ; preds = %for.body.preheader, %entry
  ret ptr %add.ptr
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.end.p0(i64 immarg, ptr nocapture) #1

; Function Attrs: mustprogress nofree noinline nounwind willreturn memory(write, argmem: readwrite, inaccessiblemem: readwrite) uwtable
define internal fastcc noundef ptr @views(ptr nocapture noundef %c, i64 noundef %n) unnamed_addr #3 {
entry:
  %mul = shl i64 %n, 4
  %add = add i64 %mul, 16
  %call = tail call noalias ptr @malloc(i64 noundef %add) #10
  %0 = load ptr, ptr %c, align 8, !tbaa !26
  store ptr %0, ptr %call, align 8, !tbaa !29
  %bytes = getelementptr inbounds %struct.owner, ptr %call, i64 0, i32 1
  store i64 %mul, ptr %bytes, align 8, !tbaa !32
  store ptr %call, ptr %c, align 8, !tbaa !26
  %add.ptr = getelementptr i8, ptr %call, i64 16
  %cmp14 = icmp sgt i64 %n, 0
  br i1 %cmp14, label %for.body.preheader, label %for.cond.cleanup

for.body.preheader:                               ; preds = %entry
  tail call void @llvm.memset.p0.i64(ptr align 8 %add.ptr, i8 0, i64 %mul, i1 false)
  br label %for.cond.cleanup

for.cond.cleanup:                                 ; preds = %for.body.preheader, %entry
  ret ptr %add.ptr
}

; Function Attrs: nofree noinline norecurse nosync nounwind memory(read, inaccessiblemem: none) uwtable
define internal fastcc double @gathered(ptr nocapture noundef readonly %x, ptr nocapture noundef readonly %rows, i64 noundef %n) unnamed_addr #4 {
entry:
  %cmp23 = icmp sgt i64 %n, 0
  br i1 %cmp23, label %for.cond1.preheader, label %for.cond.cleanup

for.cond1.preheader:                              ; preds = %entry, %for.cond.cleanup4
  %total.025 = phi double [ %total.1.lcssa, %for.cond.cleanup4 ], [ 0.000000e+00, %entry ]
  %r.024 = phi i64 [ %inc10, %for.cond.cleanup4 ], [ 0, %entry ]
  %n2 = getelementptr inbounds %struct.view, ptr %rows, i64 %r.024, i32 1
  %0 = load i64, ptr %n2, align 8, !tbaa !20
  %cmp320 = icmp sgt i64 %0, 0
  br i1 %cmp320, label %for.body5.lr.ph, label %for.cond.cleanup4

for.body5.lr.ph:                                  ; preds = %for.cond1.preheader
  %arrayidx = getelementptr inbounds %struct.view, ptr %rows, i64 %r.024
  %1 = load ptr, ptr %arrayidx, align 8, !tbaa !16
  %xtraiter = and i64 %0, 3
  %2 = icmp ult i64 %0, 4
  br i1 %2, label %for.cond.cleanup4.loopexit.unr-lcssa, label %for.body5.lr.ph.new

for.body5.lr.ph.new:                              ; preds = %for.body5.lr.ph
  %unroll_iter = and i64 %0, 9223372036854775804
  br label %for.body5

for.cond.cleanup:                                 ; preds = %for.cond.cleanup4, %entry
  %total.0.lcssa = phi double [ 0.000000e+00, %entry ], [ %total.1.lcssa, %for.cond.cleanup4 ]
  ret double %total.0.lcssa

for.cond.cleanup4.loopexit.unr-lcssa:             ; preds = %for.body5, %for.body5.lr.ph
  %.lcssa.ph = phi double [ undef, %for.body5.lr.ph ], [ %17, %for.body5 ]
  %total.122.unr = phi double [ %total.025, %for.body5.lr.ph ], [ %17, %for.body5 ]
  %j.021.unr = phi i64 [ 0, %for.body5.lr.ph ], [ %inc.3, %for.body5 ]
  %lcmp.mod.not = icmp eq i64 %xtraiter, 0
  br i1 %lcmp.mod.not, label %for.cond.cleanup4, label %for.body5.epil

for.body5.epil:                                   ; preds = %for.cond.cleanup4.loopexit.unr-lcssa, %for.body5.epil
  %total.122.epil = phi double [ %5, %for.body5.epil ], [ %total.122.unr, %for.cond.cleanup4.loopexit.unr-lcssa ]
  %j.021.epil = phi i64 [ %inc.epil, %for.body5.epil ], [ %j.021.unr, %for.cond.cleanup4.loopexit.unr-lcssa ]
  %epil.iter = phi i64 [ %epil.iter.next, %for.body5.epil ], [ 0, %for.cond.cleanup4.loopexit.unr-lcssa ]
  %arrayidx7.epil = getelementptr inbounds i64, ptr %1, i64 %j.021.epil
  %3 = load i64, ptr %arrayidx7.epil, align 8, !tbaa !23
  %arrayidx8.epil = getelementptr inbounds double, ptr %x, i64 %3
  %4 = load double, ptr %arrayidx8.epil, align 8, !tbaa !5
  %5 = tail call double @llvm.fmuladd.f64(double %4, double %4, double %total.122.epil)
  %inc.epil = add nuw nsw i64 %j.021.epil, 1
  %epil.iter.next = add i64 %epil.iter, 1
  %epil.iter.cmp.not = icmp eq i64 %epil.iter.next, %xtraiter
  br i1 %epil.iter.cmp.not, label %for.cond.cleanup4, label %for.body5.epil, !llvm.loop !33

for.cond.cleanup4:                                ; preds = %for.cond.cleanup4.loopexit.unr-lcssa, %for.body5.epil, %for.cond1.preheader
  %total.1.lcssa = phi double [ %total.025, %for.cond1.preheader ], [ %.lcssa.ph, %for.cond.cleanup4.loopexit.unr-lcssa ], [ %5, %for.body5.epil ]
  %inc10 = add nuw nsw i64 %r.024, 1
  %exitcond27.not = icmp eq i64 %inc10, %n
  br i1 %exitcond27.not, label %for.cond.cleanup, label %for.cond1.preheader, !llvm.loop !34

for.body5:                                        ; preds = %for.body5, %for.body5.lr.ph.new
  %total.122 = phi double [ %total.025, %for.body5.lr.ph.new ], [ %17, %for.body5 ]
  %j.021 = phi i64 [ 0, %for.body5.lr.ph.new ], [ %inc.3, %for.body5 ]
  %niter = phi i64 [ 0, %for.body5.lr.ph.new ], [ %niter.next.3, %for.body5 ]
  %arrayidx7 = getelementptr inbounds i64, ptr %1, i64 %j.021
  %6 = load i64, ptr %arrayidx7, align 8, !tbaa !23
  %arrayidx8 = getelementptr inbounds double, ptr %x, i64 %6
  %7 = load double, ptr %arrayidx8, align 8, !tbaa !5
  %8 = tail call double @llvm.fmuladd.f64(double %7, double %7, double %total.122)
  %inc = or i64 %j.021, 1
  %arrayidx7.1 = getelementptr inbounds i64, ptr %1, i64 %inc
  %9 = load i64, ptr %arrayidx7.1, align 8, !tbaa !23
  %arrayidx8.1 = getelementptr inbounds double, ptr %x, i64 %9
  %10 = load double, ptr %arrayidx8.1, align 8, !tbaa !5
  %11 = tail call double @llvm.fmuladd.f64(double %10, double %10, double %8)
  %inc.1 = or i64 %j.021, 2
  %arrayidx7.2 = getelementptr inbounds i64, ptr %1, i64 %inc.1
  %12 = load i64, ptr %arrayidx7.2, align 8, !tbaa !23
  %arrayidx8.2 = getelementptr inbounds double, ptr %x, i64 %12
  %13 = load double, ptr %arrayidx8.2, align 8, !tbaa !5
  %14 = tail call double @llvm.fmuladd.f64(double %13, double %13, double %11)
  %inc.2 = or i64 %j.021, 3
  %arrayidx7.3 = getelementptr inbounds i64, ptr %1, i64 %inc.2
  %15 = load i64, ptr %arrayidx7.3, align 8, !tbaa !23
  %arrayidx8.3 = getelementptr inbounds double, ptr %x, i64 %15
  %16 = load double, ptr %arrayidx8.3, align 8, !tbaa !5
  %17 = tail call double @llvm.fmuladd.f64(double %16, double %16, double %14)
  %inc.3 = add nuw nsw i64 %j.021, 4
  %niter.next.3 = add i64 %niter, 4
  %niter.ncmp.3 = icmp eq i64 %niter.next.3, %unroll_iter
  br i1 %niter.ncmp.3, label %for.cond.cleanup4.loopexit.unr-lcssa, label %for.body5, !llvm.loop !35
}

; Function Attrs: mustprogress nounwind willreturn allockind("free") memory(argmem: readwrite, inaccessiblemem: readwrite)
declare void @free(ptr allocptr nocapture noundef) local_unnamed_addr #5

; Function Attrs: nounwind uwtable
define dso_local noundef i32 @main() local_unnamed_addr #0 {
entry:
  %x = alloca [17 x double], align 16
  %dx = alloca [17 x double], align 16
  %expected = alloca [17 x double], align 16
  %idx = alloca [34 x i64], align 16
  %in = alloca [17 x %struct.view], align 16
  call void @llvm.lifetime.start.p0(i64 136, ptr nonnull %x) #9
  call void @llvm.lifetime.start.p0(i64 136, ptr nonnull %dx) #9
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(136) %dx, i8 0, i64 136, i1 false)
  call void @llvm.lifetime.start.p0(i64 136, ptr nonnull %expected) #9
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(136) %expected, i8 0, i64 136, i1 false)
  call void @llvm.lifetime.start.p0(i64 272, ptr nonnull %idx) #9
  call void @llvm.lifetime.start.p0(i64 272, ptr nonnull %in) #9
  store <2 x double> <double 5.000000e-01, double 6.250000e-01>, ptr %x, align 16, !tbaa !5
  %arrayidx.2 = getelementptr inbounds [17 x double], ptr %x, i64 0, i64 2
  store <2 x double> <double 7.500000e-01, double 8.750000e-01>, ptr %arrayidx.2, align 16, !tbaa !5
  %arrayidx.4 = getelementptr inbounds [17 x double], ptr %x, i64 0, i64 4
  store <2 x double> <double 1.000000e+00, double 1.125000e+00>, ptr %arrayidx.4, align 16, !tbaa !5
  %arrayidx.6 = getelementptr inbounds [17 x double], ptr %x, i64 0, i64 6
  store <2 x double> <double 1.250000e+00, double 1.375000e+00>, ptr %arrayidx.6, align 16, !tbaa !5
  %arrayidx.8 = getelementptr inbounds [17 x double], ptr %x, i64 0, i64 8
  store <2 x double> <double 1.500000e+00, double 1.625000e+00>, ptr %arrayidx.8, align 16, !tbaa !5
  %arrayidx.10 = getelementptr inbounds [17 x double], ptr %x, i64 0, i64 10
  store <2 x double> <double 1.750000e+00, double 1.875000e+00>, ptr %arrayidx.10, align 16, !tbaa !5
  %arrayidx.12 = getelementptr inbounds [17 x double], ptr %x, i64 0, i64 12
  store <2 x double> <double 2.000000e+00, double 2.125000e+00>, ptr %arrayidx.12, align 16, !tbaa !5
  %arrayidx.14 = getelementptr inbounds [17 x double], ptr %x, i64 0, i64 14
  store <2 x double> <double 2.250000e+00, double 2.375000e+00>, ptr %arrayidx.14, align 16, !tbaa !5
  %arrayidx.16 = getelementptr inbounds [17 x double], ptr %x, i64 0, i64 16
  store double 2.500000e+00, ptr %arrayidx.16, align 16, !tbaa !5
  br label %for.body6

for.body6:                                        ; preds = %entry, %for.body6
  %j1.0123 = phi i64 [ %add, %for.body6 ], [ 0, %entry ]
  %mul = shl nuw nsw i64 %j1.0123, 1
  %arrayidx7 = getelementptr inbounds [34 x i64], ptr %idx, i64 0, i64 %mul
  store i64 %j1.0123, ptr %arrayidx7, align 16, !tbaa !23
  %add = add nuw nsw i64 %j1.0123, 1
  %0 = icmp eq i64 %add, 17
  %rem = select i1 %0, i64 0, i64 %add
  %add9 = or i64 %mul, 1
  %arrayidx10 = getelementptr inbounds [34 x i64], ptr %idx, i64 0, i64 %add9
  store i64 %rem, ptr %arrayidx10, align 8, !tbaa !23
  %arrayidx11 = getelementptr inbounds [17 x %struct.view], ptr %in, i64 0, i64 %j1.0123
  store ptr %arrayidx7, ptr %arrayidx11, align 16, !tbaa.struct !21
  %.compoundliteral.sroa.2.0.arrayidx11.sroa_idx = getelementptr inbounds i8, ptr %arrayidx11, i64 8
  store i64 2, ptr %.compoundliteral.sroa.2.0.arrayidx11.sroa_idx, align 8, !tbaa.struct !24
  %arrayidx13 = getelementptr inbounds [17 x double], ptr %x, i64 0, i64 %j1.0123
  %1 = load double, ptr %arrayidx13, align 8, !tbaa !5
  %arrayidx15 = getelementptr inbounds [17 x double], ptr %expected, i64 0, i64 %j1.0123
  %2 = load double, ptr %arrayidx15, align 8, !tbaa !5
  %3 = call double @llvm.fmuladd.f64(double %1, double 2.000000e+00, double %2)
  store double %3, ptr %arrayidx15, align 8, !tbaa !5
  %arrayidx18 = getelementptr inbounds [17 x double], ptr %x, i64 0, i64 %rem
  %4 = load double, ptr %arrayidx18, align 8, !tbaa !5
  %arrayidx22 = getelementptr inbounds [17 x double], ptr %expected, i64 0, i64 %rem
  %5 = load double, ptr %arrayidx22, align 8, !tbaa !5
  %6 = call double @llvm.fmuladd.f64(double %4, double 2.000000e+00, double %5)
  store double %6, ptr %arrayidx22, align 8, !tbaa !5
  %exitcond.not = icmp eq i64 %add, 17
  br i1 %exitcond.not, label %for.body31.preheader, label %for.body6, !llvm.loop !36

for.body31.preheader:                             ; preds = %for.body6
  %7 = load <2 x double>, ptr %expected, align 16, !tbaa !5
  %8 = fadd <2 x double> %7, <double 1.000000e+00, double 1.000000e+00>
  store <2 x double> %8, ptr %expected, align 16, !tbaa !5
  %arrayidx32.2 = getelementptr inbounds [17 x double], ptr %expected, i64 0, i64 2
  %9 = load <2 x double>, ptr %arrayidx32.2, align 16, !tbaa !5
  %10 = fadd <2 x double> %9, <double 1.000000e+00, double 1.000000e+00>
  store <2 x double> %10, ptr %arrayidx32.2, align 16, !tbaa !5
  %arrayidx32.4 = getelementptr inbounds [17 x double], ptr %expected, i64 0, i64 4
  %11 = load <2 x double>, ptr %arrayidx32.4, align 16, !tbaa !5
  %12 = fadd <2 x double> %11, <double 1.000000e+00, double 1.000000e+00>
  store <2 x double> %12, ptr %arrayidx32.4, align 16, !tbaa !5
  %arrayidx32.6 = getelementptr inbounds [17 x double], ptr %expected, i64 0, i64 6
  %13 = load <2 x double>, ptr %arrayidx32.6, align 16, !tbaa !5
  %14 = fadd <2 x double> %13, <double 1.000000e+00, double 1.000000e+00>
  store <2 x double> %14, ptr %arrayidx32.6, align 16, !tbaa !5
  %arrayidx32.8 = getelementptr inbounds [17 x double], ptr %expected, i64 0, i64 8
  %15 = load <2 x double>, ptr %arrayidx32.8, align 16, !tbaa !5
  %16 = fadd <2 x double> %15, <double 1.000000e+00, double 1.000000e+00>
  store <2 x double> %16, ptr %arrayidx32.8, align 16, !tbaa !5
  %arrayidx32.10 = getelementptr inbounds [17 x double], ptr %expected, i64 0, i64 10
  %17 = load <2 x double>, ptr %arrayidx32.10, align 16, !tbaa !5
  %18 = fadd <2 x double> %17, <double 1.000000e+00, double 1.000000e+00>
  store <2 x double> %18, ptr %arrayidx32.10, align 16, !tbaa !5
  %arrayidx32.12 = getelementptr inbounds [17 x double], ptr %expected, i64 0, i64 12
  %19 = load <2 x double>, ptr %arrayidx32.12, align 16, !tbaa !5
  %20 = fadd <2 x double> %19, <double 1.000000e+00, double 1.000000e+00>
  store <2 x double> %20, ptr %arrayidx32.12, align 16, !tbaa !5
  %arrayidx32.14 = getelementptr inbounds [17 x double], ptr %expected, i64 0, i64 14
  %21 = load <2 x double>, ptr %arrayidx32.14, align 16, !tbaa !5
  %22 = fadd <2 x double> %21, <double 1.000000e+00, double 1.000000e+00>
  store <2 x double> %22, ptr %arrayidx32.14, align 16, !tbaa !5
  %23 = load i32, ptr @enzyme_dup, align 4, !tbaa !37
  %24 = load i32, ptr @enzyme_const, align 4, !tbaa !37
  %call = call double (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @f, i32 noundef %23, ptr noundef nonnull %x, ptr noundef nonnull %dx, i32 noundef %24, ptr noundef nonnull %in, i32 noundef %24, i64 noundef 17) #9
  br label %for.body45

for.cond41:                                       ; preds = %cleanup
  %exitcond127 = icmp eq i64 %add73, 17
  br i1 %exitcond127, label %cleanup81, label %for.body45, !llvm.loop !39

for.body45:                                       ; preds = %for.body31.preheader, %for.cond41
  %j40.0125 = phi i64 [ 0, %for.body31.preheader ], [ %add73, %for.cond41 ]
  %arrayidx46 = getelementptr inbounds [17 x double], ptr %dx, i64 0, i64 %j40.0125
  %25 = load double, ptr %arrayidx46, align 8, !tbaa !5
  %arrayidx47 = getelementptr inbounds [17 x double], ptr %expected, i64 0, i64 %j40.0125
  %26 = load double, ptr %arrayidx47, align 8, !tbaa !5
  %sub = fsub double %25, %26
  %cmp48 = fcmp ogt double %sub, 0x3D719799812DEA11
  %cmp50 = fcmp olt double %sub, 0xBD719799812DEA11
  %or.cond = or i1 %cmp48, %cmp50
  br i1 %or.cond, label %cleanup81, label %lor.lhs.false52

lor.lhs.false52:                                  ; preds = %for.body45
  %arrayidx53 = getelementptr inbounds [17 x %struct.view], ptr %in, i64 0, i64 %j40.0125
  %27 = load ptr, ptr %arrayidx53, align 16, !tbaa !16
  %mul56 = shl nuw nsw i64 %j40.0125, 1
  %add.ptr57 = getelementptr inbounds i64, ptr %idx, i64 %mul56
  %cmp58.not = icmp eq ptr %27, %add.ptr57
  br i1 %cmp58.not, label %lor.lhs.false60, label %cleanup81

lor.lhs.false60:                                  ; preds = %lor.lhs.false52
  %n62 = getelementptr inbounds [17 x %struct.view], ptr %in, i64 0, i64 %j40.0125, i32 1
  %28 = load i64, ptr %n62, align 8, !tbaa !20
  %cmp63.not = icmp eq i64 %28, 2
  br i1 %cmp63.not, label %if.end, label %cleanup81

if.end:                                           ; preds = %lor.lhs.false60
  %29 = load i64, ptr %27, align 8, !tbaa !23
  %cmp67.not = icmp eq i64 %29, %j40.0125
  br i1 %cmp67.not, label %cleanup, label %cleanup81

cleanup:                                          ; preds = %if.end
  %add71 = or i64 %mul56, 1
  %arrayidx72 = getelementptr inbounds [34 x i64], ptr %idx, i64 0, i64 %add71
  %30 = load i64, ptr %arrayidx72, align 8, !tbaa !23
  %add73 = add nuw nsw i64 %j40.0125, 1
  %rem74.cmp.not = icmp eq i64 %j40.0125, 16
  %rem74 = select i1 %rem74.cmp.not, i64 0, i64 %add73
  %cmp75.not = icmp eq i64 %30, %rem74
  br i1 %cmp75.not, label %for.cond41, label %cleanup81

cleanup81:                                        ; preds = %if.end, %for.body45, %lor.lhs.false52, %lor.lhs.false60, %for.cond41, %cleanup
  %spec.select = phi i32 [ 2, %cleanup ], [ 0, %for.cond41 ], [ 2, %if.end ], [ 1, %for.body45 ], [ 1, %lor.lhs.false52 ], [ 1, %lor.lhs.false60 ]
  call void @llvm.lifetime.end.p0(i64 272, ptr nonnull %in) #9
  call void @llvm.lifetime.end.p0(i64 272, ptr nonnull %idx) #9
  call void @llvm.lifetime.end.p0(i64 136, ptr nonnull %expected) #9
  call void @llvm.lifetime.end.p0(i64 136, ptr nonnull %dx) #9
  call void @llvm.lifetime.end.p0(i64 136, ptr nonnull %x) #9
  ret i32 %spec.select
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare double @llvm.fmuladd.f64(double, double, double) #6

declare double @__enzyme_autodiff(ptr noundef, ...) local_unnamed_addr #7

; Function Attrs: mustprogress nofree nounwind willreturn allockind("alloc,uninitialized") allocsize(0) memory(inaccessiblemem: readwrite)
declare noalias noundef ptr @malloc(i64 noundef) local_unnamed_addr #8

attributes #0 = { nounwind uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #1 = { mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
attributes #2 = { mustprogress nocallback nofree nounwind willreturn memory(argmem: write) }
attributes #3 = { mustprogress nofree noinline nounwind willreturn memory(write, argmem: readwrite, inaccessiblemem: readwrite) uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #4 = { nofree noinline norecurse nosync nounwind memory(read, inaccessiblemem: none) uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #5 = { mustprogress nounwind willreturn allockind("free") memory(argmem: readwrite, inaccessiblemem: readwrite) "alloc-family"="malloc" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #6 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #7 = { "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #8 = { mustprogress nofree nounwind willreturn allockind("alloc,uninitialized") allocsize(0) memory(inaccessiblemem: readwrite) "alloc-family"="malloc" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #9 = { nounwind }
attributes #10 = { nounwind allocsize(0) }

!llvm.module.flags = !{!0, !1, !2, !3}
!llvm.ident = !{!4}

!0 = !{i32 1, !"wchar_size", i32 4}
!1 = !{i32 8, !"PIC Level", i32 2}
!2 = !{i32 7, !"PIE Level", i32 2}
!3 = !{i32 7, !"uwtable", i32 2}
!4 = !{!"Ubuntu clang version 18.1.8 (20ubuntu8)"}
!5 = !{!6, !6, i64 0}
!6 = !{!"double", !7, i64 0}
!7 = !{!"omnipotent char", !8, i64 0}
!8 = !{!"Simple C/C++ TBAA"}
!9 = distinct !{!9, !10, !11, !12}
!10 = !{!"llvm.loop.mustprogress"}
!11 = !{!"llvm.loop.isvectorized", i32 1}
!12 = !{!"llvm.loop.unroll.runtime.disable"}
!13 = distinct !{!13, !14}
!14 = !{!"llvm.loop.unroll.disable"}
!15 = distinct !{!15, !10, !11}
!16 = !{!17, !18, i64 0}
!17 = !{!"view", !18, i64 0, !19, i64 8}
!18 = !{!"any pointer", !7, i64 0}
!19 = !{!"long", !7, i64 0}
!20 = !{!17, !19, i64 8}
!21 = !{i64 0, i64 8, !22, i64 8, i64 8, !23}
!22 = !{!18, !18, i64 0}
!23 = !{!19, !19, i64 0}
!24 = !{i64 0, i64 8, !23}
!25 = distinct !{!25, !10}
!26 = !{!27, !18, i64 0}
!27 = !{!"context", !18, i64 0}
!28 = distinct !{!28, !10}
!29 = !{!30, !18, i64 0}
!30 = !{!"owner", !18, i64 0, !19, i64 8}
!31 = distinct !{!31, !10}
!32 = !{!30, !19, i64 8}
!33 = distinct !{!33, !14}
!34 = distinct !{!34, !10}
!35 = distinct !{!35, !10}
!36 = distinct !{!36, !10}
!37 = !{!38, !38, i64 0}
!38 = !{!"int", !7, i64 0}
!39 = distinct !{!39, !10}
