; RUN: if [ %llvmver -ge 16 ]; then %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S %s -o %t 2>&1 | %FileCheck %s --allow-empty && %lli %t; fi
;
; The differentiated function owns its arrays, one allocation each from its
; own site, linked newest first through a context that the rules it calls
; read, so the context's first-owner slot may hold any of ten and more
; allocations. One array holds views whose data pointers come from the
; enzyme_const rows. A custom rule gathers through those rows into a block it
; hands out through a handle. Its augmented forward pass also stores the
; block into the shadow handle, checks shadows only by comparing addresses,
; and returns a tape that records counts, a covector and the borrowed input
; pointer at offsets that depend on the counts; its reverse pass reads the
; tape's counts as integers and adds into the input's shadow as doubles. A
; second rule copies the block out, takes the first rule's tape from it as its
; own, and accumulates the covector there. Static activity sees one pointer
; through which every array is reached, so a row's data pointer is stored
; into memory from which active pointers may be read back.
;
; The proof keeps each of those allocations apart: a points-to set of more
; than eight places stays a set; a shadow a rule only reads and writes as
; data, or only compares, publishes nothing; a pointer a rule stores through a
; shadow is held by the shadow of the slot it was stored beside, which no
; derivative reads here; the pointer an augmented forward pass returns is the
; reverse pass's tape argument; a copy of unknown length writes other data
; into its target and leaks only the pointers it reads; and an integer read
; from a tape where a pointer may lie leaks nothing while it is only counted
; and compared. Without the proof this request is refused with "Mismatched
; activity" for the store of a row's data pointer into the owned views, as in
; an EpiNow2 renewal log density exported by ReactiveKernels. The program
; checks the gradient and that the rows are unchanged. (Clearing the handle,
; an integer store, stays a warning.)
;
; CHECK-NOT: Mismatched activity for:   store ptr
; CHECK-NOT: error:
;
; // Arrays owned by the differentiated call, one allocation each, linked newest
; // first through the context, so every array is reachable from every other.
; // A rule computes into a block it hands out through a handle and records its
; // reverse pass's inputs in a tape: counts, a covector, and the borrowed input
; // pointer, at offsets that depend on the counts. A second rule copies the
; // block out; its tape is the first rule's, whose covector it accumulates.
; // The rows the first rule gathers through are views whose data pointers come
; // from an enzyme_const argument.
; #include <stdlib.h>
; #include <string.h>
; extern int enzyme_dup, enzyme_const;
; double __enzyme_autodiff(void *, ...);
;
; struct owner { struct owner *next; unsigned long bytes; };
; struct context { int error; struct owner *first; };
; struct view { const long *data; long n; };
;
; __attribute__((always_inline)) static inline void *owned(struct context *c, long bytes) {
;   struct owner *o = malloc(16 + bytes);
;   o->next = c->first; o->bytes = bytes; c->first = o;
;   return (char *)o + 16;
; }
;
; static unsigned long padded(long count) { return ((8 * (unsigned long)count + 7) / 8) * 8; }
;
; // y[r] = sum_j x[rows[r].data[j]]^2, into a block {count, gradient, y...}.
; __attribute__((noinline)) static void gather(struct context *c, const double *x, long n,
;                                              const struct view *rows, long m, void **handle, long *length) {
;   *handle = 0;
;   *length = 0;
;   if (c->error) return;
;   unsigned char *block = malloc(16 + 8 * m);
;   void *g = 0;
;   memcpy(block, &m, 8);
;   memcpy(block + 8, &g, 8);
;   double *y = (double *)(block + 16);
;   for (long r = 0; r < m; r++) {
;     double t = 0;
;     for (long j = 0; j < rows[r].n; j++) {
;       long k = rows[r].data[j];
;       if (k < n) t += x[k] * x[k];
;     }
;     y[r] = t;
;   }
;   *handle = block;
;   *length = m;
; }
;
; static void *gather_aug(struct context *c, struct context *dc, const double *x, const double *dx,
;                         long n, long dn, const struct view *rows, const struct view *drows,
;                         long m, long dm, void **handle, void **dhandle, long *length, long *dlength) {
;   gather(c, x, n, rows, m, handle, length);
;   if (c->error) return 0;
;   // The tape: {count, activity, covector[count], x rows, x cols, borrowed x}.
;   unsigned char *tape = malloc(16 + padded(m) + 24);
;   long one = 1;
;   memcpy(tape, &m, 8);
;   memcpy(tape + 8, &one, 8);
;   for (long r = 0; r < m; r++) ((double *)(tape + 16))[r] = 0;
;   unsigned char *cursor = tape + 16 + padded(m);
;   memcpy(cursor, &n, 8);
;   memcpy(cursor + 8, &one, 8);
;   memcpy(cursor + 16, &x, 8);
;   memcpy((unsigned char *)*handle + 8, &tape, 8);
;   if (dhandle != handle) *dhandle = *handle;
;   if (dlength != length) *dlength = m;
;   return tape;
; }
;
; static void gather_rev(struct context *c, struct context *dc, const double *x, const double *dx,
;                        long n, long dn, const struct view *rows, const struct view *drows,
;                        long m, long dm, void **handle, void **dhandle, long *length, long *dlength,
;                        void *tape) {
;   if (!tape) return;
;   const unsigned char *t = tape;
;   long count, xr, xc;
;   const double *xp;
;   memcpy(&count, t, 8);
;   const double *cov = (const double *)(t + 16);
;   const unsigned char *cursor = t + 16 + padded(count);
;   memcpy(&xr, cursor, 8);
;   memcpy(&xc, cursor + 8, 8);
;   memcpy(&xp, cursor + 16, 8);
;   if (dx != x) {
;     double *d = (double *)dx;
;     for (long r = 0; r < count; r++)
;       for (long j = 0; j < rows[r].n; j++) {
;         long k = rows[r].data[j];
;         if (k < xr * xc) d[k] += 2 * xp[k] * cov[r];
;       }
;   }
;   free(tape);
; }
;
; void *__enzyme_register_gradient_gather[3] = {(void *)gather, (void *)gather_aug, (void *)gather_rev};
;
; __attribute__((noinline)) static void emit(struct context *c, void **handle, double *out, long length) {
;   unsigned char *block = *handle;
;   if (!block || c->error) return;
;   *handle = 0;
;   memcpy(out, block + 16, 8 * length);
;   free(block);
; }
;
; static void *emit_aug(struct context *c, struct context *dc, void **handle, void **dhandle,
;                       double *out, double *dout, long length, long dlength) {
;   unsigned char *block = *handle;
;   if (!block || c->error) return 0;
;   *handle = 0;
;   void *gradient;
;   memcpy(&gradient, block + 8, 8);
;   memcpy(out, block + 16, 8 * length);
;   free(block);
;   return gradient;
; }
;
; static void emit_rev(struct context *c, struct context *dc, void **handle, void **dhandle,
;                      double *out, double *dout, long length, long dlength, void *tape) {
;   if (dout == out) return;
;   double *cov = tape ? (double *)((unsigned char *)tape + 16) : 0;
;   for (long r = 0; r < length; r++) {
;     if (cov) cov[r] += dout[r];
;     dout[r] = 0;
;   }
; }
;
; void *__enzyme_register_gradient_emit[3] = {(void *)emit, (void *)emit_aug, (void *)emit_rev};
;
; double f(const double *x, long n, const struct view *in, long m) {
;   struct context c = {0, 0};
;   // Ten owned arrays, each shifting the last, from ten allocation sites.
;   double *a = owned(&c, 8 * n);
;   for (long i = 0; i < n; i++) a[i] = x[i];
; #define SHIFT { double *b = owned(&c, 8 * n); for (long i = 0; i < n; i++) b[i] = a[i] + 1; a = b; }
;   SHIFT SHIFT SHIFT SHIFT SHIFT SHIFT SHIFT SHIFT SHIFT
;   struct view *rows = owned(&c, m * sizeof(struct view));
;   for (long r = 0; r < m; r++) rows[r] = (struct view){in[r].data, in[r].n > 0 ? in[r].n : 0};
;   void *handle;
;   long length;
;   gather(&c, a, n, rows, m, &handle, &length);
;   double *out = owned(&c, 8 * m);
;   emit(&c, &handle, out, length);
;   double total = 0;
;   for (long r = 0; r < m; r++) total += out[r];
;   return total;
; }
;
; int main(void) {
;   enum { N = 7, M = 5 };
;   double x[N], dx[N] = {0}, expected[N] = {0};
;   long idx[2 * M];
;   struct view in[M];
;   for (long i = 0; i < N; i++) x[i] = 0.25 + 0.5 * i;
;   for (long r = 0; r < M; r++) {
;     idx[2 * r] = r;
;     idx[2 * r + 1] = (r + 3) % N;
;     in[r] = (struct view){idx + 2 * r, 2};
;     expected[r] += 2 * (x[r] + 9);
;     expected[(r + 3) % N] += 2 * (x[(r + 3) % N] + 9);
;   }
;   __enzyme_autodiff((void *)f, enzyme_dup, x, dx, enzyme_const, (long)N, enzyme_const, in,
;                     enzyme_const, (long)M);
;   for (long i = 0; i < N; i++) {
;     double d = dx[i] - expected[i];
;     if (d > 1e-12 || d < -1e-12) return 1;
;   }
;   for (long r = 0; r < M; r++)
;     if (in[r].data != idx + 2 * r || in[r].n != 2 || idx[2 * r] != r || idx[2 * r + 1] != (r + 3) % N)
;       return 2;
;   return 0;
; }

; ModuleID = 'rule-handle.c'
source_filename = "rule-handle.c"
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-linux-gnu"

%struct.view = type { ptr, i64 }
%struct.context = type { i32, ptr }
%struct.owner = type { ptr, i64 }

@__enzyme_register_gradient_gather = dso_local local_unnamed_addr global [3 x ptr] [ptr @gather, ptr @gather_aug, ptr @gather_rev], align 16
@__enzyme_register_gradient_emit = dso_local local_unnamed_addr global [3 x ptr] [ptr @emit, ptr @emit_aug, ptr @emit_rev], align 16
@enzyme_dup = external local_unnamed_addr global i32, align 4
@enzyme_const = external local_unnamed_addr global i32, align 4

; Function Attrs: nofree noinline nounwind uwtable
define internal void @gather(ptr nocapture noundef readonly %0, ptr nocapture noundef readonly %1, i64 noundef %2, ptr nocapture noundef readonly %3, i64 noundef %4, ptr nocapture noundef writeonly %5, ptr nocapture noundef writeonly %6) #0 {
  store ptr null, ptr %5, align 8, !tbaa !5
  store i64 0, ptr %6, align 8, !tbaa !9
  %8 = load i32, ptr %0, align 8, !tbaa !11
  %9 = icmp eq i32 %8, 0
  br i1 %9, label %10, label %45

10:                                               ; preds = %7
  %11 = shl nsw i64 %4, 3
  %12 = add nsw i64 %11, 16
  %13 = tail call noalias ptr @malloc(i64 noundef %12) #15
  store i64 %4, ptr %13, align 1
  %14 = getelementptr inbounds i8, ptr %13, i64 8
  store ptr null, ptr %14, align 1
  %15 = getelementptr inbounds i8, ptr %13, i64 16
  %16 = icmp sgt i64 %4, 0
  br i1 %16, label %17, label %25

17:                                               ; preds = %10, %26
  %18 = phi i64 [ %29, %26 ], [ 0, %10 ]
  %19 = getelementptr inbounds %struct.view, ptr %3, i64 %18, i32 1
  %20 = load i64, ptr %19, align 8, !tbaa !14
  %21 = icmp sgt i64 %20, 0
  br i1 %21, label %22, label %26

22:                                               ; preds = %17
  %23 = getelementptr inbounds %struct.view, ptr %3, i64 %18
  %24 = load ptr, ptr %23, align 8, !tbaa !16
  br label %31

25:                                               ; preds = %26, %10
  store ptr %13, ptr %5, align 8, !tbaa !5
  store i64 %4, ptr %6, align 8, !tbaa !9
  br label %45

26:                                               ; preds = %41, %17
  %27 = phi double [ 0.000000e+00, %17 ], [ %42, %41 ]
  %28 = getelementptr inbounds double, ptr %15, i64 %18
  store double %27, ptr %28, align 8, !tbaa !17
  %29 = add nuw nsw i64 %18, 1
  %30 = icmp eq i64 %29, %4
  br i1 %30, label %25, label %17, !llvm.loop !19

31:                                               ; preds = %22, %41
  %32 = phi i64 [ 0, %22 ], [ %43, %41 ]
  %33 = phi double [ 0.000000e+00, %22 ], [ %42, %41 ]
  %34 = getelementptr inbounds i64, ptr %24, i64 %32
  %35 = load i64, ptr %34, align 8, !tbaa !9
  %36 = icmp slt i64 %35, %2
  br i1 %36, label %37, label %41

37:                                               ; preds = %31
  %38 = getelementptr inbounds double, ptr %1, i64 %35
  %39 = load double, ptr %38, align 8, !tbaa !17
  %40 = tail call double @llvm.fmuladd.f64(double %39, double %39, double %33)
  br label %41

41:                                               ; preds = %37, %31
  %42 = phi double [ %40, %37 ], [ %33, %31 ]
  %43 = add nuw nsw i64 %32, 1
  %44 = icmp eq i64 %43, %20
  br i1 %44, label %26, label %31, !llvm.loop !22

45:                                               ; preds = %7, %25
  ret void
}

; Function Attrs: nofree nounwind uwtable
define internal noundef ptr @gather_aug(ptr nocapture noundef readonly %0, ptr nocapture readnone %1, ptr noundef %2, ptr nocapture readnone %3, i64 noundef %4, i64 %5, ptr nocapture noundef readonly %6, ptr nocapture readnone %7, i64 noundef %8, i64 %9, ptr noundef %10, ptr noundef writeonly %11, ptr noundef writeonly %12, ptr noundef writeonly %13) #1 {
  tail call void @gather(ptr noundef %0, ptr noundef %2, i64 noundef %4, ptr noundef %6, i64 noundef %8, ptr noundef %10, ptr noundef %12)
  %15 = load i32, ptr %0, align 8, !tbaa !11
  %16 = icmp eq i32 %15, 0
  br i1 %16, label %17, label %38

17:                                               ; preds = %14
  %18 = shl i64 %8, 3
  %19 = add i64 %18, 40
  %20 = tail call noalias ptr @malloc(i64 noundef %19) #15
  store i64 %8, ptr %20, align 1
  %21 = getelementptr inbounds i8, ptr %20, i64 8
  store i64 1, ptr %21, align 1
  %22 = icmp sgt i64 %8, 0
  br i1 %22, label %23, label %25

23:                                               ; preds = %17
  %24 = getelementptr inbounds i8, ptr %20, i64 16
  tail call void @llvm.memset.p0.i64(ptr nonnull align 8 %24, i8 0, i64 %18, i1 false), !tbaa !17
  br label %25

25:                                               ; preds = %23, %17
  %26 = getelementptr inbounds i8, ptr %20, i64 16
  %27 = getelementptr inbounds i8, ptr %26, i64 %18
  store i64 %4, ptr %27, align 1
  %28 = getelementptr inbounds i8, ptr %27, i64 8
  store i64 1, ptr %28, align 1
  %29 = getelementptr inbounds i8, ptr %27, i64 16
  store ptr %2, ptr %29, align 1
  %30 = load ptr, ptr %10, align 8, !tbaa !5
  %31 = getelementptr inbounds i8, ptr %30, i64 8
  store ptr %20, ptr %31, align 1
  %32 = icmp eq ptr %11, %10
  br i1 %32, label %35, label %33

33:                                               ; preds = %25
  %34 = load ptr, ptr %10, align 8, !tbaa !5
  store ptr %34, ptr %11, align 8, !tbaa !5
  br label %35

35:                                               ; preds = %33, %25
  %36 = icmp eq ptr %13, %12
  br i1 %36, label %38, label %37

37:                                               ; preds = %35
  store i64 %8, ptr %13, align 8, !tbaa !9
  br label %38

38:                                               ; preds = %35, %37, %14
  %39 = phi ptr [ null, %14 ], [ %20, %37 ], [ %20, %35 ]
  ret ptr %39
}

; Function Attrs: nounwind memory(read, argmem: readwrite, inaccessiblemem: readwrite) uwtable
define internal void @gather_rev(ptr nocapture readnone %0, ptr nocapture readnone %1, ptr noundef readnone %2, ptr noundef %3, i64 %4, i64 %5, ptr nocapture noundef readonly %6, ptr nocapture readnone %7, i64 %8, i64 %9, ptr nocapture readnone %10, ptr nocapture readnone %11, ptr nocapture readnone %12, ptr nocapture readnone %13, ptr noundef %14) #2 {
  %16 = icmp eq ptr %14, null
  br i1 %16, label %61, label %17

17:                                               ; preds = %15
  %18 = load i64, ptr %14, align 1
  %19 = getelementptr inbounds i8, ptr %14, i64 16
  %20 = shl i64 %18, 3
  %21 = getelementptr inbounds i8, ptr %19, i64 %20
  %22 = getelementptr inbounds i8, ptr %21, i64 16
  %23 = load ptr, ptr %22, align 1
  %24 = icmp ne ptr %3, %2
  %25 = icmp sgt i64 %18, 0
  %26 = and i1 %24, %25
  br i1 %26, label %27, label %60

27:                                               ; preds = %17
  %28 = getelementptr inbounds i8, ptr %21, i64 8
  %29 = load i64, ptr %28, align 1
  %30 = load i64, ptr %21, align 1
  %31 = mul nsw i64 %29, %30
  br label %32

32:                                               ; preds = %27, %41
  %33 = phi i64 [ 0, %27 ], [ %42, %41 ]
  %34 = getelementptr inbounds %struct.view, ptr %6, i64 %33, i32 1
  %35 = load i64, ptr %34, align 8, !tbaa !14
  %36 = icmp sgt i64 %35, 0
  br i1 %36, label %37, label %41

37:                                               ; preds = %32
  %38 = getelementptr inbounds %struct.view, ptr %6, i64 %33
  %39 = load ptr, ptr %38, align 8, !tbaa !16
  %40 = getelementptr inbounds double, ptr %19, i64 %33
  br label %44

41:                                               ; preds = %57, %32
  %42 = add nuw nsw i64 %33, 1
  %43 = icmp eq i64 %42, %18
  br i1 %43, label %60, label %32, !llvm.loop !23

44:                                               ; preds = %37, %57
  %45 = phi i64 [ 0, %37 ], [ %58, %57 ]
  %46 = getelementptr inbounds i64, ptr %39, i64 %45
  %47 = load i64, ptr %46, align 8, !tbaa !9
  %48 = icmp slt i64 %47, %31
  br i1 %48, label %49, label %57

49:                                               ; preds = %44
  %50 = getelementptr inbounds double, ptr %23, i64 %47
  %51 = load double, ptr %50, align 8, !tbaa !17
  %52 = fmul double %51, 2.000000e+00
  %53 = load double, ptr %40, align 8, !tbaa !17
  %54 = getelementptr inbounds double, ptr %3, i64 %47
  %55 = load double, ptr %54, align 8, !tbaa !17
  %56 = tail call double @llvm.fmuladd.f64(double %52, double %53, double %55)
  store double %56, ptr %54, align 8, !tbaa !17
  br label %57

57:                                               ; preds = %49, %44
  %58 = add nuw nsw i64 %45, 1
  %59 = icmp eq i64 %58, %35
  br i1 %59, label %41, label %44, !llvm.loop !24

60:                                               ; preds = %41, %17
  tail call void @free(ptr noundef %14) #16
  br label %61

61:                                               ; preds = %15, %60
  ret void
}

; Function Attrs: mustprogress noinline nounwind willreturn uwtable
define internal void @emit(ptr nocapture noundef readonly %0, ptr nocapture noundef %1, ptr nocapture noundef writeonly %2, i64 noundef %3) #3 {
  %5 = load ptr, ptr %1, align 8, !tbaa !5
  %6 = icmp eq ptr %5, null
  br i1 %6, label %13, label %7

7:                                                ; preds = %4
  %8 = load i32, ptr %0, align 8, !tbaa !11
  %9 = icmp eq i32 %8, 0
  br i1 %9, label %10, label %13

10:                                               ; preds = %7
  store ptr null, ptr %1, align 8, !tbaa !5
  %11 = getelementptr inbounds i8, ptr %5, i64 16
  %12 = shl nsw i64 %3, 3
  tail call void @llvm.memcpy.p0.p0.i64(ptr align 8 %2, ptr nonnull align 1 %11, i64 %12, i1 false)
  tail call void @free(ptr noundef nonnull %5) #16
  br label %13

13:                                               ; preds = %4, %7, %10
  ret void
}

; Function Attrs: mustprogress nounwind willreturn uwtable
define internal ptr @emit_aug(ptr nocapture noundef readonly %0, ptr nocapture readnone %1, ptr nocapture noundef %2, ptr nocapture readnone %3, ptr nocapture noundef writeonly %4, ptr nocapture readnone %5, i64 noundef %6, i64 %7) #4 {
  %9 = load ptr, ptr %2, align 8, !tbaa !5
  %10 = icmp eq ptr %9, null
  br i1 %10, label %19, label %11

11:                                               ; preds = %8
  %12 = load i32, ptr %0, align 8, !tbaa !11
  %13 = icmp eq i32 %12, 0
  br i1 %13, label %14, label %19

14:                                               ; preds = %11
  store ptr null, ptr %2, align 8, !tbaa !5
  %15 = getelementptr inbounds i8, ptr %9, i64 8
  %16 = load ptr, ptr %15, align 1
  %17 = getelementptr inbounds i8, ptr %9, i64 16
  %18 = shl nsw i64 %6, 3
  tail call void @llvm.memcpy.p0.p0.i64(ptr align 8 %4, ptr nonnull align 1 %17, i64 %18, i1 false)
  tail call void @free(ptr noundef nonnull %9) #16
  br label %19

19:                                               ; preds = %8, %11, %14
  %20 = phi ptr [ %16, %14 ], [ null, %11 ], [ null, %8 ]
  ret ptr %20
}

; Function Attrs: nofree norecurse nosync nounwind memory(argmem: readwrite) uwtable
define internal void @emit_rev(ptr nocapture readnone %0, ptr nocapture readnone %1, ptr nocapture readnone %2, ptr nocapture readnone %3, ptr noundef readnone %4, ptr noundef %5, i64 noundef %6, i64 %7, ptr noundef %8) #5 {
  %10 = icmp eq ptr %5, %4
  br i1 %10, label %27, label %11

11:                                               ; preds = %9
  %12 = icmp eq ptr %8, null
  %13 = getelementptr inbounds i8, ptr %8, i64 16
  %14 = icmp sgt i64 %6, 0
  br i1 %14, label %15, label %27

15:                                               ; preds = %11, %23
  %16 = phi i64 [ %25, %23 ], [ 0, %11 ]
  br i1 %12, label %23, label %17

17:                                               ; preds = %15
  %18 = getelementptr inbounds double, ptr %5, i64 %16
  %19 = load double, ptr %18, align 8, !tbaa !17
  %20 = getelementptr inbounds double, ptr %13, i64 %16
  %21 = load double, ptr %20, align 8, !tbaa !17
  %22 = fadd double %19, %21
  store double %22, ptr %20, align 8, !tbaa !17
  br label %23

23:                                               ; preds = %17, %15
  %24 = getelementptr inbounds double, ptr %5, i64 %16
  store double 0.000000e+00, ptr %24, align 8, !tbaa !17
  %25 = add nuw nsw i64 %16, 1
  %26 = icmp eq i64 %25, %6
  br i1 %26, label %27, label %15, !llvm.loop !25

27:                                               ; preds = %23, %11, %9
  ret void
}

; Function Attrs: nounwind uwtable
define dso_local double @f(ptr nocapture noundef readonly %0, i64 noundef %1, ptr nocapture noundef readonly %2, i64 noundef %3) #6 {
  %5 = alloca %struct.context, align 8
  %6 = alloca ptr, align 8
  %7 = alloca i64, align 8
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %5) #16
  store i64 0, ptr %5, align 8
  %8 = shl i64 %1, 3
  %9 = add nsw i64 %8, 16
  %10 = tail call noalias ptr @malloc(i64 noundef %9) #15
  %11 = getelementptr inbounds %struct.context, ptr %5, i64 0, i32 1
  store ptr null, ptr %10, align 8, !tbaa !26
  %12 = getelementptr inbounds %struct.owner, ptr %10, i64 0, i32 1
  store i64 %8, ptr %12, align 8, !tbaa !28
  %13 = getelementptr i8, ptr %10, i64 16
  %14 = icmp sgt i64 %1, 0
  br i1 %14, label %15, label %16

15:                                               ; preds = %4
  tail call void @llvm.memcpy.p0.p0.i64(ptr align 8 %13, ptr align 8 %0, i64 %8, i1 false), !tbaa !17
  br label %16

16:                                               ; preds = %15, %4
  %17 = tail call noalias ptr @malloc(i64 noundef %9) #15
  store ptr %10, ptr %17, align 8, !tbaa !26
  %18 = getelementptr inbounds %struct.owner, ptr %17, i64 0, i32 1
  store i64 %8, ptr %18, align 8, !tbaa !28
  %19 = getelementptr inbounds i8, ptr %17, i64 16
  br i1 %14, label %24, label %20

20:                                               ; preds = %24, %16
  %21 = tail call noalias ptr @malloc(i64 noundef %9) #15
  store ptr %17, ptr %21, align 8, !tbaa !26
  %22 = getelementptr inbounds %struct.owner, ptr %21, i64 0, i32 1
  store i64 %8, ptr %22, align 8, !tbaa !28
  store ptr %21, ptr %11, align 8, !tbaa !29
  %23 = getelementptr inbounds i8, ptr %21, i64 16
  br i1 %14, label %36, label %32

24:                                               ; preds = %16, %24
  %25 = phi i64 [ %30, %24 ], [ 0, %16 ]
  %26 = getelementptr inbounds double, ptr %13, i64 %25
  %27 = load double, ptr %26, align 8, !tbaa !17
  %28 = fadd double %27, 1.000000e+00
  %29 = getelementptr inbounds double, ptr %19, i64 %25
  store double %28, ptr %29, align 8, !tbaa !17
  %30 = add nuw nsw i64 %25, 1
  %31 = icmp eq i64 %30, %1
  br i1 %31, label %20, label %24, !llvm.loop !30

32:                                               ; preds = %36, %20
  %33 = tail call noalias ptr @malloc(i64 noundef %9) #15
  store ptr %21, ptr %33, align 8, !tbaa !26
  %34 = getelementptr inbounds %struct.owner, ptr %33, i64 0, i32 1
  store i64 %8, ptr %34, align 8, !tbaa !28
  %35 = getelementptr inbounds i8, ptr %33, i64 16
  br i1 %14, label %48, label %44

36:                                               ; preds = %20, %36
  %37 = phi i64 [ %42, %36 ], [ 0, %20 ]
  %38 = getelementptr inbounds double, ptr %19, i64 %37
  %39 = load double, ptr %38, align 8, !tbaa !17
  %40 = fadd double %39, 1.000000e+00
  %41 = getelementptr inbounds double, ptr %23, i64 %37
  store double %40, ptr %41, align 8, !tbaa !17
  %42 = add nuw nsw i64 %37, 1
  %43 = icmp eq i64 %42, %1
  br i1 %43, label %32, label %36, !llvm.loop !31

44:                                               ; preds = %48, %32
  %45 = tail call noalias ptr @malloc(i64 noundef %9) #15
  store ptr %33, ptr %45, align 8, !tbaa !26
  %46 = getelementptr inbounds %struct.owner, ptr %45, i64 0, i32 1
  store i64 %8, ptr %46, align 8, !tbaa !28
  %47 = getelementptr inbounds i8, ptr %45, i64 16
  br i1 %14, label %60, label %56

48:                                               ; preds = %32, %48
  %49 = phi i64 [ %54, %48 ], [ 0, %32 ]
  %50 = getelementptr inbounds double, ptr %23, i64 %49
  %51 = load double, ptr %50, align 8, !tbaa !17
  %52 = fadd double %51, 1.000000e+00
  %53 = getelementptr inbounds double, ptr %35, i64 %49
  store double %52, ptr %53, align 8, !tbaa !17
  %54 = add nuw nsw i64 %49, 1
  %55 = icmp eq i64 %54, %1
  br i1 %55, label %44, label %48, !llvm.loop !32

56:                                               ; preds = %60, %44
  %57 = tail call noalias ptr @malloc(i64 noundef %9) #15
  store ptr %45, ptr %57, align 8, !tbaa !26
  %58 = getelementptr inbounds %struct.owner, ptr %57, i64 0, i32 1
  store i64 %8, ptr %58, align 8, !tbaa !28
  %59 = getelementptr inbounds i8, ptr %57, i64 16
  br i1 %14, label %72, label %68

60:                                               ; preds = %44, %60
  %61 = phi i64 [ %66, %60 ], [ 0, %44 ]
  %62 = getelementptr inbounds double, ptr %35, i64 %61
  %63 = load double, ptr %62, align 8, !tbaa !17
  %64 = fadd double %63, 1.000000e+00
  %65 = getelementptr inbounds double, ptr %47, i64 %61
  store double %64, ptr %65, align 8, !tbaa !17
  %66 = add nuw nsw i64 %61, 1
  %67 = icmp eq i64 %66, %1
  br i1 %67, label %56, label %60, !llvm.loop !33

68:                                               ; preds = %72, %56
  %69 = tail call noalias ptr @malloc(i64 noundef %9) #15
  store ptr %57, ptr %69, align 8, !tbaa !26
  %70 = getelementptr inbounds %struct.owner, ptr %69, i64 0, i32 1
  store i64 %8, ptr %70, align 8, !tbaa !28
  store ptr %69, ptr %11, align 8, !tbaa !29
  %71 = getelementptr inbounds i8, ptr %69, i64 16
  br i1 %14, label %84, label %80

72:                                               ; preds = %56, %72
  %73 = phi i64 [ %78, %72 ], [ 0, %56 ]
  %74 = getelementptr inbounds double, ptr %47, i64 %73
  %75 = load double, ptr %74, align 8, !tbaa !17
  %76 = fadd double %75, 1.000000e+00
  %77 = getelementptr inbounds double, ptr %59, i64 %73
  store double %76, ptr %77, align 8, !tbaa !17
  %78 = add nuw nsw i64 %73, 1
  %79 = icmp eq i64 %78, %1
  br i1 %79, label %68, label %72, !llvm.loop !34

80:                                               ; preds = %84, %68
  %81 = tail call noalias ptr @malloc(i64 noundef %9) #15
  store ptr %69, ptr %81, align 8, !tbaa !26
  %82 = getelementptr inbounds %struct.owner, ptr %81, i64 0, i32 1
  store i64 %8, ptr %82, align 8, !tbaa !28
  %83 = getelementptr inbounds i8, ptr %81, i64 16
  br i1 %14, label %96, label %92

84:                                               ; preds = %68, %84
  %85 = phi i64 [ %90, %84 ], [ 0, %68 ]
  %86 = getelementptr inbounds double, ptr %59, i64 %85
  %87 = load double, ptr %86, align 8, !tbaa !17
  %88 = fadd double %87, 1.000000e+00
  %89 = getelementptr inbounds double, ptr %71, i64 %85
  store double %88, ptr %89, align 8, !tbaa !17
  %90 = add nuw nsw i64 %85, 1
  %91 = icmp eq i64 %90, %1
  br i1 %91, label %80, label %84, !llvm.loop !35

92:                                               ; preds = %96, %80
  %93 = tail call noalias ptr @malloc(i64 noundef %9) #15
  store ptr %81, ptr %93, align 8, !tbaa !26
  %94 = getelementptr inbounds %struct.owner, ptr %93, i64 0, i32 1
  store i64 %8, ptr %94, align 8, !tbaa !28
  %95 = getelementptr inbounds i8, ptr %93, i64 16
  br i1 %14, label %108, label %104

96:                                               ; preds = %80, %96
  %97 = phi i64 [ %102, %96 ], [ 0, %80 ]
  %98 = getelementptr inbounds double, ptr %71, i64 %97
  %99 = load double, ptr %98, align 8, !tbaa !17
  %100 = fadd double %99, 1.000000e+00
  %101 = getelementptr inbounds double, ptr %83, i64 %97
  store double %100, ptr %101, align 8, !tbaa !17
  %102 = add nuw nsw i64 %97, 1
  %103 = icmp eq i64 %102, %1
  br i1 %103, label %92, label %96, !llvm.loop !36

104:                                              ; preds = %108, %92
  %105 = tail call noalias ptr @malloc(i64 noundef %9) #15
  store ptr %93, ptr %105, align 8, !tbaa !26
  %106 = getelementptr inbounds %struct.owner, ptr %105, i64 0, i32 1
  store i64 %8, ptr %106, align 8, !tbaa !28
  %107 = getelementptr inbounds i8, ptr %105, i64 16
  br i1 %14, label %123, label %116

108:                                              ; preds = %92, %108
  %109 = phi i64 [ %114, %108 ], [ 0, %92 ]
  %110 = getelementptr inbounds double, ptr %83, i64 %109
  %111 = load double, ptr %110, align 8, !tbaa !17
  %112 = fadd double %111, 1.000000e+00
  %113 = getelementptr inbounds double, ptr %95, i64 %109
  store double %112, ptr %113, align 8, !tbaa !17
  %114 = add nuw nsw i64 %109, 1
  %115 = icmp eq i64 %114, %1
  br i1 %115, label %104, label %108, !llvm.loop !37

116:                                              ; preds = %123, %104
  %117 = shl i64 %3, 4
  %118 = add nsw i64 %117, 16
  %119 = tail call noalias ptr @malloc(i64 noundef %118) #15
  store ptr %105, ptr %119, align 8, !tbaa !26
  %120 = getelementptr inbounds %struct.owner, ptr %119, i64 0, i32 1
  store i64 %117, ptr %120, align 8, !tbaa !28
  store ptr %119, ptr %11, align 8, !tbaa !29
  %121 = getelementptr inbounds i8, ptr %119, i64 16
  %122 = icmp sgt i64 %3, 0
  br i1 %122, label %138, label %131

123:                                              ; preds = %104, %123
  %124 = phi i64 [ %129, %123 ], [ 0, %104 ]
  %125 = getelementptr inbounds double, ptr %95, i64 %124
  %126 = load double, ptr %125, align 8, !tbaa !17
  %127 = fadd double %126, 1.000000e+00
  %128 = getelementptr inbounds double, ptr %107, i64 %124
  store double %127, ptr %128, align 8, !tbaa !17
  %129 = add nuw nsw i64 %124, 1
  %130 = icmp eq i64 %129, %1
  br i1 %130, label %116, label %123, !llvm.loop !38

131:                                              ; preds = %138, %116
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %6) #16
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %7) #16
  call void @gather(ptr noundef nonnull %5, ptr noundef nonnull %107, i64 noundef %1, ptr noundef nonnull %121, i64 noundef %3, ptr noundef nonnull %6, ptr noundef nonnull %7)
  %132 = shl nsw i64 %3, 3
  %133 = add nsw i64 %132, 16
  %134 = tail call noalias ptr @malloc(i64 noundef %133) #15
  store ptr %119, ptr %134, align 8, !tbaa !26
  %135 = getelementptr inbounds %struct.owner, ptr %134, i64 0, i32 1
  store i64 %132, ptr %135, align 8, !tbaa !28
  store ptr %134, ptr %11, align 8, !tbaa !29
  %136 = getelementptr inbounds i8, ptr %134, i64 16
  %137 = load i64, ptr %7, align 8, !tbaa !9
  call void @emit(ptr noundef nonnull %5, ptr noundef nonnull %6, ptr noundef nonnull %136, i64 noundef %137)
  br i1 %122, label %151, label %149

138:                                              ; preds = %116, %138
  %139 = phi i64 [ %147, %138 ], [ 0, %116 ]
  %140 = getelementptr inbounds %struct.view, ptr %121, i64 %139
  %141 = getelementptr inbounds %struct.view, ptr %2, i64 %139
  %142 = load ptr, ptr %141, align 8, !tbaa !16
  %143 = getelementptr inbounds %struct.view, ptr %2, i64 %139, i32 1
  %144 = load i64, ptr %143, align 8, !tbaa !14
  %145 = tail call i64 @llvm.smax.i64(i64 %144, i64 0)
  store ptr %142, ptr %140, align 8, !tbaa.struct !39
  %146 = getelementptr inbounds i8, ptr %140, i64 8
  store i64 %145, ptr %146, align 8, !tbaa.struct !40
  %147 = add nuw nsw i64 %139, 1
  %148 = icmp eq i64 %147, %3
  br i1 %148, label %131, label %138, !llvm.loop !41

149:                                              ; preds = %151, %131
  %150 = phi double [ 0.000000e+00, %131 ], [ %156, %151 ]
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %7) #16
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %6) #16
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %5) #16
  ret double %150

151:                                              ; preds = %131, %151
  %152 = phi i64 [ %157, %151 ], [ 0, %131 ]
  %153 = phi double [ %156, %151 ], [ 0.000000e+00, %131 ]
  %154 = getelementptr inbounds double, ptr %136, i64 %152
  %155 = load double, ptr %154, align 8, !tbaa !17
  %156 = fadd double %153, %155
  %157 = add nuw nsw i64 %152, 1
  %158 = icmp eq i64 %157, %3
  br i1 %158, label %149, label %151, !llvm.loop !42
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.start.p0(i64 immarg, ptr nocapture) #7

; Function Attrs: mustprogress nocallback nofree nounwind willreturn memory(argmem: write)
declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg) #8

; Function Attrs: mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.end.p0(i64 immarg, ptr nocapture) #7

; Function Attrs: mustprogress nocallback nofree nounwind willreturn memory(argmem: readwrite)
declare void @llvm.memcpy.p0.p0.i64(ptr noalias nocapture writeonly, ptr noalias nocapture readonly, i64, i1 immarg) #9

; Function Attrs: nounwind uwtable
define dso_local noundef i32 @main() local_unnamed_addr #6 {
  %1 = alloca [7 x double], align 16
  %2 = alloca [7 x double], align 16
  %3 = alloca [7 x double], align 16
  %4 = alloca [10 x i64], align 16
  %5 = alloca [5 x %struct.view], align 16
  call void @llvm.lifetime.start.p0(i64 56, ptr nonnull %1) #16
  call void @llvm.lifetime.start.p0(i64 56, ptr nonnull %2) #16
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(56) %2, i8 0, i64 56, i1 false)
  call void @llvm.lifetime.start.p0(i64 56, ptr nonnull %3) #16
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(56) %3, i8 0, i64 56, i1 false)
  call void @llvm.lifetime.start.p0(i64 80, ptr nonnull %4) #16
  call void @llvm.lifetime.start.p0(i64 80, ptr nonnull %5) #16
  br label %6

6:                                                ; preds = %0, %6
  %7 = phi i64 [ 0, %0 ], [ %11, %6 ]
  %8 = sitofp i64 %7 to double
  %9 = tail call double @llvm.fmuladd.f64(double %8, double 5.000000e-01, double 2.500000e-01)
  %10 = getelementptr inbounds [7 x double], ptr %1, i64 0, i64 %7
  store double %9, ptr %10, align 8, !tbaa !17
  %11 = add nuw nsw i64 %7, 1
  %12 = icmp eq i64 %11, 7
  br i1 %12, label %17, label %6, !llvm.loop !43

13:                                               ; preds = %17
  %14 = load i32, ptr @enzyme_dup, align 4, !tbaa !44
  %15 = load i32, ptr @enzyme_const, align 4, !tbaa !44
  %16 = call double (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @f, i32 noundef %14, ptr noundef nonnull %1, ptr noundef nonnull %2, i32 noundef %15, i64 noundef 7, i32 noundef %15, ptr noundef nonnull %5, i32 noundef %15, i64 noundef 5) #16
  br label %45

17:                                               ; preds = %6, %17
  %18 = phi i64 [ %40, %17 ], [ 0, %6 ]
  %19 = shl nuw nsw i64 %18, 1
  %20 = getelementptr inbounds [10 x i64], ptr %4, i64 0, i64 %19
  store i64 %18, ptr %20, align 16, !tbaa !9
  %21 = add nuw nsw i64 %18, 3
  %22 = icmp eq i64 %18, 4
  %23 = select i1 %22, i64 0, i64 %21
  %24 = or i64 %19, 1
  %25 = getelementptr inbounds [10 x i64], ptr %4, i64 0, i64 %24
  store i64 %23, ptr %25, align 8, !tbaa !9
  %26 = getelementptr inbounds [5 x %struct.view], ptr %5, i64 0, i64 %18
  store ptr %20, ptr %26, align 16, !tbaa.struct !39
  %27 = getelementptr inbounds i8, ptr %26, i64 8
  store i64 2, ptr %27, align 8, !tbaa.struct !40
  %28 = getelementptr inbounds [7 x double], ptr %1, i64 0, i64 %18
  %29 = load double, ptr %28, align 8, !tbaa !17
  %30 = fadd double %29, 9.000000e+00
  %31 = getelementptr inbounds [7 x double], ptr %3, i64 0, i64 %18
  %32 = load double, ptr %31, align 8, !tbaa !17
  %33 = call double @llvm.fmuladd.f64(double %30, double 2.000000e+00, double %32)
  store double %33, ptr %31, align 8, !tbaa !17
  %34 = getelementptr inbounds [7 x double], ptr %1, i64 0, i64 %23
  %35 = load double, ptr %34, align 8, !tbaa !17
  %36 = fadd double %35, 9.000000e+00
  %37 = getelementptr inbounds [7 x double], ptr %3, i64 0, i64 %23
  %38 = load double, ptr %37, align 8, !tbaa !17
  %39 = call double @llvm.fmuladd.f64(double %36, double 2.000000e+00, double %38)
  store double %39, ptr %37, align 8, !tbaa !17
  %40 = add nuw nsw i64 %18, 1
  %41 = icmp eq i64 %40, 5
  br i1 %41, label %13, label %17, !llvm.loop !45

42:                                               ; preds = %45
  %43 = add nuw nsw i64 %46, 1
  %44 = icmp eq i64 %43, 7
  br i1 %44, label %58, label %45, !llvm.loop !46

45:                                               ; preds = %13, %42
  %46 = phi i64 [ 0, %13 ], [ %43, %42 ]
  %47 = getelementptr inbounds [7 x double], ptr %2, i64 0, i64 %46
  %48 = load double, ptr %47, align 8, !tbaa !17
  %49 = getelementptr inbounds [7 x double], ptr %3, i64 0, i64 %46
  %50 = load double, ptr %49, align 8, !tbaa !17
  %51 = fsub double %48, %50
  %52 = fcmp ule double %51, 0x3D719799812DEA11
  %53 = fcmp uge double %51, 0xBD719799812DEA11
  %54 = and i1 %52, %53
  br i1 %54, label %42, label %80

55:                                               ; preds = %72
  %56 = add nuw nsw i64 %59, 1
  %57 = icmp eq i64 %56, 5
  br i1 %57, label %80, label %58, !llvm.loop !47

58:                                               ; preds = %42, %55
  %59 = phi i64 [ %56, %55 ], [ 0, %42 ]
  %60 = getelementptr inbounds [5 x %struct.view], ptr %5, i64 0, i64 %59
  %61 = load ptr, ptr %60, align 16, !tbaa !16
  %62 = shl nuw nsw i64 %59, 1
  %63 = getelementptr inbounds i64, ptr %4, i64 %62
  %64 = icmp eq ptr %61, %63
  br i1 %64, label %65, label %80

65:                                               ; preds = %58
  %66 = getelementptr inbounds [5 x %struct.view], ptr %5, i64 0, i64 %59, i32 1
  %67 = load i64, ptr %66, align 8, !tbaa !14
  %68 = icmp eq i64 %67, 2
  br i1 %68, label %69, label %80

69:                                               ; preds = %65
  %70 = load i64, ptr %61, align 8, !tbaa !9
  %71 = icmp eq i64 %70, %59
  br i1 %71, label %72, label %80

72:                                               ; preds = %69
  %73 = or i64 %62, 1
  %74 = getelementptr inbounds [10 x i64], ptr %4, i64 0, i64 %73
  %75 = load i64, ptr %74, align 8, !tbaa !9
  %76 = add nuw nsw i64 %59, 3
  %77 = icmp eq i64 %59, 4
  %78 = select i1 %77, i64 0, i64 %76
  %79 = icmp eq i64 %75, %78
  br i1 %79, label %55, label %80

80:                                               ; preds = %45, %55, %72, %69, %65, %58
  %81 = phi i32 [ 2, %58 ], [ 2, %65 ], [ 2, %69 ], [ 2, %72 ], [ 0, %55 ], [ 1, %45 ]
  call void @llvm.lifetime.end.p0(i64 80, ptr nonnull %5) #16
  call void @llvm.lifetime.end.p0(i64 80, ptr nonnull %4) #16
  call void @llvm.lifetime.end.p0(i64 56, ptr nonnull %3) #16
  call void @llvm.lifetime.end.p0(i64 56, ptr nonnull %2) #16
  call void @llvm.lifetime.end.p0(i64 56, ptr nonnull %1) #16
  ret i32 %81
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare double @llvm.fmuladd.f64(double, double, double) #10

declare double @__enzyme_autodiff(ptr noundef, ...) local_unnamed_addr

; Function Attrs: mustprogress nofree nounwind willreturn allockind("alloc,uninitialized") allocsize(0) memory(inaccessiblemem: readwrite)
declare noalias noundef ptr @malloc(i64 noundef) local_unnamed_addr #12

; Function Attrs: mustprogress nounwind willreturn allockind("free") memory(argmem: readwrite, inaccessiblemem: readwrite)
declare void @free(ptr allocptr nocapture noundef) local_unnamed_addr #13

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare i64 @llvm.smax.i64(i64, i64) #14

attributes #0 = { nofree noinline nounwind uwtable }
attributes #1 = { nofree nounwind uwtable }
attributes #2 = { nounwind memory(read, argmem: readwrite, inaccessiblemem: readwrite) uwtable }
attributes #3 = { mustprogress noinline nounwind willreturn uwtable }
attributes #4 = { mustprogress nounwind willreturn uwtable }
attributes #5 = { nofree norecurse nosync nounwind memory(argmem: readwrite) uwtable }
attributes #6 = { nounwind uwtable }
attributes #7 = { mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
attributes #8 = { mustprogress nocallback nofree nounwind willreturn memory(argmem: write) }
attributes #9 = { mustprogress nocallback nofree nounwind willreturn memory(argmem: readwrite) }
attributes #10 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #12 = { mustprogress nofree nounwind willreturn allockind("alloc,uninitialized") allocsize(0) memory(inaccessiblemem: readwrite) "alloc-family"="malloc" }
attributes #13 = { mustprogress nounwind willreturn allockind("free") memory(argmem: readwrite, inaccessiblemem: readwrite) "alloc-family"="malloc" }
attributes #14 = { nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #15 = { nounwind allocsize(0) }
attributes #16 = { nounwind }

!llvm.module.flags = !{!0, !1, !2, !3}

!0 = !{i32 1, !"wchar_size", i32 4}
!1 = !{i32 8, !"PIC Level", i32 2}
!2 = !{i32 7, !"PIE Level", i32 2}
!3 = !{i32 7, !"uwtable", i32 2}
!4 = !{}
!5 = !{!6, !6, i64 0}
!6 = !{!"any pointer", !7, i64 0}
!7 = !{!"omnipotent char", !8, i64 0}
!8 = !{!"Simple C/C++ TBAA"}
!9 = !{!10, !10, i64 0}
!10 = !{!"long", !7, i64 0}
!11 = !{!12, !13, i64 0}
!12 = !{!"context", !13, i64 0, !6, i64 8}
!13 = !{!"int", !7, i64 0}
!14 = !{!15, !10, i64 8}
!15 = !{!"view", !6, i64 0, !10, i64 8}
!16 = !{!15, !6, i64 0}
!17 = !{!18, !18, i64 0}
!18 = !{!"double", !7, i64 0}
!19 = distinct !{!19, !20, !21}
!20 = !{!"llvm.loop.mustprogress"}
!21 = !{!"llvm.loop.unroll.disable"}
!22 = distinct !{!22, !20, !21}
!23 = distinct !{!23, !20, !21}
!24 = distinct !{!24, !20, !21}
!25 = distinct !{!25, !20, !21}
!26 = !{!27, !6, i64 0}
!27 = !{!"owner", !6, i64 0, !10, i64 8}
!28 = !{!27, !10, i64 8}
!29 = !{!12, !6, i64 8}
!30 = distinct !{!30, !20, !21}
!31 = distinct !{!31, !20, !21}
!32 = distinct !{!32, !20, !21}
!33 = distinct !{!33, !20, !21}
!34 = distinct !{!34, !20, !21}
!35 = distinct !{!35, !20, !21}
!36 = distinct !{!36, !20, !21}
!37 = distinct !{!37, !20, !21}
!38 = distinct !{!38, !20, !21}
!39 = !{i64 0, i64 8, !5, i64 8, i64 8, !9}
!40 = !{i64 0, i64 8, !9}
!41 = distinct !{!41, !20, !21}
!42 = distinct !{!42, !20, !21}
!43 = distinct !{!43, !20, !21}
!44 = !{!13, !13, i64 0}
!45 = distinct !{!45, !20, !21}
!46 = distinct !{!46, !20, !21}
!47 = distinct !{!47, !20, !21}
