; RUN: if [ %llvmver -ge 16 ]; then %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S %s -o %t && %FileCheck %s < %t && %lli %t; fi
;
; A pointer read back out of bytes that were not stored as that pointer.
;
; @copy_view copies a struct that holds the pointer to the active x, as a
; whole (a memcpy), from memory the request owns into a local struct. The
; pointer that @data_of then reads out of the local struct was never stored
; there as a pointer, so what it refers to is not known: the slot it is kept
; in, beside the slot of the enzyme_const weights, must not be taken to hold
; constant data. Marking its loads inactive would drop the derivative with
; respect to x without a word. In @twice the bytes reach the struct through
; a copy of a copy.
;
; In @held the copied struct holds nothing but the pointer, and LLVM copies
; its eight bytes as one integer (load i64, store i64). The copy is reached
; through a slot that holds its address. An allocation that holds an integer
; which may carry the bits of a pointer is not constant data, so that slot
; must not be marked either.
;
; The slot of the weights is still proven, so each request is differentiated
; from copies. The lengths in @once and @twice are read out of the copied
; struct as well; the slots that hold them keep the warning. main returns an
; odd number for a wrong gradient and an even one for changed weights.

; CHECK: define internal {{.*}} @diffeonce.constplaces(
; CHECK: define internal {{.*}} @diffetwice.constplaces(
; CHECK: define internal {{.*}} @diffeheld.stackargs.constplaces(
;
; extern int enzyme_dup, enzyme_const;
; double __enzyme_autodiff(void *, ...);
;
; struct view { double *data; long n; };
; struct closure { const double **weights; double **x; long *n; };
;
; __attribute__((noinline)) static double body(struct closure *c) {
;   const double *w = *c->weights;
;   double *x = *c->x;
;   long n = *c->n;
;   double s = 0;
;   for (long i = 0; i < n; i++) s += w[i] * x[i] * x[i];
;   return s;
; }
;
; __attribute__((noinline)) static double *data_of(struct view *v) { return v->data; }
; __attribute__((noinline)) static void copy_view(struct view *to, const struct view *from) { *to = *from; }
;
; /* The view of the active x is copied as a whole into a local struct. The
;    pointer read back out of the copy is kept in a slot beside the weights. */
; double once(const struct view *xv, const double *weights) {
;   struct view local;
;   copy_view(&local, xv);
;   double *x = data_of(&local);
;   long n = local.n;
;   struct closure c = {&weights, &x, &n};
;   return body(&c);
; }
;
; /* The same through a copy of the copy. */
; double twice(const struct view *xv, const double *weights) {
;   struct view first, second;
;   copy_view(&first, xv);
;   copy_view(&second, &first);
;   double *x = data_of(&second);
;   long n = second.n;
;   struct closure c = {&weights, &x, &n};
;   return body(&c);
; }
;
; struct handle { double *p; };
; struct reaching { const double **weights; struct handle **h; long *n; };
;
; __attribute__((noinline)) static double through(struct reaching *c) {
;   const double *w = *c->weights;
;   double *x = (*c->h)->p;
;   long n = *c->n;
;   double s = 0;
;   for (long i = 0; i < n; i++) s += w[i] * x[i] * x[i];
;   return s;
; }
;
; /* A struct that holds nothing but the pointer to the active x is copied as a
;    whole: eight bytes, which LLVM copies as one integer. The closure reaches
;    the copy through a slot of its own. */
; double held(const struct handle *xh, const double *weights, long n) {
;   struct handle local = *xh;
;   struct handle *hp = &local;
;   struct reaching c = {&weights, &hp, &n};
;   return through(&c);
; }
;
; int main(void) {
;   double x[3] = {1.0, 2.0, 3.0}, dx[3] = {0, 0, 0};
;   double w[3] = {0.5, 0.25, 2.0};
;   struct view xv = {x, 3}, dxv = {dx, 3};
;   struct handle xh = {x}, dxh = {dx};
;   __enzyme_autodiff((void *)once, enzyme_dup, &xv, &dxv, enzyme_const, w);
;   if (dx[0] != 1.0 || dx[1] != 1.0 || dx[2] != 12.0) return 1;
;   if (w[0] != 0.5 || w[1] != 0.25 || w[2] != 2.0) return 2;
;   dx[0] = dx[1] = dx[2] = 0;
;   __enzyme_autodiff((void *)twice, enzyme_dup, &xv, &dxv, enzyme_const, w);
;   if (dx[0] != 1.0 || dx[1] != 1.0 || dx[2] != 12.0) return 3;
;   if (w[0] != 0.5 || w[1] != 0.25 || w[2] != 2.0) return 4;
;   dx[0] = dx[1] = dx[2] = 0;
;   __enzyme_autodiff((void *)held, enzyme_dup, &xh, &dxh, enzyme_const, w, enzyme_const, 3L);
;   if (dx[0] != 1.0 || dx[1] != 1.0 || dx[2] != 12.0) return 5;
;   if (w[0] != 0.5 || w[1] != 0.25 || w[2] != 2.0) return 6;
;   return 0;
; }

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

%struct.view = type { ptr, i64 }
%struct.closure = type { ptr, ptr, ptr }
%struct.handle = type { ptr }
%struct.reaching = type { ptr, ptr, ptr }

@__const.main.x = private unnamed_addr constant [3 x double] [double 1.000000e+00, double 2.000000e+00, double 3.000000e+00], align 16
@__const.main.w = private unnamed_addr constant [3 x double] [double 5.000000e-01, double 2.500000e-01, double 2.000000e+00], align 16

; Function Attrs: nofree nosync nounwind memory(read, argmem: readwrite, inaccessiblemem: none) uwtable
define dso_local double @once(ptr nocapture noundef readonly %xv, ptr noundef %weights) #0 {
entry:
  %weights.addr = alloca ptr, align 8
  %local = alloca %struct.view, align 8
  %x = alloca ptr, align 8
  %n = alloca i64, align 8
  %c = alloca %struct.closure, align 8
  store ptr %weights, ptr %weights.addr, align 8, !tbaa !5
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %local) #11
  call fastcc void @copy_view(ptr noundef nonnull %local, ptr noundef %xv)
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %x) #11
  %call = call fastcc ptr @data_of(ptr noundef nonnull %local)
  store ptr %call, ptr %x, align 8, !tbaa !5
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %n) #11
  %n1 = getelementptr inbounds %struct.view, ptr %local, i64 0, i32 1
  %0 = load i64, ptr %n1, align 8, !tbaa !9
  store i64 %0, ptr %n, align 8, !tbaa !12
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %c) #11
  store ptr %weights.addr, ptr %c, align 8, !tbaa !13
  %x3 = getelementptr inbounds %struct.closure, ptr %c, i64 0, i32 1
  store ptr %x, ptr %x3, align 8, !tbaa !15
  %n4 = getelementptr inbounds %struct.closure, ptr %c, i64 0, i32 2
  store ptr %n, ptr %n4, align 8, !tbaa !16
  %call5 = call fastcc double @body(ptr noundef nonnull %c)
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %c) #11
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %n) #11
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %x) #11
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %local) #11
  ret double %call5
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.start.p0(i64 immarg, ptr nocapture) #1

; Function Attrs: mustprogress nofree noinline nosync nounwind willreturn memory(argmem: readwrite) uwtable
define internal fastcc void @copy_view(ptr nocapture noundef writeonly %to, ptr nocapture noundef readonly %from) unnamed_addr #2 {
entry:
  tail call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 8 dereferenceable(16) %to, ptr noundef nonnull align 8 dereferenceable(16) %from, i64 16, i1 false), !tbaa.struct !17
  ret void
}

; Function Attrs: mustprogress nofree noinline norecurse nosync nounwind willreturn memory(argmem: read) uwtable
define internal fastcc ptr @data_of(ptr nocapture noundef readonly %v) unnamed_addr #3 {
entry:
  %0 = load ptr, ptr %v, align 8, !tbaa !18
  ret ptr %0
}

; Function Attrs: nofree noinline nosync nounwind memory(read, inaccessiblemem: none) uwtable
define internal fastcc double @body(ptr nocapture noundef readonly %c) unnamed_addr #4 {
entry:
  %0 = load ptr, ptr %c, align 8, !tbaa !13
  %1 = load ptr, ptr %0, align 8, !tbaa !5
  %x1 = getelementptr inbounds %struct.closure, ptr %c, i64 0, i32 1
  %2 = load ptr, ptr %x1, align 8, !tbaa !15
  %3 = load ptr, ptr %2, align 8, !tbaa !5
  %n2 = getelementptr inbounds %struct.closure, ptr %c, i64 0, i32 2
  %4 = load ptr, ptr %n2, align 8, !tbaa !16
  %5 = load i64, ptr %4, align 8, !tbaa !12
  %cmp14 = icmp sgt i64 %5, 0
  br i1 %cmp14, label %for.body, label %for.cond.cleanup

for.cond.cleanup:                                 ; preds = %for.body, %entry
  %s.0.lcssa = phi double [ 0.000000e+00, %entry ], [ %8, %for.body ]
  ret double %s.0.lcssa

for.body:                                         ; preds = %entry, %for.body
  %i.016 = phi i64 [ %inc, %for.body ], [ 0, %entry ]
  %s.015 = phi double [ %8, %for.body ], [ 0.000000e+00, %entry ]
  %arrayidx = getelementptr inbounds double, ptr %1, i64 %i.016
  %6 = load double, ptr %arrayidx, align 8, !tbaa !19
  %arrayidx3 = getelementptr inbounds double, ptr %3, i64 %i.016
  %7 = load double, ptr %arrayidx3, align 8, !tbaa !19
  %mul = fmul double %6, %7
  %8 = tail call double @llvm.fmuladd.f64(double %mul, double %7, double %s.015)
  %inc = add nuw nsw i64 %i.016, 1
  %exitcond.not = icmp eq i64 %inc, %5
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body, !llvm.loop !21
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.end.p0(i64 immarg, ptr nocapture) #1

; Function Attrs: nofree nosync nounwind memory(read, argmem: readwrite, inaccessiblemem: none) uwtable
define dso_local double @twice(ptr nocapture noundef readonly %xv, ptr noundef %weights) #0 {
entry:
  %weights.addr = alloca ptr, align 8
  %first = alloca %struct.view, align 8
  %second = alloca %struct.view, align 8
  %x = alloca ptr, align 8
  %n = alloca i64, align 8
  %c = alloca %struct.closure, align 8
  store ptr %weights, ptr %weights.addr, align 8, !tbaa !5
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %first) #11
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %second) #11
  call fastcc void @copy_view(ptr noundef nonnull %first, ptr noundef %xv)
  call fastcc void @copy_view(ptr noundef nonnull %second, ptr noundef nonnull %first)
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %x) #11
  %call = call fastcc ptr @data_of(ptr noundef nonnull %second)
  store ptr %call, ptr %x, align 8, !tbaa !5
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %n) #11
  %n1 = getelementptr inbounds %struct.view, ptr %second, i64 0, i32 1
  %0 = load i64, ptr %n1, align 8, !tbaa !9
  store i64 %0, ptr %n, align 8, !tbaa !12
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %c) #11
  store ptr %weights.addr, ptr %c, align 8, !tbaa !13
  %x3 = getelementptr inbounds %struct.closure, ptr %c, i64 0, i32 1
  store ptr %x, ptr %x3, align 8, !tbaa !15
  %n4 = getelementptr inbounds %struct.closure, ptr %c, i64 0, i32 2
  store ptr %n, ptr %n4, align 8, !tbaa !16
  %call5 = call fastcc double @body(ptr noundef nonnull %c)
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %c) #11
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %n) #11
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %x) #11
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %second) #11
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %first) #11
  ret double %call5
}

; Function Attrs: nofree nosync nounwind memory(read, inaccessiblemem: none) uwtable
define dso_local double @held(ptr nocapture noundef readonly %xh, ptr noundef %weights, i64 noundef %n) #5 {
entry:
  %weights.addr = alloca ptr, align 8
  %n.addr = alloca i64, align 8
  %local = alloca %struct.handle, align 8
  %hp = alloca ptr, align 8
  %c = alloca %struct.reaching, align 8
  store ptr %weights, ptr %weights.addr, align 8, !tbaa !5
  store i64 %n, ptr %n.addr, align 8, !tbaa !12
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %local) #11
  %0 = load i64, ptr %xh, align 8, !tbaa !5
  store i64 %0, ptr %local, align 8, !tbaa !5
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %hp) #11
  store ptr %local, ptr %hp, align 8, !tbaa !5
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %c) #11
  store ptr %weights.addr, ptr %c, align 8, !tbaa !24
  %h = getelementptr inbounds %struct.reaching, ptr %c, i64 0, i32 1
  store ptr %hp, ptr %h, align 8, !tbaa !26
  %n2 = getelementptr inbounds %struct.reaching, ptr %c, i64 0, i32 2
  store ptr %n.addr, ptr %n2, align 8, !tbaa !27
  %call = call fastcc double @through(ptr noundef nonnull %c)
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %c) #11
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %hp) #11
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %local) #11
  ret double %call
}

; Function Attrs: mustprogress nocallback nofree nounwind willreturn memory(argmem: readwrite)
declare void @llvm.memcpy.p0.p0.i64(ptr noalias nocapture writeonly, ptr noalias nocapture readonly, i64, i1 immarg) #6

; Function Attrs: nofree noinline nosync nounwind memory(read, inaccessiblemem: none) uwtable
define internal fastcc double @through(ptr nocapture noundef readonly %c) unnamed_addr #4 {
entry:
  %0 = load ptr, ptr %c, align 8, !tbaa !24
  %1 = load ptr, ptr %0, align 8, !tbaa !5
  %h = getelementptr inbounds %struct.reaching, ptr %c, i64 0, i32 1
  %2 = load ptr, ptr %h, align 8, !tbaa !26
  %3 = load ptr, ptr %2, align 8, !tbaa !5
  %4 = load ptr, ptr %3, align 8, !tbaa !28
  %n1 = getelementptr inbounds %struct.reaching, ptr %c, i64 0, i32 2
  %5 = load ptr, ptr %n1, align 8, !tbaa !27
  %6 = load i64, ptr %5, align 8, !tbaa !12
  %cmp13 = icmp sgt i64 %6, 0
  br i1 %cmp13, label %for.body, label %for.cond.cleanup

for.cond.cleanup:                                 ; preds = %for.body, %entry
  %s.0.lcssa = phi double [ 0.000000e+00, %entry ], [ %9, %for.body ]
  ret double %s.0.lcssa

for.body:                                         ; preds = %entry, %for.body
  %i.015 = phi i64 [ %inc, %for.body ], [ 0, %entry ]
  %s.014 = phi double [ %9, %for.body ], [ 0.000000e+00, %entry ]
  %arrayidx = getelementptr inbounds double, ptr %1, i64 %i.015
  %7 = load double, ptr %arrayidx, align 8, !tbaa !19
  %arrayidx2 = getelementptr inbounds double, ptr %4, i64 %i.015
  %8 = load double, ptr %arrayidx2, align 8, !tbaa !19
  %mul = fmul double %7, %8
  %9 = tail call double @llvm.fmuladd.f64(double %mul, double %8, double %s.014)
  %inc = add nuw nsw i64 %i.015, 1
  %exitcond.not = icmp eq i64 %inc, %6
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body, !llvm.loop !30
}

; Function Attrs: nounwind uwtable
define dso_local i32 @main() local_unnamed_addr #7 {
entry:
  %x = alloca [3 x double], align 16
  %dx = alloca [3 x double], align 16
  %w = alloca [3 x double], align 16
  %xv = alloca %struct.view, align 8
  %dxv = alloca %struct.view, align 8
  %xh = alloca %struct.handle, align 8
  %dxh = alloca %struct.handle, align 8
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %x) #11
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %x, ptr noundef nonnull align 16 dereferenceable(24) @__const.main.x, i64 24, i1 false)
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %dx) #11
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %dx, i8 0, i64 24, i1 false)
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %w) #11
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %w, ptr noundef nonnull align 16 dereferenceable(24) @__const.main.w, i64 24, i1 false)
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %xv) #11
  store ptr %x, ptr %xv, align 8, !tbaa !18
  %n = getelementptr inbounds %struct.view, ptr %xv, i64 0, i32 1
  store i64 3, ptr %n, align 8, !tbaa !9
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %dxv) #11
  store ptr %dx, ptr %dxv, align 8, !tbaa !18
  %n3 = getelementptr inbounds %struct.view, ptr %dxv, i64 0, i32 1
  store i64 3, ptr %n3, align 8, !tbaa !9
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %xh) #11
  store ptr %x, ptr %xh, align 8, !tbaa !28
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %dxh) #11
  store ptr %dx, ptr %dxh, align 8, !tbaa !28
  %call = call double (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @once, metadata !"enzyme_dup", ptr noundef nonnull %xv, ptr noundef nonnull %dxv, metadata !"enzyme_const", ptr noundef nonnull %w) #11
  %0 = load double, ptr %dx, align 16, !tbaa !19
  %cmp = fcmp une double %0, 1.000000e+00
  %arrayidx8 = getelementptr inbounds [3 x double], ptr %dx, i64 0, i64 1
  %1 = load double, ptr %arrayidx8, align 8
  %cmp9 = fcmp une double %1, 1.000000e+00
  %or.cond = select i1 %cmp, i1 true, i1 %cmp9
  %arrayidx11 = getelementptr inbounds [3 x double], ptr %dx, i64 0, i64 2
  %2 = load double, ptr %arrayidx11, align 16
  %cmp12 = fcmp une double %2, 1.200000e+01
  %or.cond79 = select i1 %or.cond, i1 true, i1 %cmp12
  br i1 %or.cond79, label %cleanup, label %if.end

if.end:                                           ; preds = %entry
  %3 = load double, ptr %w, align 16, !tbaa !19
  %cmp14 = fcmp une double %3, 5.000000e-01
  %arrayidx16 = getelementptr inbounds [3 x double], ptr %w, i64 0, i64 1
  %4 = load double, ptr %arrayidx16, align 8
  %cmp17 = fcmp une double %4, 2.500000e-01
  %or.cond80 = select i1 %cmp14, i1 true, i1 %cmp17
  %arrayidx19 = getelementptr inbounds [3 x double], ptr %w, i64 0, i64 2
  %5 = load double, ptr %arrayidx19, align 16
  %cmp20 = fcmp une double %5, 2.000000e+00
  %or.cond81 = select i1 %or.cond80, i1 true, i1 %cmp20
  br i1 %or.cond81, label %cleanup, label %if.end22

if.end22:                                         ; preds = %if.end
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %dx, i8 0, i64 24, i1 false)
  %call27 = call double (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @twice, metadata !"enzyme_dup", ptr noundef nonnull %xv, ptr noundef nonnull %dxv, metadata !"enzyme_const", ptr noundef nonnull %w) #11
  %6 = load double, ptr %dx, align 16, !tbaa !19
  %cmp29 = fcmp une double %6, 1.000000e+00
  %7 = load double, ptr %arrayidx8, align 8
  %cmp32 = fcmp une double %7, 1.000000e+00
  %or.cond82 = select i1 %cmp29, i1 true, i1 %cmp32
  %8 = load double, ptr %arrayidx11, align 16
  %cmp35 = fcmp une double %8, 1.200000e+01
  %or.cond83 = select i1 %or.cond82, i1 true, i1 %cmp35
  br i1 %or.cond83, label %cleanup, label %if.end37

if.end37:                                         ; preds = %if.end22
  %9 = load double, ptr %w, align 16, !tbaa !19
  %cmp39 = fcmp une double %9, 5.000000e-01
  %10 = load double, ptr %arrayidx16, align 8
  %cmp42 = fcmp une double %10, 2.500000e-01
  %or.cond84 = select i1 %cmp39, i1 true, i1 %cmp42
  %11 = load double, ptr %arrayidx19, align 16
  %cmp45 = fcmp une double %11, 2.000000e+00
  %or.cond85 = select i1 %or.cond84, i1 true, i1 %cmp45
  br i1 %or.cond85, label %cleanup, label %if.end47

if.end47:                                         ; preds = %if.end37
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %dx, i8 0, i64 24, i1 false)
  %call52 = call double (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @held, metadata !"enzyme_dup", ptr noundef nonnull %xh, ptr noundef nonnull %dxh, metadata !"enzyme_const", ptr noundef nonnull %w, metadata !"enzyme_const", i64 noundef 3) #11
  %12 = load double, ptr %dx, align 16, !tbaa !19
  %cmp54 = fcmp une double %12, 1.000000e+00
  %13 = load double, ptr %arrayidx8, align 8
  %cmp57 = fcmp une double %13, 1.000000e+00
  %or.cond86 = select i1 %cmp54, i1 true, i1 %cmp57
  %14 = load double, ptr %arrayidx11, align 16
  %cmp60 = fcmp une double %14, 1.200000e+01
  %or.cond87 = select i1 %or.cond86, i1 true, i1 %cmp60
  br i1 %or.cond87, label %cleanup, label %if.end62

if.end62:                                         ; preds = %if.end47
  %15 = load double, ptr %w, align 16, !tbaa !19
  %cmp64 = fcmp une double %15, 5.000000e-01
  %16 = load double, ptr %arrayidx16, align 8
  %cmp67 = fcmp une double %16, 2.500000e-01
  %or.cond88 = select i1 %cmp64, i1 true, i1 %cmp67
  %17 = load double, ptr %arrayidx19, align 16
  %cmp70 = fcmp une double %17, 2.000000e+00
  %or.cond89 = select i1 %or.cond88, i1 true, i1 %cmp70
  %. = select i1 %or.cond89, i32 6, i32 0
  br label %cleanup

cleanup:                                          ; preds = %if.end62, %if.end47, %if.end37, %if.end22, %if.end, %entry
  %retval.0 = phi i32 [ 1, %entry ], [ 2, %if.end ], [ 3, %if.end22 ], [ 4, %if.end37 ], [ 5, %if.end47 ], [ %., %if.end62 ]
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %dxh) #11
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %xh) #11
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %dxv) #11
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %xv) #11
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %w) #11
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %dx) #11
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %x) #11
  ret i32 %retval.0
}

; Function Attrs: mustprogress nocallback nofree nounwind willreturn memory(argmem: write)
declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg) #8

declare double @__enzyme_autodiff(ptr noundef, ...) local_unnamed_addr #9

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare double @llvm.fmuladd.f64(double, double, double) #10

attributes #0 = { nofree nosync nounwind memory(read, argmem: readwrite, inaccessiblemem: none) uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #1 = { mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
attributes #2 = { mustprogress nofree noinline nosync nounwind willreturn memory(argmem: readwrite) uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #3 = { mustprogress nofree noinline norecurse nosync nounwind willreturn memory(argmem: read) uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #4 = { nofree noinline nosync nounwind memory(read, inaccessiblemem: none) uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #5 = { nofree nosync nounwind memory(read, inaccessiblemem: none) uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #6 = { mustprogress nocallback nofree nounwind willreturn memory(argmem: readwrite) }
attributes #7 = { nounwind uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #8 = { mustprogress nocallback nofree nounwind willreturn memory(argmem: write) }
attributes #9 = { "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #10 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #11 = { nounwind }

!llvm.module.flags = !{!0, !1, !2, !3}

!0 = !{i32 1, !"wchar_size", i32 4}
!1 = !{i32 8, !"PIC Level", i32 2}
!2 = !{i32 7, !"PIE Level", i32 2}
!3 = !{i32 7, !"uwtable", i32 2}
!5 = !{!6, !6, i64 0}
!6 = !{!"any pointer", !7, i64 0}
!7 = !{!"omnipotent char", !8, i64 0}
!8 = !{!"Simple C/C++ TBAA"}
!9 = !{!10, !11, i64 8}
!10 = !{!"view", !6, i64 0, !11, i64 8}
!11 = !{!"long", !7, i64 0}
!12 = !{!11, !11, i64 0}
!13 = !{!14, !6, i64 0}
!14 = !{!"closure", !6, i64 0, !6, i64 8, !6, i64 16}
!15 = !{!14, !6, i64 8}
!16 = !{!14, !6, i64 16}
!17 = !{i64 0, i64 8, !5, i64 8, i64 8, !12}
!18 = !{!10, !6, i64 0}
!19 = !{!20, !20, i64 0}
!20 = !{!"double", !7, i64 0}
!21 = distinct !{!21, !22, !23}
!22 = !{!"llvm.loop.mustprogress"}
!23 = !{!"llvm.loop.unroll.disable"}
!24 = !{!25, !6, i64 0}
!25 = !{!"reaching", !6, i64 0, !6, i64 8, !6, i64 16}
!26 = !{!25, !6, i64 8}
!27 = !{!25, !6, i64 16}
!28 = !{!29, !6, i64 0}
!29 = !{!"handle", !6, i64 0}
!30 = distinct !{!30, !22, !23}
!31 = !{!32, !32, i64 0}
!32 = !{!"int", !7, i64 0}
