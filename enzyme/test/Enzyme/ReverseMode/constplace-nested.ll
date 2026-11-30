; RUN: if [ %llvmver -ge 16 ]; then %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S %s -o %t && %FileCheck %s < %t && %lli %t; fi
;
; Two more shapes of a constant pointer kept beside active pointers.
;
; @nested keeps the enzyme_const weights in a struct with their length, and
; passes that struct by reference in a closure, which @total copies into a
; second closure in each iteration: the pointer to the weights is reached
; through three loads in @term. The struct holds only that pointer and an
; integer, so a pointer to it is constant data as well.
;
; @onheap keeps the weights in a struct it allocates with malloc, beside the
; pointer to the active x.
;
; main returns an odd number for a wrong gradient and an even one for changed
; weights.

; CHECK: define internal {{.*}} @diffenested.constplaces(
; CHECK: define internal {{.*}} @diffeonheap.constplaces(
;
; extern int enzyme_dup, enzyme_const;
; double __enzyme_autodiff(void *, ...);
; void *malloc(unsigned long);
; void free(void *);
;
; struct view { const double *data; long n; };
; struct outer { struct view *weights; double **x; };
; struct inner { struct view *weights; double **x; long *i; };
;
; __attribute__((noinline)) static double term(struct inner *c) {
;   long i = *c->i;
;   double xi = (*c->x)[i];
;   return c->weights->data[i % c->weights->n] * xi * xi;
; }
;
; __attribute__((noinline)) static double total(struct outer *c, long n) {
;   double s = 0;
;   for (long i = 0; i < n; i++) {
;     struct inner in = {c->weights, c->x, &i};
;     s += term(&in);
;   }
;   return s;
; }
;
; double nested(double *x, const double *w, long nw, long n) {
;   struct view weights = {w, nw};
;   struct outer c = {&weights, &x};
;   return total(&c, n);
; }
;
; struct context { const double *w; double *x; long n; };
;
; __attribute__((noinline)) static double evaluate(struct context *c) {
;   double s = 0;
;   for (long i = 0; i < c->n; i++) s += c->w[i] * c->x[i] * c->x[i];
;   return s;
; }
;
; double onheap(double *x, const double *w, long n) {
;   struct context *c = (struct context *)malloc(sizeof(struct context));
;   c->w = w;
;   c->x = x;
;   c->n = n;
;   double r = evaluate(c);
;   free(c);
;   return r;
; }
;
; int main(void) {
;   double x[3] = {1.0, 2.0, 3.0}, dx[3] = {0, 0, 0};
;   double w[2] = {0.5, 0.25};
;   __enzyme_autodiff((void *)nested, enzyme_dup, x, dx, enzyme_const, w, enzyme_const, 2L, enzyme_const, 3L);
;   if (dx[0] != 1.0 || dx[1] != 1.0 || dx[2] != 3.0) return 1;
;   if (w[0] != 0.5 || w[1] != 0.25) return 2;
;   double v[3] = {0.5, 0.25, 2.0};
;   dx[0] = dx[1] = dx[2] = 0;
;   __enzyme_autodiff((void *)onheap, enzyme_dup, x, dx, enzyme_const, v, enzyme_const, 3L);
;   if (dx[0] != 1.0 || dx[1] != 1.0 || dx[2] != 12.0) return 3;
;   if (v[0] != 0.5 || v[1] != 0.25 || v[2] != 2.0) return 4;
;   return 0;
; }

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

%struct.view = type { ptr, i64 }
%struct.outer = type { ptr, ptr }
%struct.inner = type { ptr, ptr, ptr }
%struct.context = type { ptr, ptr, i64 }

@__const.main.x = private unnamed_addr constant [3 x double] [double 1.000000e+00, double 2.000000e+00, double 3.000000e+00], align 16
@__const.main.w = private unnamed_addr constant [2 x double] [double 5.000000e-01, double 2.500000e-01], align 16
@__const.main.v = private unnamed_addr constant [3 x double] [double 5.000000e-01, double 2.500000e-01, double 2.000000e+00], align 16

; Function Attrs: nofree nosync nounwind memory(read, inaccessiblemem: none) uwtable
define dso_local double @nested(ptr noundef %x, ptr noundef %w, i64 noundef %nw, i64 noundef %n) #0 {
entry:
  %x.addr = alloca ptr, align 8
  %weights = alloca %struct.view, align 8
  %c = alloca %struct.outer, align 8
  store ptr %x, ptr %x.addr, align 8, !tbaa !5
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %weights) #12
  store ptr %w, ptr %weights, align 8, !tbaa !9
  %n1 = getelementptr inbounds %struct.view, ptr %weights, i64 0, i32 1
  store i64 %nw, ptr %n1, align 8, !tbaa !12
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %c) #12
  store ptr %weights, ptr %c, align 8, !tbaa !13
  %x3 = getelementptr inbounds %struct.outer, ptr %c, i64 0, i32 1
  store ptr %x.addr, ptr %x3, align 8, !tbaa !15
  %call = call fastcc double @total(ptr noundef nonnull %c, i64 noundef %n)
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %c) #12
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %weights) #12
  ret double %call
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.start.p0(i64 immarg, ptr nocapture) #1

; Function Attrs: nofree noinline nosync nounwind memory(read, inaccessiblemem: none) uwtable
define internal fastcc double @total(ptr nocapture noundef readonly %c, i64 noundef %n) unnamed_addr #2 {
entry:
  %i = alloca i64, align 8
  %in = alloca %struct.inner, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %i) #12
  store i64 0, ptr %i, align 8, !tbaa !16
  %cmp6 = icmp sgt i64 %n, 0
  br i1 %cmp6, label %for.body.lr.ph, label %for.cond.cleanup

for.body.lr.ph:                                   ; preds = %entry
  %0 = load ptr, ptr %c, align 8, !tbaa !13
  %x = getelementptr inbounds %struct.inner, ptr %in, i64 0, i32 1
  %x2 = getelementptr inbounds %struct.outer, ptr %c, i64 0, i32 1
  %1 = load ptr, ptr %x2, align 8, !tbaa !15
  %i3 = getelementptr inbounds %struct.inner, ptr %in, i64 0, i32 2
  br label %for.body

for.cond.cleanup:                                 ; preds = %for.body, %entry
  %s.0.lcssa = phi double [ 0.000000e+00, %entry ], [ %add, %for.body ]
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %i) #12
  ret double %s.0.lcssa

for.body:                                         ; preds = %for.body.lr.ph, %for.body
  %s.08 = phi double [ 0.000000e+00, %for.body.lr.ph ], [ %add, %for.body ]
  %storemerge7 = phi i64 [ 0, %for.body.lr.ph ], [ %inc, %for.body ]
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %in) #12
  store ptr %0, ptr %in, align 8, !tbaa !17
  store ptr %1, ptr %x, align 8, !tbaa !19
  store ptr %i, ptr %i3, align 8, !tbaa !20
  %call = call fastcc double @term(ptr noundef nonnull %in)
  %add = fadd double %s.08, %call
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %in) #12
  %inc = add nuw nsw i64 %storemerge7, 1
  store i64 %inc, ptr %i, align 8, !tbaa !16
  %exitcond.not = icmp eq i64 %inc, %n
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body, !llvm.loop !21
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.end.p0(i64 immarg, ptr nocapture) #1

; Function Attrs: nounwind memory(readwrite, argmem: read) uwtable
define dso_local double @onheap(ptr noundef %x, ptr noundef %w, i64 noundef %n) #3 {
entry:
  %call = tail call dereferenceable_or_null(24) ptr @malloc(i64 noundef 24) #13
  store ptr %w, ptr %call, align 8, !tbaa !24
  %x2 = getelementptr inbounds %struct.context, ptr %call, i64 0, i32 1
  store ptr %x, ptr %x2, align 8, !tbaa !26
  %n3 = getelementptr inbounds %struct.context, ptr %call, i64 0, i32 2
  store i64 %n, ptr %n3, align 8, !tbaa !27
  %call4 = tail call fastcc double @evaluate(ptr noundef nonnull %call)
  tail call void @free(ptr noundef %call)
  ret double %call4
}

; Function Attrs: mustprogress nofree nounwind willreturn allockind("alloc,uninitialized") allocsize(0) memory(inaccessiblemem: readwrite)
declare noalias noundef ptr @malloc(i64 noundef) local_unnamed_addr #4

; Function Attrs: nofree noinline nosync nounwind memory(read, inaccessiblemem: none) uwtable
define internal fastcc double @evaluate(ptr nocapture noundef readonly %c) unnamed_addr #2 {
entry:
  %n = getelementptr inbounds %struct.context, ptr %c, i64 0, i32 2
  %0 = load i64, ptr %n, align 8, !tbaa !27
  %cmp13 = icmp sgt i64 %0, 0
  br i1 %cmp13, label %for.body.lr.ph, label %for.cond.cleanup

for.body.lr.ph:                                   ; preds = %entry
  %1 = load ptr, ptr %c, align 8, !tbaa !24
  %x = getelementptr inbounds %struct.context, ptr %c, i64 0, i32 1
  %2 = load ptr, ptr %x, align 8, !tbaa !26
  br label %for.body

for.cond.cleanup:                                 ; preds = %for.body, %entry
  %s.0.lcssa = phi double [ 0.000000e+00, %entry ], [ %5, %for.body ]
  ret double %s.0.lcssa

for.body:                                         ; preds = %for.body.lr.ph, %for.body
  %i.015 = phi i64 [ 0, %for.body.lr.ph ], [ %inc, %for.body ]
  %s.014 = phi double [ 0.000000e+00, %for.body.lr.ph ], [ %5, %for.body ]
  %arrayidx = getelementptr inbounds double, ptr %1, i64 %i.015
  %3 = load double, ptr %arrayidx, align 8, !tbaa !28
  %arrayidx1 = getelementptr inbounds double, ptr %2, i64 %i.015
  %4 = load double, ptr %arrayidx1, align 8, !tbaa !28
  %mul = fmul double %3, %4
  %5 = tail call double @llvm.fmuladd.f64(double %mul, double %4, double %s.014)
  %inc = add nuw nsw i64 %i.015, 1
  %exitcond.not = icmp eq i64 %inc, %0
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body, !llvm.loop !30
}

; Function Attrs: mustprogress nounwind willreturn allockind("free") memory(argmem: readwrite, inaccessiblemem: readwrite)
declare void @free(ptr allocptr nocapture noundef) local_unnamed_addr #5

; Function Attrs: nounwind uwtable
define dso_local i32 @main() local_unnamed_addr #6 {
entry:
  %x = alloca [3 x double], align 16
  %dx = alloca [3 x double], align 16
  %w = alloca [2 x double], align 16
  %v = alloca [3 x double], align 16
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %x) #12
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %x, ptr noundef nonnull align 16 dereferenceable(24) @__const.main.x, i64 24, i1 false)
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %dx) #12
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %dx, i8 0, i64 24, i1 false)
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %w) #12
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(16) %w, ptr noundef nonnull align 16 dereferenceable(16) @__const.main.w, i64 16, i1 false)
  %call = call double (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @nested, metadata !"enzyme_dup", ptr noundef nonnull %x, ptr noundef nonnull %dx, metadata !"enzyme_const", ptr noundef nonnull %w, metadata !"enzyme_const", i64 noundef 2, metadata !"enzyme_const", i64 noundef 3) #12
  %0 = load double, ptr %dx, align 16, !tbaa !28
  %cmp = fcmp une double %0, 1.000000e+00
  %arrayidx3 = getelementptr inbounds [3 x double], ptr %dx, i64 0, i64 1
  %1 = load double, ptr %arrayidx3, align 8
  %cmp4 = fcmp une double %1, 1.000000e+00
  %or.cond = select i1 %cmp, i1 true, i1 %cmp4
  %arrayidx6 = getelementptr inbounds [3 x double], ptr %dx, i64 0, i64 2
  %2 = load double, ptr %arrayidx6, align 16
  %cmp7 = fcmp une double %2, 3.000000e+00
  %or.cond45 = select i1 %or.cond, i1 true, i1 %cmp7
  br i1 %or.cond45, label %cleanup42, label %if.end

if.end:                                           ; preds = %entry
  %3 = load double, ptr %w, align 16, !tbaa !28
  %cmp9 = fcmp une double %3, 5.000000e-01
  %arrayidx11 = getelementptr inbounds [2 x double], ptr %w, i64 0, i64 1
  %4 = load double, ptr %arrayidx11, align 8
  %cmp12 = fcmp une double %4, 2.500000e-01
  %or.cond46 = select i1 %cmp9, i1 true, i1 %cmp12
  br i1 %or.cond46, label %cleanup42, label %if.end14

if.end14:                                         ; preds = %if.end
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %v) #12
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %v, ptr noundef nonnull align 16 dereferenceable(24) @__const.main.v, i64 24, i1 false)
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %dx, i8 0, i64 24, i1 false)
  %call21 = call double (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @onheap, metadata !"enzyme_dup", ptr noundef nonnull %x, ptr noundef nonnull %dx, metadata !"enzyme_const", ptr noundef nonnull %v, metadata !"enzyme_const", i64 noundef 3) #12
  %5 = load double, ptr %dx, align 16, !tbaa !28
  %cmp23 = fcmp une double %5, 1.000000e+00
  %6 = load double, ptr %arrayidx3, align 8
  %cmp26 = fcmp une double %6, 1.000000e+00
  %or.cond47 = select i1 %cmp23, i1 true, i1 %cmp26
  %7 = load double, ptr %arrayidx6, align 16
  %cmp29 = fcmp une double %7, 1.200000e+01
  %or.cond48 = select i1 %or.cond47, i1 true, i1 %cmp29
  br i1 %or.cond48, label %cleanup, label %if.end31

if.end31:                                         ; preds = %if.end14
  %8 = load double, ptr %v, align 16, !tbaa !28
  %cmp33 = fcmp une double %8, 5.000000e-01
  %arrayidx35 = getelementptr inbounds [3 x double], ptr %v, i64 0, i64 1
  %9 = load double, ptr %arrayidx35, align 8
  %cmp36 = fcmp une double %9, 2.500000e-01
  %or.cond49 = select i1 %cmp33, i1 true, i1 %cmp36
  %arrayidx38 = getelementptr inbounds [3 x double], ptr %v, i64 0, i64 2
  %10 = load double, ptr %arrayidx38, align 16
  %cmp39 = fcmp une double %10, 2.000000e+00
  %or.cond50 = select i1 %or.cond49, i1 true, i1 %cmp39
  %. = select i1 %or.cond50, i32 4, i32 0
  br label %cleanup

cleanup:                                          ; preds = %if.end31, %if.end14
  %retval.0 = phi i32 [ 3, %if.end14 ], [ %., %if.end31 ]
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %v) #12
  br label %cleanup42

cleanup42:                                        ; preds = %if.end, %entry, %cleanup
  %retval.1 = phi i32 [ %retval.0, %cleanup ], [ 1, %entry ], [ 2, %if.end ]
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %w) #12
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %dx) #12
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %x) #12
  ret i32 %retval.1
}

; Function Attrs: mustprogress nocallback nofree nounwind willreturn memory(argmem: readwrite)
declare void @llvm.memcpy.p0.p0.i64(ptr noalias nocapture writeonly, ptr noalias nocapture readonly, i64, i1 immarg) #7

; Function Attrs: mustprogress nocallback nofree nounwind willreturn memory(argmem: write)
declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg) #8

declare double @__enzyme_autodiff(ptr noundef, ...) local_unnamed_addr #9

; Function Attrs: mustprogress nofree noinline norecurse nosync nounwind willreturn memory(read, inaccessiblemem: none) uwtable
define internal fastcc double @term(ptr nocapture noundef readonly %c) unnamed_addr #10 {
entry:
  %i1 = getelementptr inbounds %struct.inner, ptr %c, i64 0, i32 2
  %0 = load ptr, ptr %i1, align 8, !tbaa !20
  %1 = load i64, ptr %0, align 8, !tbaa !16
  %x = getelementptr inbounds %struct.inner, ptr %c, i64 0, i32 1
  %2 = load ptr, ptr %x, align 8, !tbaa !19
  %3 = load ptr, ptr %2, align 8, !tbaa !5
  %arrayidx = getelementptr inbounds double, ptr %3, i64 %1
  %4 = load double, ptr %arrayidx, align 8, !tbaa !28
  %5 = load ptr, ptr %c, align 8, !tbaa !17
  %6 = load ptr, ptr %5, align 8, !tbaa !9
  %n = getelementptr inbounds %struct.view, ptr %5, i64 0, i32 1
  %7 = load i64, ptr %n, align 8, !tbaa !12
  %rem = srem i64 %1, %7
  %arrayidx3 = getelementptr inbounds double, ptr %6, i64 %rem
  %8 = load double, ptr %arrayidx3, align 8, !tbaa !28
  %mul = fmul double %4, %8
  %mul4 = fmul double %4, %mul
  ret double %mul4
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare double @llvm.fmuladd.f64(double, double, double) #11

attributes #0 = { nofree nosync nounwind memory(read, inaccessiblemem: none) uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #1 = { mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
attributes #2 = { nofree noinline nosync nounwind memory(read, inaccessiblemem: none) uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #3 = { nounwind memory(readwrite, argmem: read) uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #4 = { mustprogress nofree nounwind willreturn allockind("alloc,uninitialized") allocsize(0) memory(inaccessiblemem: readwrite) "alloc-family"="malloc" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #5 = { mustprogress nounwind willreturn allockind("free") memory(argmem: readwrite, inaccessiblemem: readwrite) "alloc-family"="malloc" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #6 = { nounwind uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #7 = { mustprogress nocallback nofree nounwind willreturn memory(argmem: readwrite) }
attributes #8 = { mustprogress nocallback nofree nounwind willreturn memory(argmem: write) }
attributes #9 = { "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #10 = { mustprogress nofree noinline norecurse nosync nounwind willreturn memory(read, inaccessiblemem: none) uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #11 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #12 = { nounwind }
attributes #13 = { allocsize(0) }

!llvm.module.flags = !{!0, !1, !2, !3}

!0 = !{i32 1, !"wchar_size", i32 4}
!1 = !{i32 8, !"PIC Level", i32 2}
!2 = !{i32 7, !"PIE Level", i32 2}
!3 = !{i32 7, !"uwtable", i32 2}
!5 = !{!6, !6, i64 0}
!6 = !{!"any pointer", !7, i64 0}
!7 = !{!"omnipotent char", !8, i64 0}
!8 = !{!"Simple C/C++ TBAA"}
!9 = !{!10, !6, i64 0}
!10 = !{!"view", !6, i64 0, !11, i64 8}
!11 = !{!"long", !7, i64 0}
!12 = !{!10, !11, i64 8}
!13 = !{!14, !6, i64 0}
!14 = !{!"outer", !6, i64 0, !6, i64 8}
!15 = !{!14, !6, i64 8}
!16 = !{!11, !11, i64 0}
!17 = !{!18, !6, i64 0}
!18 = !{!"inner", !6, i64 0, !6, i64 8, !6, i64 16}
!19 = !{!18, !6, i64 8}
!20 = !{!18, !6, i64 16}
!21 = distinct !{!21, !22, !23}
!22 = !{!"llvm.loop.mustprogress"}
!23 = !{!"llvm.loop.unroll.disable"}
!24 = !{!25, !6, i64 0}
!25 = !{!"context", !6, i64 0, !6, i64 8, !11, i64 16}
!26 = !{!25, !6, i64 8}
!27 = !{!25, !11, i64 16}
!28 = !{!29, !29, i64 0}
!29 = !{!"double", !7, i64 0}
!30 = distinct !{!30, !22, !23}
!31 = !{!32, !32, i64 0}
!32 = !{!"int", !7, i64 0}
