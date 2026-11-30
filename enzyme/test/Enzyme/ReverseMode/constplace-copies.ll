; RUN: if [ %llvmver -ge 16 ]; then %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S %s -o %t && %FileCheck %s < %t && %lli %t; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-constant-places=0 -enzyme-mixed-activity-error=0 -passes="enzyme" -S %s -o %t.old 2> /dev/null && not %lli %t.old; fi
;
; Slots that are copied, and slots filled again at each level of a recursion.
;
; @strided copies the struct that holds the enzyme_const weights into a slot
; of its own with a memcpy and reads the weights from the copy. A slot that is
; copied holds constant data only if the copy does, and the copy is read
; through loads of its own.
;
; @descend passes on a new closure at each level, filled with the pointers
; loaded from the closure it received. One allocation stands for the closure
; of every level.
;
; main returns an odd number for a wrong gradient and an even one for changed
; weights. The second RUN line is the control: without the proof, and with
; the earlier warning, the weights change.

; CHECK: define internal {{.*}} @diffecopied.constplaces(
; CHECK: define internal {{.*}} @differecursive.constplaces(
;
; extern int enzyme_dup, enzyme_const;
; double __enzyme_autodiff(void *, ...);
;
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
; struct wide { const double *data; long n; long stride; long offset; };
; struct outer { struct wide *w; double **x; };
;
; __attribute__((noinline)) static double strided(struct outer *c) {
;   struct wide local = *c->w;
;   double s = 0;
;   for (long i = 0; i < local.n; i++) {
;     double xi = (*c->x)[i];
;     s += local.data[local.offset + i * local.stride] * xi * xi;
;   }
;   return s;
; }
;
; double copied(double *x, const double *weights, long n) {
;   struct wide w = {weights, n, 1, 0};
;   struct outer c = {&w, &x};
;   return strided(&c);
; }
;
; __attribute__((noinline)) static double descend(struct closure *c, long depth) {
;   if (depth == 0) return body(c);
;   struct closure next = {c->weights, c->x, c->n};
;   return descend(&next, depth - 1);
; }
;
; double recursive(double *x, const double *weights, long n) {
;   struct closure c = {&weights, &x, &n};
;   return descend(&c, 3);
; }
;
; int main(void) {
;   double x[3] = {1.0, 2.0, 3.0}, dx[3] = {0, 0, 0};
;   double w[3] = {0.5, 0.25, 2.0};
;   __enzyme_autodiff((void *)copied, enzyme_dup, x, dx, enzyme_const, w, enzyme_const, 3L);
;   if (dx[0] != 1.0 || dx[1] != 1.0 || dx[2] != 12.0) return 1;
;   if (w[0] != 0.5 || w[1] != 0.25 || w[2] != 2.0) return 2;
;   dx[0] = dx[1] = dx[2] = 0;
;   __enzyme_autodiff((void *)recursive, enzyme_dup, x, dx, enzyme_const, w, enzyme_const, 3L);
;   if (dx[0] != 1.0 || dx[1] != 1.0 || dx[2] != 12.0) return 3;
;   if (w[0] != 0.5 || w[1] != 0.25 || w[2] != 2.0) return 4;
;   return 0;
; }

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

%struct.wide = type { ptr, i64, i64, i64 }
%struct.outer = type { ptr, ptr }
%struct.closure = type { ptr, ptr, ptr }

@__const.main.x = private unnamed_addr constant [3 x double] [double 1.000000e+00, double 2.000000e+00, double 3.000000e+00], align 16
@__const.main.w = private unnamed_addr constant [3 x double] [double 5.000000e-01, double 2.500000e-01, double 2.000000e+00], align 16

; Function Attrs: nofree nosync nounwind memory(read, inaccessiblemem: none) uwtable
define dso_local double @copied(ptr noundef %x, ptr noundef %weights, i64 noundef %n) #0 {
entry:
  %x.addr = alloca ptr, align 8
  %w = alloca %struct.wide, align 8
  %c = alloca %struct.outer, align 8
  store ptr %x, ptr %x.addr, align 8, !tbaa !5
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %w) #8
  store ptr %weights, ptr %w, align 8, !tbaa !9
  %n1 = getelementptr inbounds %struct.wide, ptr %w, i64 0, i32 1
  store i64 %n, ptr %n1, align 8, !tbaa !12
  %stride = getelementptr inbounds %struct.wide, ptr %w, i64 0, i32 2
  store i64 1, ptr %stride, align 8, !tbaa !13
  %offset = getelementptr inbounds %struct.wide, ptr %w, i64 0, i32 3
  store i64 0, ptr %offset, align 8, !tbaa !14
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %c) #8
  store ptr %w, ptr %c, align 8, !tbaa !15
  %x3 = getelementptr inbounds %struct.outer, ptr %c, i64 0, i32 1
  store ptr %x.addr, ptr %x3, align 8, !tbaa !17
  %call = call fastcc double @strided(ptr noundef nonnull %c)
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %c) #8
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %w) #8
  ret double %call
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.start.p0(i64 immarg, ptr nocapture) #1

; Function Attrs: nofree noinline nosync nounwind memory(read, inaccessiblemem: none) uwtable
define internal fastcc double @strided(ptr nocapture noundef readonly %c) unnamed_addr #2 {
entry:
  %0 = load ptr, ptr %c, align 8, !tbaa !15
  %local.sroa.0.0.copyload = load ptr, ptr %0, align 8, !tbaa.struct !18
  %local.sroa.4.0..sroa_idx = getelementptr inbounds i8, ptr %0, i64 8
  %local.sroa.4.0.copyload = load i64, ptr %local.sroa.4.0..sroa_idx, align 8, !tbaa.struct !20
  %local.sroa.5.0..sroa_idx = getelementptr inbounds i8, ptr %0, i64 16
  %local.sroa.5.0.copyload = load i64, ptr %local.sroa.5.0..sroa_idx, align 8, !tbaa.struct !21
  %local.sroa.6.0..sroa_idx = getelementptr inbounds i8, ptr %0, i64 24
  %local.sroa.6.0.copyload = load i64, ptr %local.sroa.6.0..sroa_idx, align 8, !tbaa.struct !22
  %cmp10 = icmp sgt i64 %local.sroa.4.0.copyload, 0
  br i1 %cmp10, label %for.body.lr.ph, label %for.cond.cleanup

for.body.lr.ph:                                   ; preds = %entry
  %x = getelementptr inbounds %struct.outer, ptr %c, i64 0, i32 1
  %1 = load ptr, ptr %x, align 8, !tbaa !17
  %2 = load ptr, ptr %1, align 8, !tbaa !5
  br label %for.body

for.cond.cleanup:                                 ; preds = %for.body, %entry
  %s.0.lcssa = phi double [ 0.000000e+00, %entry ], [ %5, %for.body ]
  ret double %s.0.lcssa

for.body:                                         ; preds = %for.body.lr.ph, %for.body
  %s.012 = phi double [ 0.000000e+00, %for.body.lr.ph ], [ %5, %for.body ]
  %i.011 = phi i64 [ 0, %for.body.lr.ph ], [ %inc, %for.body ]
  %arrayidx = getelementptr inbounds double, ptr %2, i64 %i.011
  %3 = load double, ptr %arrayidx, align 8, !tbaa !23
  %mul = mul nsw i64 %i.011, %local.sroa.5.0.copyload
  %add = add nsw i64 %mul, %local.sroa.6.0.copyload
  %arrayidx1 = getelementptr inbounds double, ptr %local.sroa.0.0.copyload, i64 %add
  %4 = load double, ptr %arrayidx1, align 8, !tbaa !23
  %mul2 = fmul double %3, %4
  %5 = tail call double @llvm.fmuladd.f64(double %mul2, double %3, double %s.012)
  %inc = add nuw nsw i64 %i.011, 1
  %exitcond.not = icmp eq i64 %inc, %local.sroa.4.0.copyload
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body, !llvm.loop !25
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.end.p0(i64 immarg, ptr nocapture) #1

; Function Attrs: nofree nosync nounwind memory(read, inaccessiblemem: none) uwtable
define dso_local double @recursive(ptr noundef %x, ptr noundef %weights, i64 noundef %n) #0 {
entry:
  %x.addr = alloca ptr, align 8
  %weights.addr = alloca ptr, align 8
  %n.addr = alloca i64, align 8
  %c = alloca %struct.closure, align 8
  store ptr %x, ptr %x.addr, align 8, !tbaa !5
  store ptr %weights, ptr %weights.addr, align 8, !tbaa !5
  store i64 %n, ptr %n.addr, align 8, !tbaa !19
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %c) #8
  store ptr %weights.addr, ptr %c, align 8, !tbaa !28
  %x2 = getelementptr inbounds %struct.closure, ptr %c, i64 0, i32 1
  store ptr %x.addr, ptr %x2, align 8, !tbaa !30
  %n3 = getelementptr inbounds %struct.closure, ptr %c, i64 0, i32 2
  store ptr %n.addr, ptr %n3, align 8, !tbaa !31
  %call = call fastcc double @descend(ptr noundef nonnull %c, i64 noundef 3)
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %c) #8
  ret double %call
}

; Function Attrs: nofree noinline nosync nounwind memory(read, inaccessiblemem: none) uwtable
define internal fastcc double @descend(ptr nocapture noundef readonly %c, i64 noundef %depth) unnamed_addr #2 {
entry:
  %next = alloca %struct.closure, align 8
  %cmp = icmp eq i64 %depth, 0
  br i1 %cmp, label %if.then, label %if.end

if.then:                                          ; preds = %entry
  %call = tail call fastcc double @body(ptr noundef %c)
  br label %return

if.end:                                           ; preds = %entry
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %next) #8
  %0 = load ptr, ptr %c, align 8, !tbaa !28
  store ptr %0, ptr %next, align 8, !tbaa !28
  %x = getelementptr inbounds %struct.closure, ptr %next, i64 0, i32 1
  %x2 = getelementptr inbounds %struct.closure, ptr %c, i64 0, i32 1
  %1 = load ptr, ptr %x2, align 8, !tbaa !30
  store ptr %1, ptr %x, align 8, !tbaa !30
  %n = getelementptr inbounds %struct.closure, ptr %next, i64 0, i32 2
  %n3 = getelementptr inbounds %struct.closure, ptr %c, i64 0, i32 2
  %2 = load ptr, ptr %n3, align 8, !tbaa !31
  store ptr %2, ptr %n, align 8, !tbaa !31
  %sub = add nsw i64 %depth, -1
  %call4 = call fastcc double @descend(ptr noundef nonnull %next, i64 noundef %sub)
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %next) #8
  br label %return

return:                                           ; preds = %if.end, %if.then
  %retval.0 = phi double [ %call, %if.then ], [ %call4, %if.end ]
  ret double %retval.0
}

; Function Attrs: nounwind uwtable
define dso_local i32 @main() local_unnamed_addr #3 {
entry:
  %x = alloca [3 x double], align 16
  %dx = alloca [3 x double], align 16
  %w = alloca [3 x double], align 16
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %x) #8
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %x, ptr noundef nonnull align 16 dereferenceable(24) @__const.main.x, i64 24, i1 false)
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %dx) #8
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %dx, i8 0, i64 24, i1 false)
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %w) #8
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %w, ptr noundef nonnull align 16 dereferenceable(24) @__const.main.w, i64 24, i1 false)
  %call = call double (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @copied, metadata !"enzyme_dup", ptr noundef nonnull %x, ptr noundef nonnull %dx, metadata !"enzyme_const", ptr noundef nonnull %w, metadata !"enzyme_const", i64 noundef 3) #8
  %0 = load double, ptr %dx, align 16, !tbaa !23
  %cmp = fcmp une double %0, 1.000000e+00
  %arrayidx3 = getelementptr inbounds [3 x double], ptr %dx, i64 0, i64 1
  %1 = load double, ptr %arrayidx3, align 8
  %cmp4 = fcmp une double %1, 1.000000e+00
  %or.cond = select i1 %cmp, i1 true, i1 %cmp4
  %arrayidx6 = getelementptr inbounds [3 x double], ptr %dx, i64 0, i64 2
  %2 = load double, ptr %arrayidx6, align 16
  %cmp7 = fcmp une double %2, 1.200000e+01
  %or.cond47 = select i1 %or.cond, i1 true, i1 %cmp7
  br i1 %or.cond47, label %cleanup, label %if.end

if.end:                                           ; preds = %entry
  %3 = load double, ptr %w, align 16, !tbaa !23
  %cmp9 = fcmp une double %3, 5.000000e-01
  %arrayidx11 = getelementptr inbounds [3 x double], ptr %w, i64 0, i64 1
  %4 = load double, ptr %arrayidx11, align 8
  %cmp12 = fcmp une double %4, 2.500000e-01
  %or.cond48 = select i1 %cmp9, i1 true, i1 %cmp12
  %arrayidx14 = getelementptr inbounds [3 x double], ptr %w, i64 0, i64 2
  %5 = load double, ptr %arrayidx14, align 16
  %cmp15 = fcmp une double %5, 2.000000e+00
  %or.cond49 = select i1 %or.cond48, i1 true, i1 %cmp15
  br i1 %or.cond49, label %cleanup, label %if.end17

if.end17:                                         ; preds = %if.end
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %dx, i8 0, i64 24, i1 false)
  %call24 = call double (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @recursive, metadata !"enzyme_dup", ptr noundef nonnull %x, ptr noundef nonnull %dx, metadata !"enzyme_const", ptr noundef nonnull %w, metadata !"enzyme_const", i64 noundef 3) #8
  %6 = load double, ptr %dx, align 16, !tbaa !23
  %cmp26 = fcmp une double %6, 1.000000e+00
  %7 = load double, ptr %arrayidx3, align 8
  %cmp29 = fcmp une double %7, 1.000000e+00
  %or.cond50 = select i1 %cmp26, i1 true, i1 %cmp29
  %8 = load double, ptr %arrayidx6, align 16
  %cmp32 = fcmp une double %8, 1.200000e+01
  %or.cond51 = select i1 %or.cond50, i1 true, i1 %cmp32
  br i1 %or.cond51, label %cleanup, label %if.end34

if.end34:                                         ; preds = %if.end17
  %9 = load double, ptr %w, align 16, !tbaa !23
  %cmp36 = fcmp une double %9, 5.000000e-01
  %10 = load double, ptr %arrayidx11, align 8
  %cmp39 = fcmp une double %10, 2.500000e-01
  %or.cond52 = select i1 %cmp36, i1 true, i1 %cmp39
  %11 = load double, ptr %arrayidx14, align 16
  %cmp42 = fcmp une double %11, 2.000000e+00
  %or.cond53 = select i1 %or.cond52, i1 true, i1 %cmp42
  %. = select i1 %or.cond53, i32 4, i32 0
  br label %cleanup

cleanup:                                          ; preds = %if.end34, %if.end17, %if.end, %entry
  %retval.0 = phi i32 [ 1, %entry ], [ 2, %if.end ], [ 3, %if.end17 ], [ %., %if.end34 ]
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %w) #8
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %dx) #8
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %x) #8
  ret i32 %retval.0
}

; Function Attrs: mustprogress nocallback nofree nounwind willreturn memory(argmem: readwrite)
declare void @llvm.memcpy.p0.p0.i64(ptr noalias nocapture writeonly, ptr noalias nocapture readonly, i64, i1 immarg) #4

; Function Attrs: mustprogress nocallback nofree nounwind willreturn memory(argmem: write)
declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg) #5

declare double @__enzyme_autodiff(ptr noundef, ...) local_unnamed_addr #6

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare double @llvm.fmuladd.f64(double, double, double) #7

; Function Attrs: nofree noinline nosync nounwind memory(read, inaccessiblemem: none) uwtable
define internal fastcc double @body(ptr nocapture noundef readonly %c) unnamed_addr #2 {
entry:
  %0 = load ptr, ptr %c, align 8, !tbaa !28
  %1 = load ptr, ptr %0, align 8, !tbaa !5
  %x1 = getelementptr inbounds %struct.closure, ptr %c, i64 0, i32 1
  %2 = load ptr, ptr %x1, align 8, !tbaa !30
  %3 = load ptr, ptr %2, align 8, !tbaa !5
  %n2 = getelementptr inbounds %struct.closure, ptr %c, i64 0, i32 2
  %4 = load ptr, ptr %n2, align 8, !tbaa !31
  %5 = load i64, ptr %4, align 8, !tbaa !19
  %cmp14 = icmp sgt i64 %5, 0
  br i1 %cmp14, label %for.body, label %for.cond.cleanup

for.cond.cleanup:                                 ; preds = %for.body, %entry
  %s.0.lcssa = phi double [ 0.000000e+00, %entry ], [ %8, %for.body ]
  ret double %s.0.lcssa

for.body:                                         ; preds = %entry, %for.body
  %i.016 = phi i64 [ %inc, %for.body ], [ 0, %entry ]
  %s.015 = phi double [ %8, %for.body ], [ 0.000000e+00, %entry ]
  %arrayidx = getelementptr inbounds double, ptr %1, i64 %i.016
  %6 = load double, ptr %arrayidx, align 8, !tbaa !23
  %arrayidx3 = getelementptr inbounds double, ptr %3, i64 %i.016
  %7 = load double, ptr %arrayidx3, align 8, !tbaa !23
  %mul = fmul double %6, %7
  %8 = tail call double @llvm.fmuladd.f64(double %mul, double %7, double %s.015)
  %inc = add nuw nsw i64 %i.016, 1
  %exitcond.not = icmp eq i64 %inc, %5
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body, !llvm.loop !34
}

attributes #0 = { nofree nosync nounwind memory(read, inaccessiblemem: none) uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #1 = { mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
attributes #2 = { nofree noinline nosync nounwind memory(read, inaccessiblemem: none) uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #3 = { nounwind uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #4 = { mustprogress nocallback nofree nounwind willreturn memory(argmem: readwrite) }
attributes #5 = { mustprogress nocallback nofree nounwind willreturn memory(argmem: write) }
attributes #6 = { "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #7 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #8 = { nounwind }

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
!10 = !{!"wide", !6, i64 0, !11, i64 8, !11, i64 16, !11, i64 24}
!11 = !{!"long", !7, i64 0}
!12 = !{!10, !11, i64 8}
!13 = !{!10, !11, i64 16}
!14 = !{!10, !11, i64 24}
!15 = !{!16, !6, i64 0}
!16 = !{!"outer", !6, i64 0, !6, i64 8}
!17 = !{!16, !6, i64 8}
!18 = !{i64 0, i64 8, !5, i64 8, i64 8, !19, i64 16, i64 8, !19, i64 24, i64 8, !19}
!19 = !{!11, !11, i64 0}
!20 = !{i64 0, i64 8, !19, i64 8, i64 8, !19, i64 16, i64 8, !19}
!21 = !{i64 0, i64 8, !19, i64 8, i64 8, !19}
!22 = !{i64 0, i64 8, !19}
!23 = !{!24, !24, i64 0}
!24 = !{!"double", !7, i64 0}
!25 = distinct !{!25, !26, !27}
!26 = !{!"llvm.loop.mustprogress"}
!27 = !{!"llvm.loop.unroll.disable"}
!28 = !{!29, !6, i64 0}
!29 = !{!"closure", !6, i64 0, !6, i64 8, !6, i64 16}
!30 = !{!29, !6, i64 8}
!31 = !{!29, !6, i64 16}
!32 = !{!33, !33, i64 0}
!33 = !{!"int", !7, i64 0}
!34 = distinct !{!34, !26, !27}
