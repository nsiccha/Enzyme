; RUN: if [ %llvmver -ge 16 ]; then %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S %s -o %t && %FileCheck %s < %t && %lli %t; fi
; RUN: if [ %llvmver -ge 16 ]; then not %opt %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-constant-places=0 -passes="enzyme" -S %s -o /dev/null 2>&1 | %FileCheck %s --check-prefix=UNPROVEN; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-constant-places=0 -enzyme-mixed-activity-error=0 -passes="enzyme" -S %s -o %t.old 2>&1 | %FileCheck %s --check-prefix=WARNED && not %lli %t.old; fi
;
; A struct of pointers to the caller's slots, passed by reference to a function
; that is not inlined, is what a C++ lambda capturing by reference compiles to.
; One slot holds the pointer to the weights, which the request marks
; enzyme_const; another holds the pointer to the active x. Activity is decided
; per argument, so @body must treat every pointer it loads through %c as
; active, and without runtime activity the only derivative storage Enzyme has
; for the weights is the weights themselves: the reverse pass added x[i]^2 to
; weights[i].
;
; The slot %weights.addr only ever receives %weights, and the slot of %c that
; holds its address only ever receives that address. Both are stack memory of
; the differentiated code whose every use is visible. A first attempt at the
; derivative meets the store without derivative storage, so the request is
; differentiated from copies in which the loads from those slots are marked
; inactive, and the gradient leaves the weights alone. main returns 1 for a
; wrong gradient and 2 for changed weights.
;
; The second RUN line switches the proof off: the store is then refused,
; since %weights is an enzyme_const argument. The third also restores the
; earlier warning, and shows the changed weights.

; CHECK: define internal {{.*}} @diffeweighted.constplaces(
; CHECK-NOT: define {{.*}} @weighted.constplaces(
; CHECK-NOT: define {{.*}} @body.constplaces(

; UNPROVEN: error: {{.*}}Enzyme: Mismatched activity for:   store ptr %weights, ptr %weights.addr
; UNPROVEN-SAME: -enzyme-mixed-activity-error=0

; WARNED: warning: {{.*}}Enzyme: Mismatched activity for:   store ptr %weights, ptr %weights.addr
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
; double weighted(double *x, const double *weights, long n) {
;   struct closure c = {&weights, &x, &n};
;   return body(&c);
; }
;
; int main(void) {
;   double x[3] = {1.0, 2.0, 3.0}, dx[3] = {0, 0, 0};
;   double w[3] = {0.5, 0.25, 2.0};
;   __enzyme_autodiff((void *)weighted, enzyme_dup, x, dx, enzyme_const, w, enzyme_const, 3L);
;   if (dx[0] != 1.0 || dx[1] != 1.0 || dx[2] != 12.0) return 1;
;   if (w[0] != 0.5 || w[1] != 0.25 || w[2] != 2.0) return 2;
;   return 0;
; }

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

%struct.closure = type { ptr, ptr, ptr }

@__const.main.x = private unnamed_addr constant [3 x double] [double 1.000000e+00, double 2.000000e+00, double 3.000000e+00], align 16
@__const.main.w = private unnamed_addr constant [3 x double] [double 5.000000e-01, double 2.500000e-01, double 2.000000e+00], align 16

; Function Attrs: nofree nosync nounwind memory(read, inaccessiblemem: none) uwtable
define dso_local double @weighted(ptr noundef %x, ptr noundef %weights, i64 noundef %n) #0 {
entry:
  %x.addr = alloca ptr, align 8
  %weights.addr = alloca ptr, align 8
  %n.addr = alloca i64, align 8
  %c = alloca %struct.closure, align 8
  store ptr %x, ptr %x.addr, align 8, !tbaa !5
  store ptr %weights, ptr %weights.addr, align 8, !tbaa !5
  store i64 %n, ptr %n.addr, align 8, !tbaa !9
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %c) #8
  store ptr %weights.addr, ptr %c, align 8, !tbaa !11
  %x2 = getelementptr inbounds %struct.closure, ptr %c, i64 0, i32 1
  store ptr %x.addr, ptr %x2, align 8, !tbaa !13
  %n3 = getelementptr inbounds %struct.closure, ptr %c, i64 0, i32 2
  store ptr %n.addr, ptr %n3, align 8, !tbaa !14
  %call = call fastcc double @body(ptr noundef nonnull %c)
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %c) #8
  ret double %call
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.start.p0(i64 immarg, ptr nocapture) #1

; Function Attrs: nofree noinline nosync nounwind memory(read, inaccessiblemem: none) uwtable
define internal fastcc double @body(ptr nocapture noundef readonly %c) unnamed_addr #2 {
entry:
  %0 = load ptr, ptr %c, align 8, !tbaa !11
  %1 = load ptr, ptr %0, align 8, !tbaa !5
  %x1 = getelementptr inbounds %struct.closure, ptr %c, i64 0, i32 1
  %2 = load ptr, ptr %x1, align 8, !tbaa !13
  %3 = load ptr, ptr %2, align 8, !tbaa !5
  %n2 = getelementptr inbounds %struct.closure, ptr %c, i64 0, i32 2
  %4 = load ptr, ptr %n2, align 8, !tbaa !14
  %5 = load i64, ptr %4, align 8, !tbaa !9
  %cmp14 = icmp sgt i64 %5, 0
  br i1 %cmp14, label %for.body, label %for.cond.cleanup

for.cond.cleanup:                                 ; preds = %for.body, %entry
  %s.0.lcssa = phi double [ 0.000000e+00, %entry ], [ %8, %for.body ]
  ret double %s.0.lcssa

for.body:                                         ; preds = %entry, %for.body
  %i.016 = phi i64 [ %inc, %for.body ], [ 0, %entry ]
  %s.015 = phi double [ %8, %for.body ], [ 0.000000e+00, %entry ]
  %arrayidx = getelementptr inbounds double, ptr %1, i64 %i.016
  %6 = load double, ptr %arrayidx, align 8, !tbaa !15
  %arrayidx3 = getelementptr inbounds double, ptr %3, i64 %i.016
  %7 = load double, ptr %arrayidx3, align 8, !tbaa !15
  %mul = fmul double %6, %7
  %8 = tail call double @llvm.fmuladd.f64(double %mul, double %7, double %s.015)
  %inc = add nuw nsw i64 %i.016, 1
  %exitcond.not = icmp eq i64 %inc, %5
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body, !llvm.loop !17
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.end.p0(i64 immarg, ptr nocapture) #1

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
  %call = call double (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @weighted, metadata !"enzyme_dup", ptr noundef nonnull %x, ptr noundef nonnull %dx, metadata !"enzyme_const", ptr noundef nonnull %w, metadata !"enzyme_const", i64 noundef 3) #8
  %0 = load double, ptr %dx, align 16, !tbaa !15
  %cmp = fcmp une double %0, 1.000000e+00
  %arrayidx3 = getelementptr inbounds [3 x double], ptr %dx, i64 0, i64 1
  %1 = load double, ptr %arrayidx3, align 8
  %cmp4 = fcmp une double %1, 1.000000e+00
  %or.cond = select i1 %cmp, i1 true, i1 %cmp4
  %arrayidx6 = getelementptr inbounds [3 x double], ptr %dx, i64 0, i64 2
  %2 = load double, ptr %arrayidx6, align 16
  %cmp7 = fcmp une double %2, 1.200000e+01
  %or.cond20 = select i1 %or.cond, i1 true, i1 %cmp7
  br i1 %or.cond20, label %cleanup, label %if.end

if.end:                                           ; preds = %entry
  %3 = load double, ptr %w, align 16, !tbaa !15
  %cmp9 = fcmp une double %3, 5.000000e-01
  %arrayidx11 = getelementptr inbounds [3 x double], ptr %w, i64 0, i64 1
  %4 = load double, ptr %arrayidx11, align 8
  %cmp12 = fcmp une double %4, 2.500000e-01
  %or.cond21 = select i1 %cmp9, i1 true, i1 %cmp12
  %arrayidx14 = getelementptr inbounds [3 x double], ptr %w, i64 0, i64 2
  %5 = load double, ptr %arrayidx14, align 16
  %cmp15 = fcmp une double %5, 2.000000e+00
  %or.cond22 = select i1 %or.cond21, i1 true, i1 %cmp15
  %. = select i1 %or.cond22, i32 2, i32 0
  br label %cleanup

cleanup:                                          ; preds = %if.end, %entry
  %retval.0 = phi i32 [ 1, %entry ], [ %., %if.end ]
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
!9 = !{!10, !10, i64 0}
!10 = !{!"long", !7, i64 0}
!11 = !{!12, !6, i64 0}
!12 = !{!"closure", !6, i64 0, !6, i64 8, !6, i64 16}
!13 = !{!12, !6, i64 8}
!14 = !{!12, !6, i64 16}
!15 = !{!16, !16, i64 0}
!16 = !{!"double", !7, i64 0}
!17 = distinct !{!17, !18, !19}
!18 = !{!"llvm.loop.mustprogress"}
!19 = !{!"llvm.loop.unroll.disable"}
!20 = !{!21, !21, i64 0}
!21 = !{!"int", !7, i64 0}
