; RUN: if [ %llvmver -ge 16 ]; then not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S %s -o /dev/null 2>&1 | %FileCheck %s; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-mixed-activity-error=0 -passes="enzyme" -S %s -o %t.old 2> /dev/null && not %lli %t.old; fi
;
; A pointer chosen at run time between the active x and the enzyme_const past
; and then kept in memory. The reads are in another function, which only sees
; the record, so none can be split from the choice, and the request is refused.
;
; The views are passed in memory: past is loaded from a slot that the caller
; filled, and no argument of @kept points to it. That used to make this a
; warning, and the gradient then wrote into past. The second RUN line is the
; control: with the error turned back into the warning, past changes.
;
; CHECK: error: {{.*}}Enzyme: Mismatched activity for: {{.*}}select i1
;
; // The chosen pointer is kept in memory, so no read in sight can be split.
; extern int enzyme_const, enzyme_dup;
; double __enzyme_autodiff(void *, ...);
; struct view { const double *data; long n; long first; };
; __attribute__((noinline)) static double squares(const struct view *v) {
;   double s = 0;
;   for (long i = 0; i < v->n; i++) s += v->data[i] * v->data[i];
;   return s;
; }
; __attribute__((noinline)) static double kept(struct view x, struct view past, int c) {
;   struct view chosen = {c ? x.data : past.data, 2, 0};
;   return squares(&chosen);
; }
; __attribute__((noinline)) static double f(const double *xs, const double *pasts, int c) {
;   struct view x = {xs, 3, 2}, past = {pasts, 2, 0};
;   return kept(x, past, c);
; }
; int main(int argc, char **argv) {
;   double x[3] = {1.3, 1.1, 0.8}, dx[3] = {0}, past[2] = {3, 4};
;   __enzyme_autodiff((void *)f, enzyme_dup, x, dx, enzyme_const, past, enzyme_const, argc > 1);
;   return past[0] != 3 || past[1] != 4;
; }

source_filename = "kept.c"
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

%struct.view = type { ptr, i64, i64 }

@__const.main.x = private unnamed_addr constant [3 x double] [double 1.300000e+00, double 1.100000e+00, double 8.000000e-01], align 16
@__const.main.past = private unnamed_addr constant [2 x double] [double 3.000000e+00, double 4.000000e+00], align 16
@enzyme_dup = external local_unnamed_addr global i32, align 4
@enzyme_const = external local_unnamed_addr global i32, align 4

; Function Attrs: nounwind uwtable
define dso_local i32 @main(i32 noundef %0, ptr nocapture noundef readnone %1) local_unnamed_addr #0 {
  %3 = alloca [3 x double], align 16
  %4 = alloca [3 x double], align 16
  %5 = alloca [2 x double], align 16
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %3) #7
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %3, ptr noundef nonnull align 16 dereferenceable(24) @__const.main.x, i64 24, i1 false)
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %4) #7
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %4, i8 0, i64 24, i1 false)
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %5) #7
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(16) %5, ptr noundef nonnull align 16 dereferenceable(16) @__const.main.past, i64 16, i1 false)
  %6 = load i32, ptr @enzyme_dup, align 4, !tbaa !5
  %7 = load i32, ptr @enzyme_const, align 4, !tbaa !5
  %8 = icmp sgt i32 %0, 1
  %9 = zext i1 %8 to i32
  %10 = call double (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @f, i32 noundef %6, ptr noundef nonnull %3, ptr noundef nonnull %4, i32 noundef %7, ptr noundef nonnull %5, i32 noundef %7, i32 noundef %9) #7
  %11 = load double, ptr %5, align 16, !tbaa !9
  %12 = fcmp une double %11, 3.000000e+00
  %13 = getelementptr inbounds [2 x double], ptr %5, i64 0, i64 1
  %14 = load double, ptr %13, align 8
  %15 = fcmp une double %14, 4.000000e+00
  %16 = select i1 %12, i1 true, i1 %15
  %17 = zext i1 %16 to i32
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %5) #7
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %4) #7
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %3) #7
  ret i32 %17
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.start.p0(i64 immarg, ptr nocapture) #1

; Function Attrs: mustprogress nocallback nofree nounwind willreturn memory(argmem: readwrite)
declare void @llvm.memcpy.p0.p0.i64(ptr noalias nocapture writeonly, ptr noalias nocapture readonly, i64, i1 immarg) #2

; Function Attrs: mustprogress nocallback nofree nounwind willreturn memory(argmem: write)
declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg) #3

declare double @__enzyme_autodiff(ptr noundef, ...) local_unnamed_addr

; Function Attrs: nofree noinline nosync nounwind memory(read, inaccessiblemem: none) uwtable
define internal double @f(ptr noundef %0, ptr noundef %1, i32 noundef %2) #5 {
  %4 = alloca %struct.view, align 8
  %5 = alloca %struct.view, align 8
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %4) #7
  store ptr %0, ptr %4, align 8, !tbaa !11
  %6 = getelementptr inbounds %struct.view, ptr %4, i64 0, i32 1
  store i64 3, ptr %6, align 8, !tbaa !15
  %7 = getelementptr inbounds %struct.view, ptr %4, i64 0, i32 2
  store i64 2, ptr %7, align 8, !tbaa !16
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %5) #7
  store ptr %1, ptr %5, align 8, !tbaa !11
  %8 = getelementptr inbounds %struct.view, ptr %5, i64 0, i32 1
  store i64 2, ptr %8, align 8, !tbaa !15
  %9 = getelementptr inbounds %struct.view, ptr %5, i64 0, i32 2
  store i64 0, ptr %9, align 8, !tbaa !16
  %10 = tail call fastcc double @kept(ptr noundef nonnull byval(%struct.view) align 8 %4, ptr noundef nonnull byval(%struct.view) align 8 %5, i32 noundef %2)
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %5) #7
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %4) #7
  ret double %10
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.end.p0(i64 immarg, ptr nocapture) #1

; Function Attrs: nofree noinline nosync nounwind memory(read, inaccessiblemem: none) uwtable
define internal fastcc double @kept(ptr nocapture noundef readonly byval(%struct.view) align 8 %0, ptr nocapture noundef readonly byval(%struct.view) align 8 %1, i32 noundef %2) unnamed_addr #5 {
  %4 = alloca %struct.view, align 8
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %4) #7
  %5 = icmp eq i32 %2, 0
  %6 = load ptr, ptr %0, align 8
  %7 = load ptr, ptr %1, align 8
  %8 = select i1 %5, ptr %7, ptr %6
  store ptr %8, ptr %4, align 8, !tbaa !11
  %9 = getelementptr inbounds %struct.view, ptr %4, i64 0, i32 1
  store i64 2, ptr %9, align 8, !tbaa !15
  %10 = getelementptr inbounds %struct.view, ptr %4, i64 0, i32 2
  store i64 0, ptr %10, align 8, !tbaa !16
  %11 = call fastcc double @squares(ptr noundef nonnull %4)
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %4) #7
  ret double %11
}

; Function Attrs: nofree noinline nosync nounwind memory(read, inaccessiblemem: none) uwtable
define internal fastcc double @squares(ptr nocapture noundef readonly %0) unnamed_addr #5 {
  %2 = getelementptr inbounds %struct.view, ptr %0, i64 0, i32 1
  %3 = load i64, ptr %2, align 8, !tbaa !15
  %4 = icmp sgt i64 %3, 0
  br i1 %4, label %5, label %7

5:                                                ; preds = %1
  %6 = load ptr, ptr %0, align 8, !tbaa !11
  br label %9

7:                                                ; preds = %9, %1
  %8 = phi double [ 0.000000e+00, %1 ], [ %14, %9 ]
  ret double %8

9:                                                ; preds = %5, %9
  %10 = phi i64 [ 0, %5 ], [ %15, %9 ]
  %11 = phi double [ 0.000000e+00, %5 ], [ %14, %9 ]
  %12 = getelementptr inbounds double, ptr %6, i64 %10
  %13 = load double, ptr %12, align 8, !tbaa !9
  %14 = tail call double @llvm.fmuladd.f64(double %13, double %13, double %11)
  %15 = add nuw nsw i64 %10, 1
  %16 = icmp eq i64 %15, %3
  br i1 %16, label %7, label %9, !llvm.loop !17
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare double @llvm.fmuladd.f64(double, double, double) #6

attributes #0 = { nounwind uwtable }
attributes #1 = { mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
attributes #2 = { mustprogress nocallback nofree nounwind willreturn memory(argmem: readwrite) }
attributes #3 = { mustprogress nocallback nofree nounwind willreturn memory(argmem: write) }
attributes #5 = { nofree noinline nosync nounwind memory(read, inaccessiblemem: none) uwtable }
attributes #6 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #7 = { nounwind }

!llvm.module.flags = !{!0, !1, !2, !3}

!0 = !{i32 1, !"wchar_size", i32 4}
!1 = !{i32 8, !"PIC Level", i32 2}
!2 = !{i32 7, !"PIE Level", i32 2}
!3 = !{i32 7, !"uwtable", i32 2}
!4 = !{!"clang"}
!5 = !{!6, !6, i64 0}
!6 = !{!"int", !7, i64 0}
!7 = !{!"omnipotent char", !8, i64 0}
!8 = !{!"Simple C/C++ TBAA"}
!9 = !{!10, !10, i64 0}
!10 = !{!"double", !7, i64 0}
!11 = !{!12, !13, i64 0}
!12 = !{!"view", !13, i64 0, !14, i64 8, !14, i64 16}
!13 = !{!"any pointer", !7, i64 0}
!14 = !{!"long", !7, i64 0}
!15 = !{!12, !14, i64 8}
!16 = !{!12, !14, i64 16}
!17 = distinct !{!17, !18, !19}
!18 = !{!"llvm.loop.mustprogress"}
!19 = !{!"llvm.loop.unroll.disable"}
