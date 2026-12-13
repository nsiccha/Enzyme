; RUN: if [ %llvmver -ge 16 ]; then %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S %s -o %t 2>&1 | %FileCheck %s --allow-empty && %lli %t; fi
;
; Data read through a pointer that is chosen at run time between the active x
; and two places of a constant global. No argument of the request is a constant pointer. The
; derivative pointer of the choice used to be the table's own address where the
; table is chosen, and Reverse wrote into read-only memory.
;
; main returns 2 for a wrong reverse gradient and 3 for a wrong forward
; derivative.
;
; CHECK-NOT: Mismatched activity
;
; // Reads from the active x or, before its start, from a constant table.
; extern int enzyme_const, enzyme_dup;
; double __enzyme_autodiff(void *, ...);
; double __enzyme_fwddiff(void *, ...);
; static const double table[4] = {3, 4, 5, 6};
; __attribute__((noinline)) static double f(const double *x, long t) {
;   double s = 0;
;   for (long d = 0; d < 3; d++) {
;     const double *before = d & 1 ? table : &table[4 + t - d];
;     const double *p = t - d >= 0 ? &x[t - d] : before;
;     s += (d + 1) * *p * *p;
;   }
;   return s;
; }
; int main(void) {
;   double x[2] = {1, 2}, dx[2] = {0}, e[2] = {1, 0};
;   // 1 * x[1]^2 + 2 * x[0]^2 + 3 * table[3]^2
;   __enzyme_autodiff((void *)f, enzyme_dup, x, dx, enzyme_const, 1L);
;   if (dx[0] != 4 || dx[1] != 4) return 2;
;   if (__enzyme_fwddiff((void *)f, enzyme_dup, x, e, enzyme_const, 1L) != 4) return 3;
;   return 0;
; }

source_filename = "tabled.c"
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

@__const.main.x = private unnamed_addr constant [2 x double] [double 1.000000e+00, double 2.000000e+00], align 16
@__const.main.e = private unnamed_addr constant [2 x double] [double 1.000000e+00, double 0.000000e+00], align 16
@enzyme_dup = external local_unnamed_addr global i32, align 4
@enzyme_const = external local_unnamed_addr global i32, align 4
@table = internal unnamed_addr constant [4 x double] [double 3.000000e+00, double 4.000000e+00, double 5.000000e+00, double 6.000000e+00], align 16

; Function Attrs: nounwind uwtable
define dso_local i32 @main() local_unnamed_addr #0 {
  %1 = alloca [2 x double], align 16
  %2 = alloca [2 x double], align 16
  %3 = alloca [2 x double], align 16
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %1) #7
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(16) %1, ptr noundef nonnull align 16 dereferenceable(16) @__const.main.x, i64 16, i1 false)
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %2) #7
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(16) %2, i8 0, i64 16, i1 false)
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %3) #7
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(16) %3, ptr noundef nonnull align 16 dereferenceable(16) @__const.main.e, i64 16, i1 false)
  %4 = load i32, ptr @enzyme_dup, align 4, !tbaa !5
  %5 = load i32, ptr @enzyme_const, align 4, !tbaa !5
  %6 = call double (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @f, i32 noundef %4, ptr noundef nonnull %1, ptr noundef nonnull %2, i32 noundef %5, i64 noundef 1) #7
  %7 = load double, ptr %2, align 16, !tbaa !9
  %8 = fcmp une double %7, 4.000000e+00
  %9 = getelementptr inbounds [2 x double], ptr %2, i64 0, i64 1
  %10 = load double, ptr %9, align 8
  %11 = fcmp une double %10, 4.000000e+00
  %12 = select i1 %8, i1 true, i1 %11
  br i1 %12, label %19, label %13

13:                                               ; preds = %0
  %14 = load i32, ptr @enzyme_dup, align 4, !tbaa !5
  %15 = load i32, ptr @enzyme_const, align 4, !tbaa !5
  %16 = call double (ptr, ...) @__enzyme_fwddiff(ptr noundef nonnull @f, i32 noundef %14, ptr noundef nonnull %1, ptr noundef nonnull %3, i32 noundef %15, i64 noundef 1) #7
  %17 = fcmp une double %16, 4.000000e+00
  %18 = select i1 %17, i32 3, i32 0
  br label %19

19:                                               ; preds = %13, %0
  %20 = phi i32 [ 2, %0 ], [ %18, %13 ]
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %3) #7
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %2) #7
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %1) #7
  ret i32 %20
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.start.p0(i64 immarg, ptr nocapture) #1

; Function Attrs: mustprogress nocallback nofree nounwind willreturn memory(argmem: readwrite)
declare void @llvm.memcpy.p0.p0.i64(ptr noalias nocapture writeonly, ptr noalias nocapture readonly, i64, i1 immarg) #2

; Function Attrs: mustprogress nocallback nofree nounwind willreturn memory(argmem: write)
declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg) #3

declare double @__enzyme_autodiff(ptr noundef, ...) local_unnamed_addr

; Function Attrs: nofree noinline nosync nounwind memory(read, inaccessiblemem: none) uwtable
define internal double @f(ptr nocapture noundef readonly %0, i64 noundef %1) #5 {
  %3 = add nsw i64 %1, 4
  br label %5

4:                                                ; preds = %5
  ret double %21

5:                                                ; preds = %2, %5
  %6 = phi double [ 0.000000e+00, %2 ], [ %21, %5 ]
  %7 = phi i64 [ 0, %2 ], [ %17, %5 ]
  %8 = and i64 %7, 1
  %9 = icmp eq i64 %8, 0
  %10 = sub i64 %3, %7
  %11 = getelementptr inbounds [4 x double], ptr @table, i64 0, i64 %10
  %12 = select i1 %9, ptr %11, ptr @table
  %13 = sub nsw i64 %1, %7
  %14 = getelementptr inbounds double, ptr %0, i64 %13
  %15 = icmp slt i64 %13, 0
  %16 = select i1 %15, ptr %12, ptr %14
  %17 = add nuw nsw i64 %7, 1
  %18 = sitofp i64 %17 to double
  %19 = load double, ptr %16, align 8, !tbaa !9
  %20 = fmul double %19, %18
  %21 = tail call double @llvm.fmuladd.f64(double %20, double %19, double %6)
  %22 = icmp eq i64 %17, 3
  br i1 %22, label %4, label %5, !llvm.loop !11
}

declare double @__enzyme_fwddiff(ptr noundef, ...) local_unnamed_addr

; Function Attrs: mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.end.p0(i64 immarg, ptr nocapture) #1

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
!11 = distinct !{!11, !12, !13}
!12 = !{!"llvm.loop.mustprogress"}
!13 = !{!"llvm.loop.unroll.disable"}
