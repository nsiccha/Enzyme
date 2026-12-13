; RUN: if [ %llvmver -ge 16 ]; then %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S %s -o %t && %FileCheck %s < %t && %lli %t; fi
; RUN: if [ %llvmver -ge 16 ]; then not %opt %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-constant-places=0 -passes="enzyme" -S %s -o /dev/null 2>&1 | %FileCheck %s --check-prefix=UNSPLIT; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-constant-places=0 -enzyme-mixed-activity-error=0 -passes="enzyme" -S %s -o %t.old 2> /dev/null && not %lli %t.old; fi
;
; Data read through a pointer that is chosen at run time between the active x
; and the enzyme_const past. The derivative of such a pointer has no storage
; where past is chosen, so the choice of the two derivative pointers used past
; itself, and Reverse added the derivative with respect to past into it.
;
; In the copies made for the request each such read becomes a branch: one side
; reads past, the other x, each through a pointer that is never the other. The
; views are passed in memory, so the pointers are loaded from slots, and the
; choice is sometimes between the two slots instead of the pointers.
;
; The second RUN line does without the split, and the choice is an error,
; although no argument of the function with the choice points to past: the
; pointer is marked where it is loaded from the view. The third is the control:
; with the error turned back into the old warning, past changes.
;
; main returns 1 if past or w changed, 2 for a wrong reverse gradient and 3 for
; a wrong forward derivative.
;
; CHECK: define internal {{.*}} @diffepicked.constplaces(
;
; UNSPLIT: error: {{.*}}Enzyme: Mismatched activity for:
;
; // Pointers chosen at run time between the active x and the enzyme_const past,
; // read through in five ways.
; #include <string.h>
; extern int enzyme_const, enzyme_dup;
; double __enzyme_autodiff(void *, ...);
; double __enzyme_fwddiff(void *, ...);
; // Larger than 16 bytes, so it is passed in memory (byval).
; struct view { const double *data; long n; long first; };
; // One load after a select of two addresses.
; __attribute__((noinline)) static double picked(struct view x, struct view past, const double *w, long t) {
;   double s = 0;
;   for (long d = 0; d < 3; d++)
;     s += w[d] * *(t - d >= 0 ? &x.data[t - d] : &past.data[past.n + t - d]);
;   return s * s;
; }
; // The load after a merge of two guarded branches.
; __attribute__((noinline)) static double guarded(struct view x, struct view past, long t) {
;   const double *p;
;   if (t >= x.first) {
;     if (t - x.first >= x.n) return 0;
;     p = &x.data[t - x.first];
;   } else {
;     if (t - past.first >= past.n) return 0;
;     p = &past.data[t - past.first];
;   }
;   return *p * *p;
; }
; // The chosen pointer is advanced in a loop.
; __attribute__((noinline)) static double walked(struct view x, struct view past, long n, int c) {
;   double s = 0;
;   const double *p = c ? x.data : past.data;
;   for (long i = 0; i < n; i++, p++) s += *p * *p * *p;
;   return s;
; }
; // The chosen pointer is passed to a function that only reads through it.
; __attribute__((noinline)) static double squares(const double *p, long n) {
;   double s = 0;
;   for (long i = 0; i < n; i++) s += p[i] * p[i];
;   return s;
; }
; __attribute__((noinline)) static double passed(struct view x, struct view past, int c) {
;   return 3 * squares(c ? x.data : past.data, 2);
; }
; // The chosen data is copied, then read.
; __attribute__((noinline)) static double copied(struct view x, struct view past, int c) {
;   double row[2];
;   memcpy(row, c ? x.data : past.data, sizeof(row));
;   return row[0] * row[1];
; }
; __attribute__((noinline)) static double f(const double *xs, const double *pasts, const double *w) {
;   struct view x = {xs, 3, 2}, past = {pasts, 2, 0};
;   double total = 0;
;   for (long t = 0; t < 3; t++) total += picked(x, past, w, t);
;   for (long t = 0; t < 6; t++) total += guarded(x, past, t);
;   for (int c = 0; c < 2; c++)
;     total += walked(x, past, 2, c) + passed(x, past, c) + copied(x, past, c);
;   return total;
; }
; int main(void) {
;   double x[3] = {1.3, 1.1, 0.8}, dx[3] = {0}, past[2] = {3, 4}, w[3] = {0.5, 0.3, 0.2};
;   __enzyme_autodiff((void *)f, enzyme_dup, x, dx, enzyme_const, past, enzyme_const, w);
;   if (past[0] != 3 || past[1] != 4 || w[0] != 0.5 || w[1] != 0.3 || w[2] != 0.2) return 1;
;   for (int i = 0; i < 3; i++) {
;     double up[3] = {1.3, 1.1, 0.8}, down[3] = {1.3, 1.1, 0.8}, e[3] = {0};
;     up[i] += 1e-5; down[i] -= 1e-5; e[i] = 1;
;     double expected = (f(up, past, w) - f(down, past, w)) / 2e-5;
;     double error = dx[i] - expected;
;     if (error > 1e-6 || error < -1e-6) return 2;
;     error = __enzyme_fwddiff((void *)f, enzyme_dup, x, e, enzyme_const, past, enzyme_const, w) - expected;
;     if (error > 1e-6 || error < -1e-6) return 3;
;   }
;   return 0;
; }

source_filename = "merged.c"
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

%struct.view = type { ptr, i64, i64 }

@__const.main.past = private unnamed_addr constant [2 x double] [double 3.000000e+00, double 4.000000e+00], align 16
@__const.main.w = private unnamed_addr constant [3 x double] [double 5.000000e-01, double 3.000000e-01, double 2.000000e-01], align 16
@enzyme_dup = external local_unnamed_addr global i32, align 4
@enzyme_const = external local_unnamed_addr global i32, align 4
@__const.main.down = private unnamed_addr constant [3 x double] [double 1.300000e+00, double 1.100000e+00, double 8.000000e-01], align 16

; Function Attrs: nounwind uwtable
define dso_local i32 @main() local_unnamed_addr #0 {
  %1 = alloca [3 x double], align 16
  %2 = alloca [3 x double], align 16
  %3 = alloca [2 x double], align 16
  %4 = alloca [3 x double], align 16
  %5 = alloca [3 x double], align 16
  %6 = alloca [3 x double], align 16
  %7 = alloca [3 x double], align 16
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %1) #9
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %1, ptr noundef nonnull align 16 dereferenceable(24) @__const.main.down, i64 24, i1 false)
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %2) #9
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %2, i8 0, i64 24, i1 false)
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %3) #9
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(16) %3, ptr noundef nonnull align 16 dereferenceable(16) @__const.main.past, i64 16, i1 false)
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %4) #9
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %4, ptr noundef nonnull align 16 dereferenceable(24) @__const.main.w, i64 24, i1 false)
  %8 = load i32, ptr @enzyme_dup, align 4, !tbaa !5
  %9 = load i32, ptr @enzyme_const, align 4, !tbaa !5
  %10 = call double (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @f, i32 noundef %8, ptr noundef nonnull %1, ptr noundef nonnull %2, i32 noundef %9, ptr noundef nonnull %3, i32 noundef %9, ptr noundef nonnull %4) #9
  %11 = load double, ptr %3, align 16, !tbaa !9
  %12 = fcmp une double %11, 3.000000e+00
  %13 = getelementptr inbounds [2 x double], ptr %3, i64 0, i64 1
  %14 = load double, ptr %13, align 8
  %15 = fcmp une double %14, 4.000000e+00
  %16 = select i1 %12, i1 true, i1 %15
  %17 = load double, ptr %4, align 16
  %18 = fcmp une double %17, 5.000000e-01
  %19 = select i1 %16, i1 true, i1 %18
  %20 = getelementptr inbounds [3 x double], ptr %4, i64 0, i64 1
  %21 = load double, ptr %20, align 8
  %22 = fcmp une double %21, 3.000000e-01
  %23 = select i1 %19, i1 true, i1 %22
  %24 = getelementptr inbounds [3 x double], ptr %4, i64 0, i64 2
  %25 = load double, ptr %24, align 16
  %26 = fcmp une double %25, 2.000000e-01
  %27 = select i1 %23, i1 true, i1 %26
  br i1 %27, label %63, label %31

28:                                               ; preds = %60
  %29 = add nuw nsw i64 %32, 1
  %30 = icmp eq i64 %29, 3
  br i1 %30, label %63, label %31, !llvm.loop !11

31:                                               ; preds = %0, %28
  %32 = phi i64 [ %29, %28 ], [ 0, %0 ]
  %33 = phi i32 [ %62, %28 ], [ 0, %0 ]
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %5) #9
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %5, ptr noundef nonnull align 16 dereferenceable(24) @__const.main.down, i64 24, i1 false)
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %6) #9
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %6, ptr noundef nonnull align 16 dereferenceable(24) @__const.main.down, i64 24, i1 false)
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %7) #9
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %7, i8 0, i64 24, i1 false)
  %34 = getelementptr inbounds [3 x double], ptr %5, i64 0, i64 %32
  %35 = load double, ptr %34, align 8, !tbaa !9
  %36 = fadd double %35, 1.000000e-05
  store double %36, ptr %34, align 8, !tbaa !9
  %37 = getelementptr inbounds [3 x double], ptr %6, i64 0, i64 %32
  %38 = load double, ptr %37, align 8, !tbaa !9
  %39 = fadd double %38, -1.000000e-05
  store double %39, ptr %37, align 8, !tbaa !9
  %40 = getelementptr inbounds [3 x double], ptr %7, i64 0, i64 %32
  store double 1.000000e+00, ptr %40, align 8, !tbaa !9
  %41 = call double @f(ptr noundef nonnull %5, ptr noundef nonnull %3, ptr noundef nonnull %4)
  %42 = call double @f(ptr noundef nonnull %6, ptr noundef nonnull %3, ptr noundef nonnull %4)
  %43 = fsub double %41, %42
  %44 = fdiv double %43, 2.000000e-05
  %45 = getelementptr inbounds [3 x double], ptr %2, i64 0, i64 %32
  %46 = load double, ptr %45, align 8, !tbaa !9
  %47 = fsub double %46, %44
  %48 = fcmp ogt double %47, 0x3EB0C6F7A0B5ED8D
  %49 = fcmp olt double %47, 0xBEB0C6F7A0B5ED8D
  %50 = or i1 %48, %49
  br i1 %50, label %60, label %51

51:                                               ; preds = %31
  %52 = load i32, ptr @enzyme_dup, align 4, !tbaa !5
  %53 = load i32, ptr @enzyme_const, align 4, !tbaa !5
  %54 = call double (ptr, ...) @__enzyme_fwddiff(ptr noundef nonnull @f, i32 noundef %52, ptr noundef nonnull %1, ptr noundef nonnull %7, i32 noundef %53, ptr noundef nonnull %3, i32 noundef %53, ptr noundef nonnull %4) #9
  %55 = fsub double %54, %44
  %56 = fcmp ule double %55, 0x3EB0C6F7A0B5ED8D
  %57 = fcmp uge double %55, 0xBEB0C6F7A0B5ED8D
  %58 = and i1 %56, %57
  %59 = select i1 %58, i32 %33, i32 3
  br label %60

60:                                               ; preds = %51, %31
  %61 = phi i1 [ false, %31 ], [ %58, %51 ]
  %62 = phi i32 [ 2, %31 ], [ %59, %51 ]
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %7) #9
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %6) #9
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %5) #9
  br i1 %61, label %28, label %63

63:                                               ; preds = %60, %28, %0
  %64 = phi i32 [ 1, %0 ], [ 0, %28 ], [ %62, %60 ]
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %4) #9
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %3) #9
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %2) #9
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %1) #9
  ret i32 %64
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.start.p0(i64 immarg, ptr nocapture) #1

; Function Attrs: mustprogress nocallback nofree nounwind willreturn memory(argmem: readwrite)
declare void @llvm.memcpy.p0.p0.i64(ptr noalias nocapture writeonly, ptr noalias nocapture readonly, i64, i1 immarg) #2

; Function Attrs: mustprogress nocallback nofree nounwind willreturn memory(argmem: write)
declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg) #3

declare double @__enzyme_autodiff(ptr noundef, ...) local_unnamed_addr

; Function Attrs: nofree noinline nosync nounwind memory(read, inaccessiblemem: none) uwtable
define internal double @f(ptr noundef %0, ptr noundef %1, ptr nocapture noundef readonly %2) #5 {
  %4 = alloca %struct.view, align 8
  %5 = alloca %struct.view, align 8
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %4) #9
  store ptr %0, ptr %4, align 8, !tbaa !14
  %6 = getelementptr inbounds %struct.view, ptr %4, i64 0, i32 1
  store i64 3, ptr %6, align 8, !tbaa !18
  %7 = getelementptr inbounds %struct.view, ptr %4, i64 0, i32 2
  store i64 2, ptr %7, align 8, !tbaa !19
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %5) #9
  store ptr %1, ptr %5, align 8, !tbaa !14
  %8 = getelementptr inbounds %struct.view, ptr %5, i64 0, i32 1
  store i64 2, ptr %8, align 8, !tbaa !18
  %9 = getelementptr inbounds %struct.view, ptr %5, i64 0, i32 2
  store i64 0, ptr %9, align 8, !tbaa !19
  br label %10

10:                                               ; preds = %3, %10
  %11 = phi i64 [ 0, %3 ], [ %15, %10 ]
  %12 = phi double [ 0.000000e+00, %3 ], [ %14, %10 ]
  %13 = tail call fastcc double @picked(ptr noundef nonnull byval(%struct.view) align 8 %4, ptr noundef nonnull byval(%struct.view) align 8 %5, ptr noundef %2, i64 noundef %11)
  %14 = fadd double %12, %13
  %15 = add nuw nsw i64 %11, 1
  %16 = icmp eq i64 %15, 3
  br i1 %16, label %17, label %10, !llvm.loop !20

17:                                               ; preds = %10, %17
  %18 = phi i64 [ %22, %17 ], [ 0, %10 ]
  %19 = phi double [ %21, %17 ], [ %14, %10 ]
  %20 = tail call fastcc double @guarded(ptr noundef nonnull byval(%struct.view) align 8 %4, ptr noundef nonnull byval(%struct.view) align 8 %5, i64 noundef %18)
  %21 = fadd double %19, %20
  %22 = add nuw nsw i64 %18, 1
  %23 = icmp eq i64 %22, 6
  br i1 %23, label %25, label %17, !llvm.loop !21

24:                                               ; preds = %25
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %5) #9
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %4) #9
  ret double %33

25:                                               ; preds = %17, %25
  %26 = phi i32 [ %34, %25 ], [ 0, %17 ]
  %27 = phi double [ %33, %25 ], [ %21, %17 ]
  %28 = tail call fastcc double @walked(ptr noundef nonnull byval(%struct.view) align 8 %4, ptr noundef nonnull byval(%struct.view) align 8 %5, i32 noundef %26)
  %29 = tail call fastcc double @passed(ptr noundef nonnull byval(%struct.view) align 8 %4, ptr noundef nonnull byval(%struct.view) align 8 %5, i32 noundef %26)
  %30 = fadd double %28, %29
  %31 = tail call fastcc double @copied(ptr noundef nonnull byval(%struct.view) align 8 %4, ptr noundef nonnull byval(%struct.view) align 8 %5, i32 noundef %26)
  %32 = fadd double %30, %31
  %33 = fadd double %27, %32
  %34 = add nuw nsw i32 %26, 1
  %35 = icmp eq i32 %26, 0
  br i1 %35, label %25, label %24, !llvm.loop !22
}

declare double @__enzyme_fwddiff(ptr noundef, ...) local_unnamed_addr

; Function Attrs: mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.end.p0(i64 immarg, ptr nocapture) #1

; Function Attrs: nofree noinline nosync nounwind memory(read, inaccessiblemem: none) uwtable
define internal fastcc double @picked(ptr nocapture noundef readonly byval(%struct.view) align 8 %0, ptr nocapture noundef readonly byval(%struct.view) align 8 %1, ptr nocapture noundef readonly %2, i64 noundef %3) unnamed_addr #5 {
  %5 = load ptr, ptr %1, align 8
  %6 = getelementptr inbounds %struct.view, ptr %1, i64 0, i32 1
  %7 = load i64, ptr %6, align 8
  %8 = load ptr, ptr %0, align 8
  br label %11

9:                                                ; preds = %11
  %10 = fmul double %24, %24
  ret double %10

11:                                               ; preds = %4, %11
  %12 = phi i64 [ 0, %4 ], [ %25, %11 ]
  %13 = phi double [ 0.000000e+00, %4 ], [ %24, %11 ]
  %14 = getelementptr inbounds double, ptr %2, i64 %12
  %15 = load double, ptr %14, align 8, !tbaa !9
  %16 = sub nsw i64 %3, %12
  %17 = getelementptr inbounds double, ptr %8, i64 %16
  %18 = sub i64 %3, %12
  %19 = add i64 %18, %7
  %20 = getelementptr inbounds double, ptr %5, i64 %19
  %21 = icmp slt i64 %16, 0
  %22 = select i1 %21, ptr %20, ptr %17
  %23 = load double, ptr %22, align 8, !tbaa !9
  %24 = tail call double @llvm.fmuladd.f64(double %15, double %23, double %13)
  %25 = add nuw nsw i64 %12, 1
  %26 = icmp eq i64 %25, 3
  br i1 %26, label %9, label %11, !llvm.loop !23
}

; Function Attrs: mustprogress nofree noinline norecurse nosync nounwind willreturn memory(read, inaccessiblemem: none) uwtable
define internal fastcc double @guarded(ptr nocapture noundef readonly byval(%struct.view) align 8 %0, ptr nocapture noundef readonly byval(%struct.view) align 8 %1, i64 noundef %2) unnamed_addr #6 {
  %4 = getelementptr inbounds %struct.view, ptr %0, i64 0, i32 2
  %5 = load i64, ptr %4, align 8, !tbaa !19
  %6 = icmp sgt i64 %5, %2
  br i1 %6, label %12, label %7

7:                                                ; preds = %3
  %8 = sub nsw i64 %2, %5
  %9 = getelementptr inbounds %struct.view, ptr %0, i64 0, i32 1
  %10 = load i64, ptr %9, align 8, !tbaa !18
  %11 = icmp slt i64 %8, %10
  br i1 %11, label %19, label %26

12:                                               ; preds = %3
  %13 = getelementptr inbounds %struct.view, ptr %1, i64 0, i32 2
  %14 = load i64, ptr %13, align 8, !tbaa !19
  %15 = sub nsw i64 %2, %14
  %16 = getelementptr inbounds %struct.view, ptr %1, i64 0, i32 1
  %17 = load i64, ptr %16, align 8, !tbaa !18
  %18 = icmp slt i64 %15, %17
  br i1 %18, label %19, label %26

19:                                               ; preds = %12, %7
  %20 = phi ptr [ %0, %7 ], [ %1, %12 ]
  %21 = phi i64 [ %8, %7 ], [ %15, %12 ]
  %22 = load ptr, ptr %20, align 8, !tbaa !14
  %23 = getelementptr inbounds double, ptr %22, i64 %21
  %24 = load double, ptr %23, align 8, !tbaa !9
  %25 = fmul double %24, %24
  br label %26

26:                                               ; preds = %12, %7, %19
  %27 = phi double [ %25, %19 ], [ 0.000000e+00, %7 ], [ 0.000000e+00, %12 ]
  ret double %27
}

; Function Attrs: nofree noinline nosync nounwind memory(read, inaccessiblemem: none) uwtable
define internal fastcc double @walked(ptr nocapture noundef readonly byval(%struct.view) align 8 %0, ptr nocapture noundef readonly byval(%struct.view) align 8 %1, i32 noundef %2) unnamed_addr #5 {
  %4 = icmp eq i32 %2, 0
  %5 = load ptr, ptr %0, align 8
  %6 = load ptr, ptr %1, align 8
  %7 = select i1 %4, ptr %6, ptr %5
  br label %9

8:                                                ; preds = %9
  ret double %15

9:                                                ; preds = %3, %9
  %10 = phi i64 [ 0, %3 ], [ %16, %9 ]
  %11 = phi ptr [ %7, %3 ], [ %17, %9 ]
  %12 = phi double [ 0.000000e+00, %3 ], [ %15, %9 ]
  %13 = load double, ptr %11, align 8, !tbaa !9
  %14 = fmul double %13, %13
  %15 = tail call double @llvm.fmuladd.f64(double %14, double %13, double %12)
  %16 = add nuw nsw i64 %10, 1
  %17 = getelementptr inbounds double, ptr %11, i64 1
  %18 = icmp eq i64 %10, 0
  br i1 %18, label %9, label %8, !llvm.loop !24
}

; Function Attrs: nofree noinline nosync nounwind memory(read, inaccessiblemem: none) uwtable
define internal fastcc double @passed(ptr nocapture noundef readonly byval(%struct.view) align 8 %0, ptr nocapture noundef readonly byval(%struct.view) align 8 %1, i32 noundef %2) unnamed_addr #5 {
  %4 = icmp eq i32 %2, 0
  %5 = load ptr, ptr %0, align 8
  %6 = load ptr, ptr %1, align 8
  %7 = select i1 %4, ptr %6, ptr %5
  %8 = tail call fastcc double @squares(ptr noundef %7)
  %9 = fmul double %8, 3.000000e+00
  ret double %9
}

; Function Attrs: mustprogress nofree noinline norecurse nosync nounwind willreturn memory(read, inaccessiblemem: none) uwtable
define internal fastcc double @copied(ptr nocapture noundef readonly byval(%struct.view) align 8 %0, ptr nocapture noundef readonly byval(%struct.view) align 8 %1, i32 noundef %2) unnamed_addr #6 {
  %4 = icmp eq i32 %2, 0
  %5 = load ptr, ptr %0, align 8
  %6 = load ptr, ptr %1, align 8
  %7 = select i1 %4, ptr %6, ptr %5
  %8 = load double, ptr %7, align 8
  %9 = getelementptr inbounds i8, ptr %7, i64 8
  %10 = load double, ptr %9, align 8
  %11 = fmul double %8, %10
  ret double %11
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare double @llvm.fmuladd.f64(double, double, double) #7

; Function Attrs: nofree noinline nosync nounwind memory(argmem: read) uwtable
define internal fastcc double @squares(ptr nocapture noundef readonly %0) unnamed_addr #8 {
  br label %3

2:                                                ; preds = %3
  ret double %8

3:                                                ; preds = %1, %3
  %4 = phi i64 [ 0, %1 ], [ %9, %3 ]
  %5 = phi double [ 0.000000e+00, %1 ], [ %8, %3 ]
  %6 = getelementptr inbounds double, ptr %0, i64 %4
  %7 = load double, ptr %6, align 8, !tbaa !9
  %8 = tail call double @llvm.fmuladd.f64(double %7, double %7, double %5)
  %9 = add nuw nsw i64 %4, 1
  %10 = icmp eq i64 %4, 0
  br i1 %10, label %3, label %2, !llvm.loop !25
}

attributes #0 = { nounwind uwtable }
attributes #1 = { mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
attributes #2 = { mustprogress nocallback nofree nounwind willreturn memory(argmem: readwrite) }
attributes #3 = { mustprogress nocallback nofree nounwind willreturn memory(argmem: write) }
attributes #5 = { nofree noinline nosync nounwind memory(read, inaccessiblemem: none) uwtable }
attributes #6 = { mustprogress nofree noinline norecurse nosync nounwind willreturn memory(read, inaccessiblemem: none) uwtable }
attributes #7 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #8 = { nofree noinline nosync nounwind memory(argmem: read) uwtable }
attributes #9 = { nounwind }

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
!14 = !{!15, !16, i64 0}
!15 = !{!"view", !16, i64 0, !17, i64 8, !17, i64 16}
!16 = !{!"any pointer", !7, i64 0}
!17 = !{!"long", !7, i64 0}
!18 = !{!15, !17, i64 8}
!19 = !{!15, !17, i64 16}
!20 = distinct !{!20, !12, !13}
!21 = distinct !{!21, !12, !13}
!22 = distinct !{!22, !12, !13}
!23 = distinct !{!23, !12, !13}
!24 = distinct !{!24, !12, !13}
!25 = distinct !{!25, !12, !13}
