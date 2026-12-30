; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -S -o %t && %lli %t; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %t -passes="default<O2>" -S -o %t.opt && %lli %t.opt; fi

; A copy of 16 bytes behind the records of an array. The pointer of a record
; must not be taken for the type of the number that is copied there.
; Made from this C program with clang -O2 -fno-vectorize -fno-slp-vectorize
; -fno-unroll-loops:
;
;   void* memcpy(void*, const void*, unsigned long); void* memset(void*, int, unsigned long);
;   extern int enzyme_dup, enzyme_const; void __enzyme_autodiff(void*, ...);
;   struct Tag { double w; const char* name; };
;   /* Two records with a name, then two pairs of numbers, which are copied pair by pair. */
;   __attribute__((noinline)) static void pairs(char* restrict a, const char* restrict b, long n, long m, double* restrict o) {
;     double s = 0;
;     for (long i = 0; i < m; i++) { double w; const char* name; memcpy(&w, b + 16 * i, 8); memcpy(&name, b + 16 * i + 8, 8); s += name[0] == 'a' ? 5 * w : 7 * w; }
;     for (long j = 0; j < n - m; j++) { memcpy(a + 16 * j, b + 16 * (m + j), 16); double q = *(double*)(a + 16 * j); s += q * q; }
;     *o = s;
;   }
;   union Data { struct Tag t[4]; double v[8]; };
;   int main() {
;     union Data b, db; double a[4] = {0}, da[4] = {0, 40, 0, 80}, o = 0, d = 1;
;     memset(&db, 0, sizeof db);
;     b.t[0].w = 1; b.t[0].name = "a"; b.t[1].w = 2; b.t[1].name = "b"; db.t[0].name = "a"; db.t[1].name = "b";
;     for (int i = 0; i < 4; i++) b.v[4 + i] = i + 1;
;     __enzyme_autodiff((void*)pairs, enzyme_dup, a, da, enzyme_dup, &b, &db, enzyme_const, 4L, enzyme_const, 2L, enzyme_dup, &o, &d);
;     /* The caller uses the second number of each pair. */
;     if (db.v[4] != 2 || db.v[6] != 6) return 1;
;     if (db.v[5] != 40 || db.v[7] != 80) return 2;
;     return db.v[0] != 5 || db.v[2] != 7 ? 3 : 0;
;   }

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

%union.Data = type { [4 x %struct.Tag] }
%struct.Tag = type { double, ptr }

@__const.main.da = private unnamed_addr constant [4 x double] [double 0.000000e+00, double 4.000000e+01, double 0.000000e+00, double 8.000000e+01], align 16
@.str = private unnamed_addr constant [2 x i8] c"a\00", align 1
@.str.1 = private unnamed_addr constant [2 x i8] c"b\00", align 1
@enzyme_dup = external local_unnamed_addr global i32, align 4
@enzyme_const = external local_unnamed_addr global i32, align 4

define dso_local i32 @main() local_unnamed_addr #0 {
  %1 = alloca %union.Data, align 8
  %2 = alloca %union.Data, align 8
  %3 = alloca [4 x double], align 16
  %4 = alloca [4 x double], align 16
  %5 = alloca double, align 8
  %6 = alloca double, align 8
  call void @llvm.lifetime.start.p0(i64 64, ptr nonnull %1) #7
  call void @llvm.lifetime.start.p0(i64 64, ptr nonnull %2) #7
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %3) #7
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %3, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %4) #7
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %4, ptr noundef nonnull align 16 dereferenceable(32) @__const.main.da, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %5) #7
  store double 0.000000e+00, ptr %5, align 8, !tbaa !5
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %6) #7
  store double 1.000000e+00, ptr %6, align 8, !tbaa !5
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 8 dereferenceable(64) %2, i8 0, i64 64, i1 false)
  store double 1.000000e+00, ptr %1, align 8, !tbaa !9
  %7 = getelementptr inbounds %struct.Tag, ptr %1, i64 0, i32 1
  store ptr @.str, ptr %7, align 8, !tbaa !9
  %8 = getelementptr inbounds [4 x %struct.Tag], ptr %1, i64 0, i64 1
  store double 2.000000e+00, ptr %8, align 8, !tbaa !9
  %9 = getelementptr inbounds [4 x %struct.Tag], ptr %1, i64 0, i64 1, i32 1
  store ptr @.str.1, ptr %9, align 8, !tbaa !9
  %10 = getelementptr inbounds %struct.Tag, ptr %2, i64 0, i32 1
  store ptr @.str, ptr %10, align 8, !tbaa !9
  %11 = getelementptr inbounds [4 x %struct.Tag], ptr %2, i64 0, i64 1, i32 1
  store ptr @.str.1, ptr %11, align 8, !tbaa !9
  br label %23

12:                                               ; preds = %23
  %13 = getelementptr inbounds [4 x %struct.Tag], ptr %2, i64 0, i64 1
  %14 = load i32, ptr @enzyme_dup, align 4, !tbaa !10
  %15 = load i32, ptr @enzyme_const, align 4, !tbaa !10
  call void (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @pairs, i32 noundef %14, ptr noundef nonnull %3, ptr noundef nonnull %4, i32 noundef %14, ptr noundef nonnull %1, ptr noundef nonnull %2, i32 noundef %15, i64 noundef 4, i32 noundef %15, i64 noundef 2, i32 noundef %14, ptr noundef nonnull %5, ptr noundef nonnull %6) #7
  %16 = getelementptr inbounds [8 x double], ptr %2, i64 0, i64 4
  %17 = load double, ptr %16, align 8, !tbaa !9
  %18 = fcmp une double %17, 2.000000e+00
  %19 = getelementptr inbounds [8 x double], ptr %2, i64 0, i64 6
  %20 = load double, ptr %19, align 8
  %21 = fcmp une double %20, 6.000000e+00
  %22 = select i1 %18, i1 true, i1 %21
  br i1 %22, label %46, label %31

23:                                               ; preds = %0, %23
  %24 = phi i64 [ 0, %0 ], [ %25, %23 ]
  %25 = add nuw nsw i64 %24, 1
  %26 = trunc i64 %25 to i32
  %27 = sitofp i32 %26 to double
  %28 = or i64 %24, 4
  %29 = getelementptr inbounds [8 x double], ptr %1, i64 0, i64 %28
  store double %27, ptr %29, align 8, !tbaa !9
  %30 = icmp eq i64 %25, 4
  br i1 %30, label %12, label %23, !llvm.loop !12

31:                                               ; preds = %12
  %32 = getelementptr inbounds [8 x double], ptr %2, i64 0, i64 5
  %33 = load double, ptr %32, align 8, !tbaa !9
  %34 = fcmp une double %33, 4.000000e+01
  %35 = getelementptr inbounds [8 x double], ptr %2, i64 0, i64 7
  %36 = load double, ptr %35, align 8
  %37 = fcmp une double %36, 8.000000e+01
  %38 = select i1 %34, i1 true, i1 %37
  br i1 %38, label %46, label %39

39:                                               ; preds = %31
  %40 = load double, ptr %2, align 8, !tbaa !9
  %41 = fcmp une double %40, 5.000000e+00
  %42 = load double, ptr %13, align 8
  %43 = fcmp une double %42, 7.000000e+00
  %44 = select i1 %41, i1 true, i1 %43
  %45 = select i1 %44, i32 3, i32 0
  br label %46

46:                                               ; preds = %31, %12, %39
  %47 = phi i32 [ %45, %39 ], [ 1, %12 ], [ 2, %31 ]
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %6) #7
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %5) #7
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %4) #7
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %3) #7
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %2) #7
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %1) #7
  ret i32 %47
}

declare void @llvm.lifetime.start.p0(i64 immarg, ptr nocapture) #1

declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg) #2

declare void @llvm.memcpy.p0.p0.i64(ptr noalias nocapture writeonly, ptr noalias nocapture readonly, i64, i1 immarg) #3

declare void @llvm.lifetime.end.p0(i64 immarg, ptr nocapture) #1

declare void @__enzyme_autodiff(ptr noundef, ...) local_unnamed_addr

define internal void @pairs(ptr noalias nocapture noundef %0, ptr noalias nocapture noundef readonly %1, i64 noundef %2, i64 noundef %3, ptr noalias nocapture noundef writeonly %4) #5 {
  %6 = icmp sgt i64 %3, 0
  br i1 %6, label %11, label %7

7:                                                ; preds = %11, %5
  %8 = phi double [ 0.000000e+00, %5 ], [ %23, %11 ]
  %9 = sub nsw i64 %2, %3
  %10 = icmp sgt i64 %9, 0
  br i1 %10, label %28, label %26

11:                                               ; preds = %5, %11
  %12 = phi double [ %23, %11 ], [ 0.000000e+00, %5 ]
  %13 = phi i64 [ %24, %11 ], [ 0, %5 ]
  %14 = shl nsw i64 %13, 4
  %15 = getelementptr inbounds i8, ptr %1, i64 %14
  %16 = load double, ptr %15, align 1
  %17 = getelementptr inbounds i8, ptr %15, i64 8
  %18 = load ptr, ptr %17, align 1
  %19 = load i8, ptr %18, align 1, !tbaa !9
  %20 = icmp eq i8 %19, 97
  %21 = select i1 %20, double 5.000000e+00, double 7.000000e+00
  %22 = fmul double %16, %21
  %23 = fadd double %12, %22
  %24 = add nuw nsw i64 %13, 1
  %25 = icmp eq i64 %24, %3
  br i1 %25, label %7, label %11, !llvm.loop !15

26:                                               ; preds = %28, %7
  %27 = phi double [ %8, %7 ], [ %37, %28 ]
  store double %27, ptr %4, align 8, !tbaa !5
  ret void

28:                                               ; preds = %7, %28
  %29 = phi double [ %37, %28 ], [ %8, %7 ]
  %30 = phi i64 [ %38, %28 ], [ 0, %7 ]
  %31 = shl nsw i64 %30, 4
  %32 = getelementptr inbounds i8, ptr %0, i64 %31
  %33 = add nsw i64 %30, %3
  %34 = shl nsw i64 %33, 4
  %35 = getelementptr inbounds i8, ptr %1, i64 %34
  tail call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 1 dereferenceable(16) %32, ptr noundef nonnull align 1 dereferenceable(16) %35, i64 16, i1 false)
  %36 = load double, ptr %32, align 8, !tbaa !5
  %37 = tail call double @llvm.fmuladd.f64(double %36, double %36, double %29)
  %38 = add nuw nsw i64 %30, 1
  %39 = icmp eq i64 %38, %9
  br i1 %39, label %26, label %28, !llvm.loop !16
}

declare double @llvm.fmuladd.f64(double, double, double) #6

attributes #0 = { nounwind uwtable }
attributes #1 = { mustprogress nocallback nofree nosync nounwind willreturn }
attributes #2 = { mustprogress nocallback nofree nounwind willreturn }
attributes #3 = { mustprogress nocallback nofree nounwind willreturn }
attributes #5 = { nofree noinline norecurse nosync nounwind uwtable }
attributes #6 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn }
attributes #7 = { nounwind }

!0 = !{i32 1, !"wchar_size", i32 4}
!1 = !{i32 8, !"PIC Level", i32 2}
!2 = !{i32 7, !"PIE Level", i32 2}
!3 = !{i32 7, !"uwtable", i32 2}
!4 = !{!"Ubuntu clang version 18.1.8 (20ubuntu8)"}
!5 = !{!6, !6, i64 0}
!6 = !{!"double", !7, i64 0}
!7 = !{!"omnipotent char", !8, i64 0}
!8 = !{!"Simple C/C++ TBAA"}
!9 = !{!7, !7, i64 0}
!10 = !{!11, !11, i64 0}
!11 = !{!"int", !7, i64 0}
!12 = distinct !{!12, !13, !14}
!13 = !{!"llvm.loop.mustprogress"}
!14 = !{!"llvm.loop.unroll.disable"}
!15 = distinct !{!15, !13, !14}
!16 = distinct !{!16, !13, !14}
