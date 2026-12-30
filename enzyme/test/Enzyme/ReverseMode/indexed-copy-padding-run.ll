; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -S -o %t && %lli %t; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %t -passes="default<O2>" -S -o %t.opt && %lli %t.opt; fi

; A copy of records with an integer and padding. Both indices are known only at
; run time. The derivatives of the three numbers must reach the source.
; Made from this C program with clang -O2 -fno-vectorize -fno-slp-vectorize
; -fno-unroll-loops:
;
;   /* Each record has padding: after the integer at its end, or between the integer and the numbers. */
;   extern int enzyme_dup, enzyme_const; void __enzyme_autodiff(void*,...);
;   typedef struct { double v[3]; int id; } Last;
;   typedef struct { int id; double v[3]; } First;
;   #define COPY(T, NAME) \
;     __attribute__((noinline)) static void NAME(T* restrict a, const T* restrict b, const int* restrict at, double* restrict out) { \
;       a[at[0]] = b[at[1]]; \
;       *out = a[0].v[0] + 2 * a[0].v[1] + 3 * a[0].v[2] + a[0].id; \
;     } \
;     __attribute__((noinline)) static int NAME##_test(const int* at) { \
;       T a[2] = {0}, b[2] = {0}, da[2] = {0}, db[2] = {0}; double o = 0, d = 1; \
;       for (int i = 0; i < 2; i++) { b[i].id = 5 + i; for (int k = 0; k < 3; k++) b[i].v[k] = i + k; } \
;       __enzyme_autodiff((void*)NAME, enzyme_dup, a, da, enzyme_dup, b, db, enzyme_const, at, enzyme_dup, &o, &d); \
;       if (o != 20) return 1; \
;       for (int k = 0; k < 3; k++) if (db[1].v[k] != k + 1 || db[0].v[k] != 0 || da[0].v[k] != 0 || da[1].v[k] != 0) return 1; \
;       return a[0].id != 6 || b[1].id != 6; \
;     }
;   COPY(Last, last)
;   COPY(First, first)
;   int place[2] = {0, 1};
;   int main(void) {
;     if (last_test(place)) return 1;
;     if (first_test(place)) return 2;
;     return 0;
;   }

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

%struct.Last = type { [3 x double], i32 }
%struct.First = type { i32, [3 x double] }

@place = dso_local global [2 x i32] [i32 0, i32 1], align 4
@enzyme_dup = external local_unnamed_addr global i32, align 4
@enzyme_const = external local_unnamed_addr global i32, align 4

define dso_local i32 @main() local_unnamed_addr #0 {
  %1 = tail call fastcc i32 @last_test()
  %2 = icmp eq i32 %1, 0
  br i1 %2, label %3, label %7

3:                                                ; preds = %0
  %4 = tail call fastcc i32 @first_test()
  %5 = icmp eq i32 %4, 0
  %6 = select i1 %5, i32 0, i32 2
  br label %7

7:                                                ; preds = %3, %0
  %8 = phi i32 [ 1, %0 ], [ %6, %3 ]
  ret i32 %8
}

define internal fastcc i32 @last_test() unnamed_addr #1 {
  %1 = alloca [2 x %struct.Last], align 16
  %2 = alloca [2 x %struct.Last], align 16
  %3 = alloca [2 x %struct.Last], align 16
  %4 = alloca [2 x %struct.Last], align 16
  %5 = alloca double, align 8
  %6 = alloca double, align 8
  call void @llvm.lifetime.start.p0(i64 64, ptr nonnull %1) #8
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(64) %1, i8 0, i64 64, i1 false)
  call void @llvm.lifetime.start.p0(i64 64, ptr nonnull %2) #8
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(64) %2, i8 0, i64 64, i1 false)
  call void @llvm.lifetime.start.p0(i64 64, ptr nonnull %3) #8
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(64) %3, i8 0, i64 64, i1 false)
  call void @llvm.lifetime.start.p0(i64 64, ptr nonnull %4) #8
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(64) %4, i8 0, i64 64, i1 false)
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %5) #8
  store double 0.000000e+00, ptr %5, align 8, !tbaa !5
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %6) #8
  store double 1.000000e+00, ptr %6, align 8, !tbaa !5
  br label %15

7:                                                ; preds = %22
  %8 = load i32, ptr @enzyme_dup, align 4, !tbaa !9
  %9 = load i32, ptr @enzyme_const, align 4, !tbaa !9
  call void (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @last, i32 noundef %8, ptr noundef nonnull %1, ptr noundef nonnull %3, i32 noundef %8, ptr noundef nonnull %2, ptr noundef nonnull %4, i32 noundef %9, ptr noundef nonnull @place, i32 noundef %8, ptr noundef nonnull %5, ptr noundef nonnull %6) #8
  %10 = load double, ptr %5, align 8, !tbaa !5
  %11 = fcmp une double %10, 2.000000e+01
  br i1 %11, label %62, label %12

12:                                               ; preds = %7
  %13 = getelementptr inbounds [2 x %struct.Last], ptr %4, i64 0, i64 1
  %14 = getelementptr inbounds [2 x %struct.Last], ptr %3, i64 0, i64 1
  br label %31

15:                                               ; preds = %0, %22
  %16 = phi i1 [ true, %0 ], [ false, %22 ]
  %17 = phi i64 [ 0, %0 ], [ 1, %22 ]
  %18 = getelementptr inbounds [2 x %struct.Last], ptr %2, i64 0, i64 %17
  %19 = getelementptr inbounds [2 x %struct.Last], ptr %2, i64 0, i64 %17, i32 1
  %20 = trunc i64 %17 to i32
  %21 = add nuw nsw i32 %20, 5
  store i32 %21, ptr %19, align 8, !tbaa !11
  br label %23

22:                                               ; preds = %23
  br i1 %16, label %15, label %7, !llvm.loop !13

23:                                               ; preds = %15, %23
  %24 = phi i64 [ 0, %15 ], [ %29, %23 ]
  %25 = add nuw nsw i64 %24, %17
  %26 = trunc i64 %25 to i32
  %27 = sitofp i32 %26 to double
  %28 = getelementptr inbounds [3 x double], ptr %18, i64 0, i64 %24
  store double %27, ptr %28, align 8, !tbaa !5
  %29 = add nuw nsw i64 %24, 1
  %30 = icmp eq i64 %29, 3
  br i1 %30, label %22, label %23, !llvm.loop !16

31:                                               ; preds = %12, %49
  %32 = phi i64 [ 0, %12 ], [ %37, %49 ]
  %33 = icmp eq i64 %32, 3
  br i1 %33, label %53, label %34

34:                                               ; preds = %31
  %35 = getelementptr inbounds [3 x double], ptr %13, i64 0, i64 %32
  %36 = load double, ptr %35, align 8, !tbaa !5
  %37 = add nuw nsw i64 %32, 1
  %38 = trunc i64 %37 to i32
  %39 = sitofp i32 %38 to double
  %40 = fcmp une double %36, %39
  br i1 %40, label %62, label %41

41:                                               ; preds = %34
  %42 = getelementptr inbounds [3 x double], ptr %4, i64 0, i64 %32
  %43 = load double, ptr %42, align 8, !tbaa !5
  %44 = fcmp une double %43, 0.000000e+00
  br i1 %44, label %62, label %45

45:                                               ; preds = %41
  %46 = getelementptr inbounds [3 x double], ptr %3, i64 0, i64 %32
  %47 = load double, ptr %46, align 8, !tbaa !5
  %48 = fcmp une double %47, 0.000000e+00
  br i1 %48, label %62, label %49

49:                                               ; preds = %45
  %50 = getelementptr inbounds [3 x double], ptr %14, i64 0, i64 %32
  %51 = load double, ptr %50, align 8, !tbaa !5
  %52 = fcmp une double %51, 0.000000e+00
  br i1 %52, label %62, label %31, !llvm.loop !17

53:                                               ; preds = %31
  %54 = getelementptr inbounds %struct.Last, ptr %1, i64 0, i32 1
  %55 = load i32, ptr %54, align 8, !tbaa !11
  %56 = icmp ne i32 %55, 6
  %57 = getelementptr inbounds [2 x %struct.Last], ptr %2, i64 0, i64 1, i32 1
  %58 = load i32, ptr %57, align 8
  %59 = icmp ne i32 %58, 6
  %60 = select i1 %56, i1 true, i1 %59
  %61 = zext i1 %60 to i32
  br label %62

62:                                               ; preds = %49, %45, %41, %34, %7, %53
  %63 = phi i32 [ %61, %53 ], [ 1, %7 ], [ 1, %34 ], [ 1, %41 ], [ 1, %45 ], [ 1, %49 ]
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %6) #8
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %5) #8
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %4) #8
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %3) #8
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %2) #8
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %1) #8
  ret i32 %63
}

define internal fastcc i32 @first_test() unnamed_addr #1 {
  %1 = alloca [2 x %struct.First], align 16
  %2 = alloca [2 x %struct.First], align 16
  %3 = alloca [2 x %struct.First], align 16
  %4 = alloca [2 x %struct.First], align 16
  %5 = alloca double, align 8
  %6 = alloca double, align 8
  call void @llvm.lifetime.start.p0(i64 64, ptr nonnull %1) #8
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(64) %1, i8 0, i64 64, i1 false)
  call void @llvm.lifetime.start.p0(i64 64, ptr nonnull %2) #8
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(64) %2, i8 0, i64 64, i1 false)
  call void @llvm.lifetime.start.p0(i64 64, ptr nonnull %3) #8
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(64) %3, i8 0, i64 64, i1 false)
  call void @llvm.lifetime.start.p0(i64 64, ptr nonnull %4) #8
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(64) %4, i8 0, i64 64, i1 false)
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %5) #8
  store double 0.000000e+00, ptr %5, align 8, !tbaa !5
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %6) #8
  store double 1.000000e+00, ptr %6, align 8, !tbaa !5
  br label %12

7:                                                ; preds = %18
  %8 = load i32, ptr @enzyme_dup, align 4, !tbaa !9
  %9 = load i32, ptr @enzyme_const, align 4, !tbaa !9
  call void (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @first, i32 noundef %8, ptr noundef nonnull %1, ptr noundef nonnull %3, i32 noundef %8, ptr noundef nonnull %2, ptr noundef nonnull %4, i32 noundef %9, ptr noundef nonnull @place, i32 noundef %8, ptr noundef nonnull %5, ptr noundef nonnull %6) #8
  %10 = load double, ptr %5, align 8, !tbaa !5
  %11 = fcmp une double %10, 2.000000e+01
  br i1 %11, label %57, label %27

12:                                               ; preds = %0, %18
  %13 = phi i1 [ true, %0 ], [ false, %18 ]
  %14 = phi i64 [ 0, %0 ], [ 1, %18 ]
  %15 = getelementptr inbounds [2 x %struct.First], ptr %2, i64 0, i64 %14
  %16 = trunc i64 %14 to i32
  %17 = add nuw nsw i32 %16, 5
  store i32 %17, ptr %15, align 16, !tbaa !18
  br label %19

18:                                               ; preds = %19
  br i1 %13, label %12, label %7, !llvm.loop !20

19:                                               ; preds = %12, %19
  %20 = phi i64 [ 0, %12 ], [ %25, %19 ]
  %21 = add nuw nsw i64 %20, %14
  %22 = trunc i64 %21 to i32
  %23 = sitofp i32 %22 to double
  %24 = getelementptr inbounds [2 x %struct.First], ptr %2, i64 0, i64 %14, i32 1, i64 %20
  store double %23, ptr %24, align 8, !tbaa !5
  %25 = add nuw nsw i64 %20, 1
  %26 = icmp eq i64 %25, 3
  br i1 %26, label %18, label %19, !llvm.loop !21

27:                                               ; preds = %7, %45
  %28 = phi i64 [ %33, %45 ], [ 0, %7 ]
  %29 = icmp eq i64 %28, 3
  br i1 %29, label %49, label %30

30:                                               ; preds = %27
  %31 = getelementptr inbounds [2 x %struct.First], ptr %4, i64 0, i64 1, i32 1, i64 %28
  %32 = load double, ptr %31, align 8, !tbaa !5
  %33 = add nuw nsw i64 %28, 1
  %34 = trunc i64 %33 to i32
  %35 = sitofp i32 %34 to double
  %36 = fcmp une double %32, %35
  br i1 %36, label %57, label %37

37:                                               ; preds = %30
  %38 = getelementptr inbounds %struct.First, ptr %4, i64 0, i32 1, i64 %28
  %39 = load double, ptr %38, align 8, !tbaa !5
  %40 = fcmp une double %39, 0.000000e+00
  br i1 %40, label %57, label %41

41:                                               ; preds = %37
  %42 = getelementptr inbounds %struct.First, ptr %3, i64 0, i32 1, i64 %28
  %43 = load double, ptr %42, align 8, !tbaa !5
  %44 = fcmp une double %43, 0.000000e+00
  br i1 %44, label %57, label %45

45:                                               ; preds = %41
  %46 = getelementptr inbounds [2 x %struct.First], ptr %3, i64 0, i64 1, i32 1, i64 %28
  %47 = load double, ptr %46, align 8, !tbaa !5
  %48 = fcmp une double %47, 0.000000e+00
  br i1 %48, label %57, label %27, !llvm.loop !22

49:                                               ; preds = %27
  %50 = load i32, ptr %1, align 16, !tbaa !18
  %51 = icmp ne i32 %50, 6
  %52 = getelementptr inbounds [2 x %struct.First], ptr %2, i64 0, i64 1
  %53 = load i32, ptr %52, align 16
  %54 = icmp ne i32 %53, 6
  %55 = select i1 %51, i1 true, i1 %54
  %56 = zext i1 %55 to i32
  br label %57

57:                                               ; preds = %45, %41, %37, %30, %7, %49
  %58 = phi i32 [ %56, %49 ], [ 1, %7 ], [ 1, %30 ], [ 1, %37 ], [ 1, %41 ], [ 1, %45 ]
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %6) #8
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %5) #8
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %4) #8
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %3) #8
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %2) #8
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %1) #8
  ret i32 %58
}

declare void @llvm.lifetime.start.p0(i64 immarg, ptr nocapture) #2

declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg) #3

declare void @llvm.lifetime.end.p0(i64 immarg, ptr nocapture) #2

declare void @__enzyme_autodiff(ptr noundef, ...) local_unnamed_addr #4

define internal void @last(ptr noalias nocapture noundef %0, ptr noalias nocapture noundef readonly %1, ptr noalias nocapture noundef readonly %2, ptr noalias nocapture noundef writeonly %3) #5 {
  %5 = load i32, ptr %2, align 4, !tbaa !9
  %6 = sext i32 %5 to i64
  %7 = getelementptr inbounds %struct.Last, ptr %0, i64 %6
  %8 = getelementptr inbounds i32, ptr %2, i64 1
  %9 = load i32, ptr %8, align 4, !tbaa !9
  %10 = sext i32 %9 to i64
  %11 = getelementptr inbounds %struct.Last, ptr %1, i64 %10
  tail call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 8 dereferenceable(32) %7, ptr noundef nonnull align 8 dereferenceable(32) %11, i64 32, i1 false), !tbaa.struct !23
  %12 = load double, ptr %0, align 8, !tbaa !5
  %13 = getelementptr inbounds [3 x double], ptr %0, i64 0, i64 1
  %14 = load double, ptr %13, align 8, !tbaa !5
  %15 = tail call double @llvm.fmuladd.f64(double %14, double 2.000000e+00, double %12)
  %16 = getelementptr inbounds [3 x double], ptr %0, i64 0, i64 2
  %17 = load double, ptr %16, align 8, !tbaa !5
  %18 = tail call double @llvm.fmuladd.f64(double %17, double 3.000000e+00, double %15)
  %19 = getelementptr inbounds %struct.Last, ptr %0, i64 0, i32 1
  %20 = load i32, ptr %19, align 8, !tbaa !11
  %21 = sitofp i32 %20 to double
  %22 = fadd double %18, %21
  store double %22, ptr %3, align 8, !tbaa !5
  ret void
}

declare void @llvm.memcpy.p0.p0.i64(ptr noalias nocapture writeonly, ptr noalias nocapture readonly, i64, i1 immarg) #6

declare double @llvm.fmuladd.f64(double, double, double) #7

define internal void @first(ptr noalias nocapture noundef %0, ptr noalias nocapture noundef readonly %1, ptr noalias nocapture noundef readonly %2, ptr noalias nocapture noundef writeonly %3) #5 {
  %5 = load i32, ptr %2, align 4, !tbaa !9
  %6 = sext i32 %5 to i64
  %7 = getelementptr inbounds %struct.First, ptr %0, i64 %6
  %8 = getelementptr inbounds i32, ptr %2, i64 1
  %9 = load i32, ptr %8, align 4, !tbaa !9
  %10 = sext i32 %9 to i64
  %11 = getelementptr inbounds %struct.First, ptr %1, i64 %10
  tail call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 8 dereferenceable(32) %7, ptr noundef nonnull align 8 dereferenceable(32) %11, i64 32, i1 false), !tbaa.struct !25
  %12 = getelementptr inbounds %struct.First, ptr %0, i64 0, i32 1
  %13 = load double, ptr %12, align 8, !tbaa !5
  %14 = getelementptr inbounds %struct.First, ptr %0, i64 0, i32 1, i64 1
  %15 = load double, ptr %14, align 8, !tbaa !5
  %16 = tail call double @llvm.fmuladd.f64(double %15, double 2.000000e+00, double %13)
  %17 = getelementptr inbounds %struct.First, ptr %0, i64 0, i32 1, i64 2
  %18 = load double, ptr %17, align 8, !tbaa !5
  %19 = tail call double @llvm.fmuladd.f64(double %18, double 3.000000e+00, double %16)
  %20 = load i32, ptr %0, align 8, !tbaa !18
  %21 = sitofp i32 %20 to double
  %22 = fadd double %19, %21
  store double %22, ptr %3, align 8, !tbaa !5
  ret void
}

attributes #0 = { nounwind }
attributes #1 = { nounwind noinline }
attributes #2 = { nounwind nocallback willreturn }
attributes #3 = { nounwind nocallback willreturn }
attributes #4 = { nounwind }
attributes #5 = { nounwind noinline willreturn }
attributes #6 = { nounwind nocallback willreturn }
attributes #7 = { nounwind nocallback willreturn }
attributes #8 = { nounwind }


!5 = !{!6, !6, i64 0}
!6 = !{!"double", !7, i64 0}
!7 = !{!"omnipotent char", !8, i64 0}
!8 = !{!"Simple C/C++ TBAA"}
!9 = !{!10, !10, i64 0}
!10 = !{!"int", !7, i64 0}
!11 = !{!12, !10, i64 24}
!12 = !{!"", !7, i64 0, !10, i64 24}
!13 = distinct !{!13, !14, !15}
!14 = !{!"llvm.loop.mustprogress"}
!15 = !{!"llvm.loop.unroll.disable"}
!16 = distinct !{!16, !14, !15}
!17 = distinct !{!17, !14, !15}
!18 = !{!19, !10, i64 0}
!19 = !{!"", !10, i64 0, !7, i64 8}
!20 = distinct !{!20, !14, !15}
!21 = distinct !{!21, !14, !15}
!22 = distinct !{!22, !14, !15}
!23 = !{i64 0, i64 24, !24, i64 24, i64 4, !9}
!24 = !{!7, !7, i64 0}
!25 = !{i64 0, i64 4, !9, i64 8, i64 24, !24}
