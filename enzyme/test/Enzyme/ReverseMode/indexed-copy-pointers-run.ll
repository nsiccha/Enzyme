; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -S -o %t && %lli %t; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %t -passes="default<O2>" -S -o %t.opt && %lli %t.opt; fi

; A copy of records with pointers and numbers that TBAA does not name. Reverse
; must copy the shadows of the pointers also where it sees the numbers.
; Made from this C program with clang -O2 -fno-vectorize -fno-slp-vectorize
; -fno-unroll-loops:
;
;   /* Records with two pointers and two numbers. clang names only the integer behind them. */
;   extern int enzyme_dup, enzyme_const; void __enzyme_autodiff(void*,...);
;   typedef struct { double* p[2]; double v[2]; int id; } Int;
;   typedef struct { double v[2]; double* p[2]; long id; } Long;
;   #define COPY(T, NAME) \
;     __attribute__((noinline)) static void NAME(const T* restrict in, T* restrict a, const int* restrict at, int m, double* restrict o) { \
;       for (int i = 0; i < m; i++) a[at[i]] = in[at[i + 2]]; \
;       *o = a[0].p[0][0] * a[0].p[1][0] * a[0].v[0] * a[0].v[1] * a[0].id; \
;     } \
;     __attribute__((noinline)) static void NAME##_set(T* s, double* p, double* q, double v) { s->p[0] = p; s->p[1] = q; s->v[0] = s->v[1] = v; s->id = 1; } \
;     __attribute__((noinline)) static int NAME##_test(const int* at) { \
;       T in[2] = {0}, din[2] = {0}, a[2] = {0}, da[2] = {0}; double x[2] = {3, 4}, dx[2] = {0}, t[2] = {1, 1}, dt[2] = {0}, o = 0, d = 1; \
;       for (int k = 0; k < 2; k++) { \
;         NAME##_set(&in[k], &x[0], &x[1], 2 - k); NAME##_set(&din[k], &dx[0], &dx[1], 0); \
;         /* These pointers are valid, so that a lost shadow gives a wrong result and no crash. */ \
;         NAME##_set(&a[k], &t[0], &t[1], 1); NAME##_set(&da[k], &dt[0], &dt[1], 0); \
;       } \
;       __enzyme_autodiff((void*)NAME, enzyme_dup, in, din, enzyme_dup, a, da, enzyme_const, at, enzyme_const, 2, enzyme_dup, &o, &d); \
;       return o != 48 || dx[0] != 16 || dx[1] != 12 || dt[0] != 0 || dt[1] != 0; \
;     }
;   COPY(Int, with_int)
;   COPY(Long, with_long)
;   int at[4] = {0, 1, 0, 1};
;   int main(void) {
;     if (with_int_test(at)) return 1;
;     if (with_long_test(at)) return 2;
;     return 0;
;   }

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

%struct.Int = type { [2 x ptr], [2 x double], i32 }
%struct.Long = type { [2 x double], [2 x ptr], i64 }

@at = dso_local global [4 x i32] [i32 0, i32 1, i32 0, i32 1], align 16
@enzyme_dup = external local_unnamed_addr global i32, align 4
@enzyme_const = external local_unnamed_addr global i32, align 4
@__const.with_long_test.x = private unnamed_addr constant [2 x double] [double 3.000000e+00, double 4.000000e+00], align 16
@__const.with_long_test.t = private unnamed_addr constant [2 x double] [double 1.000000e+00, double 1.000000e+00], align 16

define dso_local i32 @main() local_unnamed_addr #0 {
  %1 = tail call fastcc i32 @with_int_test()
  %2 = icmp eq i32 %1, 0
  br i1 %2, label %3, label %7

3:                                                ; preds = %0
  %4 = tail call fastcc i32 @with_long_test()
  %5 = icmp eq i32 %4, 0
  %6 = select i1 %5, i32 0, i32 2
  br label %7

7:                                                ; preds = %3, %0
  %8 = phi i32 [ 1, %0 ], [ %6, %3 ]
  ret i32 %8
}

define internal fastcc i32 @with_int_test() unnamed_addr #1 {
  %1 = alloca [2 x %struct.Int], align 16
  %2 = alloca [2 x %struct.Int], align 16
  %3 = alloca [2 x %struct.Int], align 16
  %4 = alloca [2 x %struct.Int], align 16
  %5 = alloca [2 x double], align 16
  %6 = alloca [2 x double], align 16
  %7 = alloca [2 x double], align 16
  %8 = alloca [2 x double], align 16
  %9 = alloca double, align 8
  %10 = alloca double, align 8
  call void @llvm.lifetime.start.p0(i64 80, ptr nonnull %1) #8
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(80) %1, i8 0, i64 80, i1 false)
  call void @llvm.lifetime.start.p0(i64 80, ptr nonnull %2) #8
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(80) %2, i8 0, i64 80, i1 false)
  call void @llvm.lifetime.start.p0(i64 80, ptr nonnull %3) #8
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(80) %3, i8 0, i64 80, i1 false)
  call void @llvm.lifetime.start.p0(i64 80, ptr nonnull %4) #8
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(80) %4, i8 0, i64 80, i1 false)
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %5) #8
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(16) %5, ptr noundef nonnull align 16 dereferenceable(16) @__const.with_long_test.x, i64 16, i1 false)
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %6) #8
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(16) %6, i8 0, i64 16, i1 false)
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %7) #8
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(16) %7, ptr noundef nonnull align 16 dereferenceable(16) @__const.with_long_test.t, i64 16, i1 false)
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %8) #8
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(16) %8, i8 0, i64 16, i1 false)
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %9) #8
  store double 0.000000e+00, ptr %9, align 8, !tbaa !5
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %10) #8
  store double 1.000000e+00, ptr %10, align 8, !tbaa !5
  %11 = getelementptr inbounds [2 x double], ptr %5, i64 0, i64 1
  %12 = getelementptr inbounds [2 x double], ptr %6, i64 0, i64 1
  %13 = getelementptr inbounds [2 x double], ptr %7, i64 0, i64 1
  %14 = getelementptr inbounds [2 x double], ptr %8, i64 0, i64 1
  br label %33

15:                                               ; preds = %33
  %16 = load i32, ptr @enzyme_dup, align 4, !tbaa !9
  %17 = load i32, ptr @enzyme_const, align 4, !tbaa !9
  call void (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @with_int, i32 noundef %16, ptr noundef nonnull %1, ptr noundef nonnull %2, i32 noundef %16, ptr noundef nonnull %3, ptr noundef nonnull %4, i32 noundef %17, ptr noundef nonnull @at, i32 noundef %17, i32 noundef 2, i32 noundef %16, ptr noundef nonnull %9, ptr noundef nonnull %10) #8
  %18 = load double, ptr %9, align 8, !tbaa !5
  %19 = fcmp une double %18, 4.800000e+01
  %20 = load double, ptr %6, align 16
  %21 = fcmp une double %20, 1.600000e+01
  %22 = select i1 %19, i1 true, i1 %21
  %23 = load double, ptr %12, align 8
  %24 = fcmp une double %23, 1.200000e+01
  %25 = select i1 %22, i1 true, i1 %24
  %26 = load double, ptr %8, align 16
  %27 = fcmp une double %26, 0.000000e+00
  %28 = select i1 %25, i1 true, i1 %27
  %29 = load double, ptr %14, align 8
  %30 = fcmp une double %29, 0.000000e+00
  %31 = select i1 %28, i1 true, i1 %30
  %32 = zext i1 %31 to i32
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %10) #8
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %9) #8
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %8) #8
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %7) #8
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %6) #8
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %5) #8
  call void @llvm.lifetime.end.p0(i64 80, ptr nonnull %4) #8
  call void @llvm.lifetime.end.p0(i64 80, ptr nonnull %3) #8
  call void @llvm.lifetime.end.p0(i64 80, ptr nonnull %2) #8
  call void @llvm.lifetime.end.p0(i64 80, ptr nonnull %1) #8
  ret i32 %32

33:                                               ; preds = %0, %33
  %34 = phi i1 [ true, %0 ], [ false, %33 ]
  %35 = phi i64 [ 0, %0 ], [ 1, %33 ]
  %36 = getelementptr inbounds [2 x %struct.Int], ptr %1, i64 0, i64 %35
  %37 = trunc i64 %35 to i32
  %38 = sub nuw nsw i32 2, %37
  %39 = sitofp i32 %38 to double
  call fastcc void @with_int_set(ptr noundef nonnull %36, ptr noundef nonnull %5, ptr noundef nonnull %11, double noundef %39)
  %40 = getelementptr inbounds [2 x %struct.Int], ptr %2, i64 0, i64 %35
  call fastcc void @with_int_set(ptr noundef nonnull %40, ptr noundef nonnull %6, ptr noundef nonnull %12, double noundef 0.000000e+00)
  %41 = getelementptr inbounds [2 x %struct.Int], ptr %3, i64 0, i64 %35
  call fastcc void @with_int_set(ptr noundef nonnull %41, ptr noundef nonnull %7, ptr noundef nonnull %13, double noundef 1.000000e+00)
  %42 = getelementptr inbounds [2 x %struct.Int], ptr %4, i64 0, i64 %35
  call fastcc void @with_int_set(ptr noundef nonnull %42, ptr noundef nonnull %8, ptr noundef nonnull %14, double noundef 0.000000e+00)
  br i1 %34, label %33, label %15, !llvm.loop !11
}

define internal fastcc i32 @with_long_test() unnamed_addr #1 {
  %1 = alloca [2 x %struct.Long], align 16
  %2 = alloca [2 x %struct.Long], align 16
  %3 = alloca [2 x %struct.Long], align 16
  %4 = alloca [2 x %struct.Long], align 16
  %5 = alloca [2 x double], align 16
  %6 = alloca [2 x double], align 16
  %7 = alloca [2 x double], align 16
  %8 = alloca [2 x double], align 16
  %9 = alloca double, align 8
  %10 = alloca double, align 8
  call void @llvm.lifetime.start.p0(i64 80, ptr nonnull %1) #8
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(80) %1, i8 0, i64 80, i1 false)
  call void @llvm.lifetime.start.p0(i64 80, ptr nonnull %2) #8
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(80) %2, i8 0, i64 80, i1 false)
  call void @llvm.lifetime.start.p0(i64 80, ptr nonnull %3) #8
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(80) %3, i8 0, i64 80, i1 false)
  call void @llvm.lifetime.start.p0(i64 80, ptr nonnull %4) #8
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(80) %4, i8 0, i64 80, i1 false)
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %5) #8
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(16) %5, ptr noundef nonnull align 16 dereferenceable(16) @__const.with_long_test.x, i64 16, i1 false)
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %6) #8
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(16) %6, i8 0, i64 16, i1 false)
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %7) #8
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(16) %7, ptr noundef nonnull align 16 dereferenceable(16) @__const.with_long_test.t, i64 16, i1 false)
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %8) #8
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(16) %8, i8 0, i64 16, i1 false)
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %9) #8
  store double 0.000000e+00, ptr %9, align 8, !tbaa !5
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %10) #8
  store double 1.000000e+00, ptr %10, align 8, !tbaa !5
  %11 = getelementptr inbounds [2 x double], ptr %5, i64 0, i64 1
  %12 = getelementptr inbounds [2 x double], ptr %6, i64 0, i64 1
  %13 = getelementptr inbounds [2 x double], ptr %7, i64 0, i64 1
  %14 = getelementptr inbounds [2 x double], ptr %8, i64 0, i64 1
  br label %33

15:                                               ; preds = %33
  %16 = load i32, ptr @enzyme_dup, align 4, !tbaa !9
  %17 = load i32, ptr @enzyme_const, align 4, !tbaa !9
  call void (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @with_long, i32 noundef %16, ptr noundef nonnull %1, ptr noundef nonnull %2, i32 noundef %16, ptr noundef nonnull %3, ptr noundef nonnull %4, i32 noundef %17, ptr noundef nonnull @at, i32 noundef %17, i32 noundef 2, i32 noundef %16, ptr noundef nonnull %9, ptr noundef nonnull %10) #8
  %18 = load double, ptr %9, align 8, !tbaa !5
  %19 = fcmp une double %18, 4.800000e+01
  %20 = load double, ptr %6, align 16
  %21 = fcmp une double %20, 1.600000e+01
  %22 = select i1 %19, i1 true, i1 %21
  %23 = load double, ptr %12, align 8
  %24 = fcmp une double %23, 1.200000e+01
  %25 = select i1 %22, i1 true, i1 %24
  %26 = load double, ptr %8, align 16
  %27 = fcmp une double %26, 0.000000e+00
  %28 = select i1 %25, i1 true, i1 %27
  %29 = load double, ptr %14, align 8
  %30 = fcmp une double %29, 0.000000e+00
  %31 = select i1 %28, i1 true, i1 %30
  %32 = zext i1 %31 to i32
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %10) #8
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %9) #8
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %8) #8
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %7) #8
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %6) #8
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %5) #8
  call void @llvm.lifetime.end.p0(i64 80, ptr nonnull %4) #8
  call void @llvm.lifetime.end.p0(i64 80, ptr nonnull %3) #8
  call void @llvm.lifetime.end.p0(i64 80, ptr nonnull %2) #8
  call void @llvm.lifetime.end.p0(i64 80, ptr nonnull %1) #8
  ret i32 %32

33:                                               ; preds = %0, %33
  %34 = phi i1 [ true, %0 ], [ false, %33 ]
  %35 = phi i64 [ 0, %0 ], [ 1, %33 ]
  %36 = getelementptr inbounds [2 x %struct.Long], ptr %1, i64 0, i64 %35
  %37 = trunc i64 %35 to i32
  %38 = sub nuw nsw i32 2, %37
  %39 = sitofp i32 %38 to double
  call fastcc void @with_long_set(ptr noundef nonnull %36, ptr noundef nonnull %5, ptr noundef nonnull %11, double noundef %39)
  %40 = getelementptr inbounds [2 x %struct.Long], ptr %2, i64 0, i64 %35
  call fastcc void @with_long_set(ptr noundef nonnull %40, ptr noundef nonnull %6, ptr noundef nonnull %12, double noundef 0.000000e+00)
  %41 = getelementptr inbounds [2 x %struct.Long], ptr %3, i64 0, i64 %35
  call fastcc void @with_long_set(ptr noundef nonnull %41, ptr noundef nonnull %7, ptr noundef nonnull %13, double noundef 1.000000e+00)
  %42 = getelementptr inbounds [2 x %struct.Long], ptr %4, i64 0, i64 %35
  call fastcc void @with_long_set(ptr noundef nonnull %42, ptr noundef nonnull %8, ptr noundef nonnull %14, double noundef 0.000000e+00)
  br i1 %34, label %33, label %15, !llvm.loop !14
}

declare void @llvm.lifetime.start.p0(i64 immarg, ptr nocapture) #2

declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg) #3

declare void @llvm.memcpy.p0.p0.i64(ptr noalias nocapture writeonly, ptr noalias nocapture readonly, i64, i1 immarg) #4

define internal fastcc void @with_int_set(ptr nocapture noundef writeonly %0, ptr noundef %1, ptr noundef %2, double noundef %3) unnamed_addr #5 {
  store ptr %1, ptr %0, align 8, !tbaa !15
  %5 = getelementptr inbounds [2 x ptr], ptr %0, i64 0, i64 1
  store ptr %2, ptr %5, align 8, !tbaa !15
  %6 = getelementptr inbounds %struct.Int, ptr %0, i64 0, i32 1
  %7 = getelementptr inbounds %struct.Int, ptr %0, i64 0, i32 1, i64 1
  store double %3, ptr %7, align 8, !tbaa !5
  store double %3, ptr %6, align 8, !tbaa !5
  %8 = getelementptr inbounds %struct.Int, ptr %0, i64 0, i32 2
  store i32 1, ptr %8, align 8, !tbaa !17
  ret void
}

declare void @llvm.lifetime.end.p0(i64 immarg, ptr nocapture) #2

declare void @__enzyme_autodiff(ptr noundef, ...) local_unnamed_addr #6

define internal void @with_int(ptr noalias nocapture noundef readonly %0, ptr noalias nocapture noundef %1, ptr noalias nocapture noundef readonly %2, i32 noundef %3, ptr noalias nocapture noundef writeonly %4) #7 {
  %6 = icmp sgt i32 %3, 0
  br i1 %6, label %7, label %9

7:                                                ; preds = %5
  %8 = zext i32 %3 to i64
  br label %26

9:                                                ; preds = %26, %5
  %10 = load ptr, ptr %1, align 8, !tbaa !15
  %11 = load double, ptr %10, align 8, !tbaa !5
  %12 = getelementptr inbounds [2 x ptr], ptr %1, i64 0, i64 1
  %13 = load ptr, ptr %12, align 8, !tbaa !15
  %14 = load double, ptr %13, align 8, !tbaa !5
  %15 = fmul double %11, %14
  %16 = getelementptr inbounds %struct.Int, ptr %1, i64 0, i32 1
  %17 = load double, ptr %16, align 8, !tbaa !5
  %18 = fmul double %15, %17
  %19 = getelementptr inbounds %struct.Int, ptr %1, i64 0, i32 1, i64 1
  %20 = load double, ptr %19, align 8, !tbaa !5
  %21 = fmul double %18, %20
  %22 = getelementptr inbounds %struct.Int, ptr %1, i64 0, i32 2
  %23 = load i32, ptr %22, align 8, !tbaa !17
  %24 = sitofp i32 %23 to double
  %25 = fmul double %21, %24
  store double %25, ptr %4, align 8, !tbaa !5
  ret void

26:                                               ; preds = %7, %26
  %27 = phi i64 [ 0, %7 ], [ %36, %26 ]
  %28 = getelementptr inbounds i32, ptr %2, i64 %27
  %29 = load i32, ptr %28, align 4, !tbaa !9
  %30 = sext i32 %29 to i64
  %31 = getelementptr inbounds %struct.Int, ptr %1, i64 %30
  %32 = getelementptr i32, ptr %28, i64 2
  %33 = load i32, ptr %32, align 4, !tbaa !9
  %34 = sext i32 %33 to i64
  %35 = getelementptr inbounds %struct.Int, ptr %0, i64 %34
  tail call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 8 dereferenceable(40) %31, ptr noundef nonnull align 8 dereferenceable(40) %35, i64 40, i1 false), !tbaa.struct !19
  %36 = add nuw nsw i64 %27, 1
  %37 = icmp eq i64 %36, %8
  br i1 %37, label %9, label %26, !llvm.loop !21
}

define internal fastcc void @with_long_set(ptr nocapture noundef writeonly %0, ptr noundef %1, ptr noundef %2, double noundef %3) unnamed_addr #5 {
  %5 = getelementptr inbounds %struct.Long, ptr %0, i64 0, i32 1
  store ptr %1, ptr %5, align 8, !tbaa !15
  %6 = getelementptr inbounds %struct.Long, ptr %0, i64 0, i32 1, i64 1
  store ptr %2, ptr %6, align 8, !tbaa !15
  %7 = getelementptr inbounds [2 x double], ptr %0, i64 0, i64 1
  store double %3, ptr %7, align 8, !tbaa !5
  store double %3, ptr %0, align 8, !tbaa !5
  %8 = getelementptr inbounds %struct.Long, ptr %0, i64 0, i32 2
  store i64 1, ptr %8, align 8, !tbaa !22
  ret void
}

define internal void @with_long(ptr noalias nocapture noundef readonly %0, ptr noalias nocapture noundef %1, ptr noalias nocapture noundef readonly %2, i32 noundef %3, ptr noalias nocapture noundef writeonly %4) #7 {
  %6 = icmp sgt i32 %3, 0
  br i1 %6, label %7, label %9

7:                                                ; preds = %5
  %8 = zext i32 %3 to i64
  br label %26

9:                                                ; preds = %26, %5
  %10 = getelementptr inbounds %struct.Long, ptr %1, i64 0, i32 1
  %11 = load ptr, ptr %10, align 8, !tbaa !15
  %12 = load double, ptr %11, align 8, !tbaa !5
  %13 = getelementptr inbounds %struct.Long, ptr %1, i64 0, i32 1, i64 1
  %14 = load ptr, ptr %13, align 8, !tbaa !15
  %15 = load double, ptr %14, align 8, !tbaa !5
  %16 = fmul double %12, %15
  %17 = load double, ptr %1, align 8, !tbaa !5
  %18 = fmul double %16, %17
  %19 = getelementptr inbounds [2 x double], ptr %1, i64 0, i64 1
  %20 = load double, ptr %19, align 8, !tbaa !5
  %21 = fmul double %18, %20
  %22 = getelementptr inbounds %struct.Long, ptr %1, i64 0, i32 2
  %23 = load i64, ptr %22, align 8, !tbaa !22
  %24 = sitofp i64 %23 to double
  %25 = fmul double %21, %24
  store double %25, ptr %4, align 8, !tbaa !5
  ret void

26:                                               ; preds = %7, %26
  %27 = phi i64 [ 0, %7 ], [ %36, %26 ]
  %28 = getelementptr inbounds i32, ptr %2, i64 %27
  %29 = load i32, ptr %28, align 4, !tbaa !9
  %30 = sext i32 %29 to i64
  %31 = getelementptr inbounds %struct.Long, ptr %1, i64 %30
  %32 = getelementptr i32, ptr %28, i64 2
  %33 = load i32, ptr %32, align 4, !tbaa !9
  %34 = sext i32 %33 to i64
  %35 = getelementptr inbounds %struct.Long, ptr %0, i64 %34
  tail call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 8 dereferenceable(40) %31, ptr noundef nonnull align 8 dereferenceable(40) %35, i64 40, i1 false), !tbaa.struct !25
  %36 = add nuw nsw i64 %27, 1
  %37 = icmp eq i64 %36, %8
  br i1 %37, label %9, label %26, !llvm.loop !27
}

attributes #0 = { nounwind }
attributes #1 = { nounwind noinline }
attributes #2 = { nounwind nocallback willreturn }
attributes #3 = { nounwind nocallback willreturn }
attributes #4 = { nounwind nocallback willreturn }
attributes #5 = { nounwind noinline willreturn }
attributes #6 = { nounwind }
attributes #7 = { nounwind noinline }
attributes #8 = { nounwind }


!5 = !{!6, !6, i64 0}
!6 = !{!"double", !7, i64 0}
!7 = !{!"omnipotent char", !8, i64 0}
!8 = !{!"Simple C/C++ TBAA"}
!9 = !{!10, !10, i64 0}
!10 = !{!"int", !7, i64 0}
!11 = distinct !{!11, !12, !13}
!12 = !{!"llvm.loop.mustprogress"}
!13 = !{!"llvm.loop.unroll.disable"}
!14 = distinct !{!14, !12, !13}
!15 = !{!16, !16, i64 0}
!16 = !{!"any pointer", !7, i64 0}
!17 = !{!18, !10, i64 32}
!18 = !{!"", !7, i64 0, !7, i64 16, !10, i64 32}
!19 = !{i64 0, i64 16, !20, i64 16, i64 16, !20, i64 32, i64 4, !9}
!20 = !{!7, !7, i64 0}
!21 = distinct !{!21, !12, !13}
!22 = !{!23, !24, i64 32}
!23 = !{!"", !7, i64 0, !7, i64 16, !24, i64 32}
!24 = !{!"long", !7, i64 0}
!25 = !{i64 0, i64 16, !20, i64 16, i64 16, !20, i64 32, i64 8, !26}
!26 = !{!24, !24, i64 0}
!27 = distinct !{!27, !12, !13}
