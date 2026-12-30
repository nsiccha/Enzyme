; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -S -o %t && %lli %t; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %t -passes="default<O2>" -S -o %t.opt && %lli %t.opt; fi

; A copy of records that keep a number or a pointer in plain bytes. One of
; them is read as a number at a constant index, but the copied ones hold
; pointers, so Enzyme has to copy the shadow of the whole record.
; Made from this C program with clang -O2 -fno-vectorize -fno-slp-vectorize
; -fno-unroll-loops:
;
;   /* A small register machine. A register holds a number or a pointer to numbers, as its kind says. */
;   extern int enzyme_dup, enzyme_const; void __enzyme_autodiff(void*,...);
;   void* memset(void*,int,unsigned long);
;   typedef struct { _Alignas(8) char data[8]; long kind; } Value;
;   #define NUM(v) (*(double*)(v).data)
;   #define ARR(v) (*(const double**)(v).data)
;   typedef struct { int op, a, b, c; } Ins;
;   enum { ARG, INDEX, MUL, ADD };
;   __attribute__((noinline)) static void run(const Ins* restrict code, int n, Value* restrict regs, const Value* restrict args, double* restrict out) {
;     for (int i = 0; i < n; i++) {
;       Ins I = code[i];
;       switch (I.op) {
;         case ARG:   regs[I.a] = args[I.b]; break;
;         case INDEX: NUM(regs[I.a]) = ARR(regs[I.b])[I.c]; regs[I.a].kind = 0; break;
;         case MUL:   NUM(regs[I.a]) = NUM(regs[I.b]) * NUM(regs[I.c]); regs[I.a].kind = 0; break;
;         case ADD:   NUM(regs[I.a]) = NUM(regs[I.b]) + NUM(regs[I.c]); regs[I.a].kind = 0; break;
;       }
;     }
;     *out = NUM(regs[0]);
;   }
;   /* y[1] * x[0] + x[1] */
;   static Ins code[] = {{ARG, 1, 0, 0}, {ARG, 2, 1, 0}, {INDEX, 3, 1, 0}, {INDEX, 4, 2, 1}, {MUL, 5, 3, 4}, {INDEX, 6, 1, 1}, {ADD, 0, 5, 6}};
;   int slot[2] = {0, 1};
;   __attribute__((noinline)) static void set(Value* v, const double* p) { ARR(*v) = p; v->kind = 1; }
;   int main(void) {
;     double x[2] = {2, 3}, y[2] = {5, 7}, dx[2] = {0}, dy[2] = {0}, o = 0, d = 1;
;     Value args[2], dargs[2], regs[8], dregs[8];
;     memset(regs, 0, sizeof regs); memset(dregs, 0, sizeof dregs); memset(dargs, 0, sizeof dargs);
;     set(&args[slot[0]], x); set(&args[slot[1]], y); set(&dargs[slot[0]], dx); set(&dargs[slot[1]], dy);
;     __enzyme_autodiff((void*)run, enzyme_const, code, enzyme_const, 7, enzyme_dup, regs, dregs, enzyme_dup, args, dargs, enzyme_dup, &o, &d);
;     if (dx[0] != 7 || dx[1] != 1 || dy[0] != 0 || dy[1] != 2) return 1;
;     return 0;
;   }

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

%struct.Ins = type { i32, i32, i32, i32 }
%struct.Value = type { [8 x i8], i64 }

@slot = dso_local local_unnamed_addr global [2 x i32] [i32 0, i32 1], align 4
@__const.main.x = private unnamed_addr constant [2 x double] [double 2.000000e+00, double 3.000000e+00], align 16
@__const.main.y = private unnamed_addr constant [2 x double] [double 5.000000e+00, double 7.000000e+00], align 16
@enzyme_const = external local_unnamed_addr global i32, align 4
@code = internal global [7 x %struct.Ins] [%struct.Ins { i32 0, i32 1, i32 0, i32 0 }, %struct.Ins { i32 0, i32 2, i32 1, i32 0 }, %struct.Ins { i32 1, i32 3, i32 1, i32 0 }, %struct.Ins { i32 1, i32 4, i32 2, i32 1 }, %struct.Ins { i32 2, i32 5, i32 3, i32 4 }, %struct.Ins { i32 1, i32 6, i32 1, i32 1 }, %struct.Ins { i32 3, i32 0, i32 5, i32 6 }], align 16
@enzyme_dup = external local_unnamed_addr global i32, align 4

define dso_local i32 @main() local_unnamed_addr #0 {
  %1 = alloca [2 x double], align 16
  %2 = alloca [2 x double], align 16
  %3 = alloca [2 x double], align 16
  %4 = alloca [2 x double], align 16
  %5 = alloca double, align 8
  %6 = alloca double, align 8
  %7 = alloca [2 x %struct.Value], align 16
  %8 = alloca [2 x %struct.Value], align 16
  %9 = alloca [8 x %struct.Value], align 16
  %10 = alloca [8 x %struct.Value], align 16
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %1) #7
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(16) %1, ptr noundef nonnull align 16 dereferenceable(16) @__const.main.x, i64 16, i1 false)
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %2) #7
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(16) %2, ptr noundef nonnull align 16 dereferenceable(16) @__const.main.y, i64 16, i1 false)
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %3) #7
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(16) %3, i8 0, i64 16, i1 false)
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %4) #7
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(16) %4, i8 0, i64 16, i1 false)
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %5) #7
  store double 0.000000e+00, ptr %5, align 8, !tbaa !5
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %6) #7
  store double 1.000000e+00, ptr %6, align 8, !tbaa !5
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %7) #7
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %8) #7
  call void @llvm.lifetime.start.p0(i64 128, ptr nonnull %9) #7
  call void @llvm.lifetime.start.p0(i64 128, ptr nonnull %10) #7
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(128) %9, i8 0, i64 128, i1 false)
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(128) %10, i8 0, i64 128, i1 false)
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %8, i8 0, i64 32, i1 false)
  %11 = load i32, ptr @slot, align 4, !tbaa !9
  %12 = sext i32 %11 to i64
  %13 = getelementptr inbounds [2 x %struct.Value], ptr %7, i64 0, i64 %12
  call fastcc void @set(ptr noundef nonnull %13, ptr noundef nonnull %1)
  %14 = load i32, ptr getelementptr inbounds ([2 x i32], ptr @slot, i64 0, i64 1), align 4, !tbaa !9
  %15 = sext i32 %14 to i64
  %16 = getelementptr inbounds [2 x %struct.Value], ptr %7, i64 0, i64 %15
  call fastcc void @set(ptr noundef nonnull %16, ptr noundef nonnull %2)
  %17 = getelementptr inbounds [2 x %struct.Value], ptr %8, i64 0, i64 %12
  call fastcc void @set(ptr noundef nonnull %17, ptr noundef nonnull %3)
  %18 = getelementptr inbounds [2 x %struct.Value], ptr %8, i64 0, i64 %15
  call fastcc void @set(ptr noundef nonnull %18, ptr noundef nonnull %4)
  %19 = load i32, ptr @enzyme_const, align 4, !tbaa !9
  %20 = load i32, ptr @enzyme_dup, align 4, !tbaa !9
  call void (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @run, i32 noundef %19, ptr noundef nonnull @code, i32 noundef %19, i32 noundef 7, i32 noundef %20, ptr noundef nonnull %9, ptr noundef nonnull %10, i32 noundef %20, ptr noundef nonnull %7, ptr noundef nonnull %8, i32 noundef %20, ptr noundef nonnull %5, ptr noundef nonnull %6) #7
  %21 = load double, ptr %3, align 16, !tbaa !5
  %22 = fcmp une double %21, 7.000000e+00
  %23 = getelementptr inbounds [2 x double], ptr %3, i64 0, i64 1
  %24 = load double, ptr %23, align 8
  %25 = fcmp une double %24, 1.000000e+00
  %26 = select i1 %22, i1 true, i1 %25
  %27 = load double, ptr %4, align 16
  %28 = fcmp une double %27, 0.000000e+00
  %29 = select i1 %26, i1 true, i1 %28
  %30 = getelementptr inbounds [2 x double], ptr %4, i64 0, i64 1
  %31 = load double, ptr %30, align 8
  %32 = fcmp une double %31, 2.000000e+00
  %33 = select i1 %29, i1 true, i1 %32
  %34 = zext i1 %33 to i32
  call void @llvm.lifetime.end.p0(i64 128, ptr nonnull %10) #7
  call void @llvm.lifetime.end.p0(i64 128, ptr nonnull %9) #7
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %8) #7
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %7) #7
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %6) #7
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %5) #7
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %4) #7
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %3) #7
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %2) #7
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %1) #7
  ret i32 %34
}

declare void @llvm.lifetime.start.p0(i64 immarg, ptr nocapture) #1

declare void @llvm.memcpy.p0.p0.i64(ptr noalias nocapture writeonly, ptr noalias nocapture readonly, i64, i1 immarg) #2

declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg) #3

define internal fastcc void @set(ptr nocapture noundef writeonly %0, ptr noundef %1) unnamed_addr #4 {
  store ptr %1, ptr %0, align 8, !tbaa !11
  %3 = getelementptr inbounds %struct.Value, ptr %0, i64 0, i32 1
  store i64 1, ptr %3, align 8, !tbaa !13
  ret void
}

declare void @__enzyme_autodiff(ptr noundef, ...) local_unnamed_addr #5

define internal void @run(ptr noalias nocapture noundef readonly %0, i32 noundef %1, ptr noalias nocapture noundef %2, ptr noalias nocapture noundef readonly %3, ptr noalias nocapture noundef writeonly %4) #6 {
  %6 = icmp sgt i32 %1, 0
  br i1 %6, label %7, label %9

7:                                                ; preds = %5
  %8 = zext i32 %1 to i64
  br label %11

9:                                                ; preds = %58, %5
  %10 = load double, ptr %2, align 8, !tbaa !5
  store double %10, ptr %4, align 8, !tbaa !5
  ret void

11:                                               ; preds = %7, %58
  %12 = phi i64 [ 0, %7 ], [ %59, %58 ]
  %13 = getelementptr inbounds %struct.Ins, ptr %0, i64 %12
  %14 = load i32, ptr %13, align 4, !tbaa.struct !16
  %15 = getelementptr inbounds i8, ptr %13, i64 4
  %16 = load i32, ptr %15, align 4, !tbaa.struct !17
  %17 = getelementptr inbounds i8, ptr %13, i64 8
  %18 = load i32, ptr %17, align 4, !tbaa.struct !18
  %19 = getelementptr inbounds i8, ptr %13, i64 12
  %20 = load i32, ptr %19, align 4, !tbaa.struct !19
  switch i32 %14, label %58 [
    i32 0, label %21
    i32 1, label %26
    i32 2, label %36
    i32 3, label %47
  ]

21:                                               ; preds = %11
  %22 = sext i32 %16 to i64
  %23 = getelementptr inbounds %struct.Value, ptr %2, i64 %22
  %24 = sext i32 %18 to i64
  %25 = getelementptr inbounds %struct.Value, ptr %3, i64 %24
  tail call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 8 dereferenceable(16) %23, ptr noundef nonnull align 8 dereferenceable(16) %25, i64 16, i1 false), !tbaa.struct !20
  br label %58

26:                                               ; preds = %11
  %27 = sext i32 %18 to i64
  %28 = getelementptr inbounds %struct.Value, ptr %2, i64 %27
  %29 = load ptr, ptr %28, align 8, !tbaa !11
  %30 = sext i32 %20 to i64
  %31 = getelementptr inbounds double, ptr %29, i64 %30
  %32 = load double, ptr %31, align 8, !tbaa !5
  %33 = sext i32 %16 to i64
  %34 = getelementptr inbounds %struct.Value, ptr %2, i64 %33
  store double %32, ptr %34, align 8, !tbaa !5
  %35 = getelementptr inbounds %struct.Value, ptr %2, i64 %33, i32 1
  store i64 0, ptr %35, align 8, !tbaa !13
  br label %58

36:                                               ; preds = %11
  %37 = sext i32 %18 to i64
  %38 = getelementptr inbounds %struct.Value, ptr %2, i64 %37
  %39 = load double, ptr %38, align 8, !tbaa !5
  %40 = sext i32 %20 to i64
  %41 = getelementptr inbounds %struct.Value, ptr %2, i64 %40
  %42 = load double, ptr %41, align 8, !tbaa !5
  %43 = fmul double %39, %42
  %44 = sext i32 %16 to i64
  %45 = getelementptr inbounds %struct.Value, ptr %2, i64 %44
  store double %43, ptr %45, align 8, !tbaa !5
  %46 = getelementptr inbounds %struct.Value, ptr %2, i64 %44, i32 1
  store i64 0, ptr %46, align 8, !tbaa !13
  br label %58

47:                                               ; preds = %11
  %48 = sext i32 %18 to i64
  %49 = getelementptr inbounds %struct.Value, ptr %2, i64 %48
  %50 = load double, ptr %49, align 8, !tbaa !5
  %51 = sext i32 %20 to i64
  %52 = getelementptr inbounds %struct.Value, ptr %2, i64 %51
  %53 = load double, ptr %52, align 8, !tbaa !5
  %54 = fadd double %50, %53
  %55 = sext i32 %16 to i64
  %56 = getelementptr inbounds %struct.Value, ptr %2, i64 %55
  store double %54, ptr %56, align 8, !tbaa !5
  %57 = getelementptr inbounds %struct.Value, ptr %2, i64 %55, i32 1
  store i64 0, ptr %57, align 8, !tbaa !13
  br label %58

58:                                               ; preds = %11, %47, %36, %26, %21
  %59 = add nuw nsw i64 %12, 1
  %60 = icmp eq i64 %59, %8
  br i1 %60, label %9, label %11, !llvm.loop !23
}

declare void @llvm.lifetime.end.p0(i64 immarg, ptr nocapture) #1

attributes #0 = { nounwind }
attributes #1 = { nounwind nocallback willreturn }
attributes #2 = { nounwind nocallback willreturn }
attributes #3 = { nounwind nocallback willreturn }
attributes #4 = { nounwind noinline willreturn }
attributes #5 = { nounwind }
attributes #6 = { nounwind noinline }
attributes #7 = { nounwind }


!5 = !{!6, !6, i64 0}
!6 = !{!"double", !7, i64 0}
!7 = !{!"omnipotent char", !8, i64 0}
!8 = !{!"Simple C/C++ TBAA"}
!9 = !{!10, !10, i64 0}
!10 = !{!"int", !7, i64 0}
!11 = !{!12, !12, i64 0}
!12 = !{!"any pointer", !7, i64 0}
!13 = !{!14, !15, i64 8}
!14 = !{!"", !7, i64 0, !15, i64 8}
!15 = !{!"long", !7, i64 0}
!16 = !{i64 0, i64 4, !9, i64 4, i64 4, !9, i64 8, i64 4, !9, i64 12, i64 4, !9}
!17 = !{i64 0, i64 4, !9, i64 4, i64 4, !9, i64 8, i64 4, !9}
!18 = !{i64 0, i64 4, !9, i64 4, i64 4, !9}
!19 = !{i64 0, i64 4, !9}
!20 = !{i64 0, i64 8, !21, i64 8, i64 8, !22}
!21 = !{!7, !7, i64 0}
!22 = !{!15, !15, i64 0}
!23 = distinct !{!23, !24, !25}
!24 = !{!"llvm.loop.mustprogress"}
!25 = !{!"llvm.loop.unroll.disable"}
