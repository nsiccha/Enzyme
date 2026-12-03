; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify" -S | %lli -; fi

; A noinline publisher checks its output record and data destinations for
; overlap and integer-address overflow before writing x*x and x. Type-based
; alias metadata marks the saved addresses as integers. Reverse must preserve
; the checks and differentiate the writes: main asserts loss(2) == 6 and dloss(2) == 5.

source_filename = "address_checks.cpp"
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-linux-gnu"

%struct.span = type { i64, i64 }
%struct.output_record = type { double, ptr, i64, i64 }

@.str = private unnamed_addr constant [17 x i8] c"loss(2.0) == 6.0\00", align 1
@.str.1 = private unnamed_addr constant [19 x i8] c"address_checks.cpp\00", align 1
@__PRETTY_FUNCTION__.main = private unnamed_addr constant [11 x i8] c"int main()\00", align 1
@.str.2 = private unnamed_addr constant [23 x i8] c"derivative(2.0) == 5.0\00", align 1
@.str.3 = private unnamed_addr constant [36 x i8] c"record pointer overlap check passed\00", align 1

; Function Attrs: mustprogress nofree noinline norecurse nosync nounwind memory(write, argmem: readwrite, inaccessiblemem: none) uwtable
define dso_local i32 @publish(double noundef %0, ptr noundef %1) local_unnamed_addr #0 {
  %3 = alloca [2 x %struct.span], align 16
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %3) #8
  %4 = ptrtoint ptr %1 to i64
  store i64 %4, ptr %3, align 16, !tbaa !5
  %5 = getelementptr inbounds i8, ptr %3, i64 8
  store i64 32, ptr %5, align 8, !tbaa !10
  %6 = getelementptr inbounds i8, ptr %3, i64 16
  %7 = getelementptr inbounds i8, ptr %1, i64 8
  %8 = load ptr, ptr %7, align 8, !tbaa !11
  %9 = ptrtoint ptr %8 to i64
  store i64 %9, ptr %6, align 16, !tbaa !5
  %10 = getelementptr inbounds i8, ptr %3, i64 24
  store i64 8, ptr %10, align 8, !tbaa !10
  %11 = add i64 %4, 32
  %12 = getelementptr inbounds i8, ptr %3, i64 16
  br label %13

13:                                               ; preds = %2, %33
  %14 = phi i1 [ true, %2 ], [ false, %33 ]
  %15 = phi ptr [ %3, %2 ], [ %12, %33 ]
  %16 = phi i64 [ 0, %2 ], [ 1, %33 ]
  %17 = getelementptr inbounds i8, ptr %15, i64 8
  %18 = load i64, ptr %17, align 8, !tbaa !10
  %19 = load i64, ptr %15, align 16, !tbaa !5
  %20 = xor i64 %19, -1
  %21 = icmp ugt i64 %18, %20
  br i1 %21, label %41, label %22

22:                                               ; preds = %13
  %23 = icmp ne i64 %18, 0
  %24 = icmp ult i64 %19, %11
  %25 = and i1 %23, %24
  %26 = add i64 %19, %18
  %27 = icmp ugt i64 %26, %4
  %28 = and i1 %25, %27
  br label %29

29:                                               ; preds = %22, %32
  %30 = phi i64 [ 1, %32 ], [ 0, %22 ]
  %31 = icmp ult i64 %30, %16
  br i1 %31, label %32, label %33

32:                                               ; preds = %29
  br i1 %28, label %41, label %29, !llvm.loop !16

33:                                               ; preds = %29
  br i1 %14, label %13, label %34, !llvm.loop !19

34:                                               ; preds = %33
  %35 = getelementptr inbounds i8, ptr %1, i64 16
  %36 = load i64, ptr %35, align 8, !tbaa !20
  %37 = icmp slt i64 %36, 1
  br i1 %37, label %41, label %38

38:                                               ; preds = %34
  %39 = fmul double %0, %0
  store double %39, ptr %1, align 8, !tbaa !21
  store double %0, ptr %8, align 8, !tbaa !22
  %40 = getelementptr inbounds i8, ptr %1, i64 24
  store i64 1, ptr %40, align 8, !tbaa !23
  br label %41

41:                                               ; preds = %13, %32, %34, %38
  %42 = phi i32 [ 0, %38 ], [ 1, %34 ], [ 1, %32 ], [ 1, %13 ]
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %3) #8
  ret i32 %42
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.start.p0(i64 immarg, ptr nocapture) #1

; Function Attrs: mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.end.p0(i64 immarg, ptr nocapture) #1

; Function Attrs: mustprogress uwtable
define dso_local double @derivative(double noundef %0) local_unnamed_addr #2 {
  %2 = tail call double (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @_ZL4lossd, double noundef %0)
  ret double %2
}

declare double @__enzyme_autodiff(ptr noundef, ...) local_unnamed_addr #3

; Function Attrs: mustprogress nofree norecurse nosync nounwind memory(write, inaccessiblemem: none) uwtable
define internal noundef double @_ZL4lossd(double noundef %0) #4 {
  %2 = alloca double, align 8
  %3 = alloca %struct.output_record, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %2) #8
  store double 0.000000e+00, ptr %2, align 8, !tbaa !22
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %3) #8
  store double 0.000000e+00, ptr %3, align 8, !tbaa !21
  %4 = getelementptr inbounds i8, ptr %3, i64 8
  store ptr %2, ptr %4, align 8, !tbaa !11
  %5 = getelementptr inbounds i8, ptr %3, i64 16
  store i64 1, ptr %5, align 8, !tbaa !20
  %6 = getelementptr inbounds i8, ptr %3, i64 24
  store i64 0, ptr %6, align 8, !tbaa !23
  %7 = call i32 @publish(double noundef %0, ptr noundef nonnull %3)
  %8 = icmp eq i32 %7, 0
  %9 = load double, ptr %3, align 8
  %10 = load double, ptr %2, align 8
  %11 = fadd double %9, %10
  %12 = select i1 %8, double %11, double -1.000000e+300
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %3) #8
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %2) #8
  ret double %12
}

; Function Attrs: mustprogress norecurse uwtable
define dso_local noundef i32 @main() local_unnamed_addr #5 {
  %1 = alloca double, align 8
  %2 = alloca %struct.output_record, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %1) #8
  store double 0.000000e+00, ptr %1, align 8, !tbaa !22
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %2) #8
  store double 0.000000e+00, ptr %2, align 8, !tbaa !21
  %3 = getelementptr inbounds i8, ptr %2, i64 8
  store ptr %1, ptr %3, align 8, !tbaa !11
  %4 = getelementptr inbounds i8, ptr %2, i64 16
  store i64 1, ptr %4, align 8, !tbaa !20
  %5 = getelementptr inbounds i8, ptr %2, i64 24
  store i64 0, ptr %5, align 8, !tbaa !23
  %6 = call i32 @publish(double noundef 2.000000e+00, ptr noundef nonnull %2)
  %7 = icmp eq i32 %6, 0
  %8 = load double, ptr %2, align 8
  %9 = load double, ptr %1, align 8
  %10 = fadd double %8, %9
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %2) #8
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %1) #8
  %11 = fcmp oeq double %10, 6.000000e+00
  %12 = select i1 %7, i1 %11, i1 false
  br i1 %12, label %14, label %13

13:                                               ; preds = %0
  call void @__assert_fail(ptr noundef nonnull @.str, ptr noundef nonnull @.str.1, i32 noundef 37, ptr noundef nonnull @__PRETTY_FUNCTION__.main) #9
  unreachable

14:                                               ; preds = %0
  %15 = call double (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @_ZL4lossd, double noundef 2.000000e+00)
  %16 = fcmp oeq double %15, 5.000000e+00
  br i1 %16, label %18, label %17

17:                                               ; preds = %14
  call void @__assert_fail(ptr noundef nonnull @.str.2, ptr noundef nonnull @.str.1, i32 noundef 39, ptr noundef nonnull @__PRETTY_FUNCTION__.main) #9
  unreachable

18:                                               ; preds = %14
  %19 = call i32 @puts(ptr noundef nonnull dereferenceable(1) @.str.3)
  ret i32 0
}

; Function Attrs: cold noreturn nounwind
declare void @__assert_fail(ptr noundef, ptr noundef, i32 noundef, ptr noundef) local_unnamed_addr #6

; Function Attrs: nofree nounwind
declare noundef i32 @puts(ptr noundef readonly nocapture) local_unnamed_addr #7

attributes #0 = { mustprogress nofree noinline norecurse nosync nounwind memory(write, argmem: readwrite, inaccessiblemem: none) uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #1 = { mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
attributes #2 = { mustprogress uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #3 = { "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #4 = { mustprogress nofree norecurse nosync nounwind memory(write, inaccessiblemem: none) uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #5 = { mustprogress norecurse uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #6 = { cold noreturn nounwind "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #7 = { nofree nounwind "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #8 = { nounwind }
attributes #9 = { cold noreturn nounwind }

!llvm.module.flags = !{!0, !1, !2, !3}
!llvm.ident = !{!4}

!0 = !{i32 1, !"wchar_size", i32 4}
!1 = !{i32 8, !"PIC Level", i32 2}
!2 = !{i32 7, !"PIE Level", i32 2}
!3 = !{i32 7, !"uwtable", i32 2}
!4 = !{!"Ubuntu clang version 21.1.8 (6ubuntu1)"}
!5 = !{!6, !7, i64 0}
!6 = !{!"_ZTS4span", !7, i64 0, !7, i64 8}
!7 = !{!"long", !8, i64 0}
!8 = !{!"omnipotent char", !9, i64 0}
!9 = !{!"Simple C++ TBAA"}
!10 = !{!6, !7, i64 8}
!11 = !{!12, !14, i64 8}
!12 = !{!"_ZTS13output_record", !13, i64 0, !14, i64 8, !7, i64 16, !7, i64 24}
!13 = !{!"double", !8, i64 0}
!14 = !{!"p1 double", !15, i64 0}
!15 = !{!"any pointer", !8, i64 0}
!16 = distinct !{!16, !17, !18}
!17 = !{!"llvm.loop.mustprogress"}
!18 = !{!"llvm.loop.unroll.disable"}
!19 = distinct !{!19, !17, !18}
!20 = !{!12, !7, i64 16}
!21 = !{!12, !13, i64 0}
!22 = !{!13, !13, i64 0}
!23 = !{!12, !7, i64 24}
