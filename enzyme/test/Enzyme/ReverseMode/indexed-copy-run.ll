; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S -o %t && %lli %t; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %t -passes="default<O2>" -S -o %t.opt && %lli %t.opt; fi
;
; Both indices of a[i] = b[j] are known only at run time. The copy's
; tbaa.struct describes the last field but leaves the double array untyped.
; Read all four numbers from a[0], with i = 0 and j = 1. Each adjoint
; must reach b[1], also when moving the record and with two directions.
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

%P = type { [4 x double], ptr }
%N = type { [4 x double], i64 }

declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1 immarg)
declare void @llvm.memmove.p0.p0.i64(ptr, ptr, i64, i1 immarg)
declare void @__enzyme_autodiff(...)

define void @copyP(ptr %a, ptr %b, i64 %i, i64 %j, i1 %move, ptr %out) noinline {
  %dst = getelementptr inbounds %P, ptr %a, i64 %i
  %src = getelementptr inbounds %P, ptr %b, i64 %j
  br i1 %move, label %moving, label %copying
moving:
  call void @llvm.memmove.p0.p0.i64(ptr align 8 %dst, ptr align 8 %src, i64 40, i1 false), !tbaa.struct !6
  br label %read
copying:
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %dst, ptr align 8 %src, i64 40, i1 false), !tbaa.struct !6
  br label %read
read:
  %p1 = getelementptr inbounds double, ptr %a, i64 1
  %p2 = getelementptr inbounds double, ptr %a, i64 2
  %p3 = getelementptr inbounds double, ptr %a, i64 3
  %x0 = load double, ptr %a, align 8
  %x1 = load double, ptr %p1, align 8
  %x2 = load double, ptr %p2, align 8
  %x3 = load double, ptr %p3, align 8
  %u = fadd double %x0, %x1
  %v = fadd double %x2, %x3
  %s = fadd double %u, %v
  store double %s, ptr %out, align 8
  ret void
}

define void @copyN(ptr %a, ptr %b, i64 %i, i64 %j, i1 %move, ptr %out) noinline {
  %dst = getelementptr inbounds %N, ptr %a, i64 %i
  %src = getelementptr inbounds %N, ptr %b, i64 %j
  br i1 %move, label %moving, label %copying
moving:
  call void @llvm.memmove.p0.p0.i64(ptr align 8 %dst, ptr align 8 %src, i64 40, i1 false), !tbaa.struct !7
  br label %read
copying:
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %dst, ptr align 8 %src, i64 40, i1 false), !tbaa.struct !7
  br label %read
read:
  %p1 = getelementptr inbounds double, ptr %a, i64 1
  %p2 = getelementptr inbounds double, ptr %a, i64 2
  %p3 = getelementptr inbounds double, ptr %a, i64 3
  %x0 = load double, ptr %a, align 8
  %x1 = load double, ptr %p1, align 8
  %x2 = load double, ptr %p2, align 8
  %x3 = load double, ptr %p3, align 8
  %u = fadd double %x0, %x1
  %v = fadd double %x2, %x3
  %s = fadd double %u, %v
  store double %s, ptr %out, align 8
  ret void
}

define i1 @check(ptr %db, double %want) {
  %p = getelementptr inbounds double, ptr %db, i64 5
  %four = load <4 x double>, ptr %p, align 8
  %v = insertelement <4 x double> poison, double %want, i32 0
  %all = shufflevector <4 x double> %v, <4 x double> poison, <4 x i32> zeroinitializer
  %eq = fcmp oeq <4 x double> %four, %all
  %bits = bitcast <4 x i1> %eq to i4
  %ok = icmp eq i4 %bits, -1
  ret i1 %ok
}

define i1 @test(i1 %move) {
  %a = alloca [80 x i8], align 8
  %b = alloca [80 x i8], align 8
  %da = alloca [80 x i8], align 8
  %db = alloca [80 x i8], align 8
  %ea = alloca [80 x i8], align 8
  %eb = alloca [80 x i8], align 8
  %out = alloca double, align 8
  %dout = alloca double, align 8
  %eout = alloca double, align 8
  store [2 x %P] zeroinitializer, ptr %a, align 8
  store [2 x %P] zeroinitializer, ptr %b, align 8
  store [2 x %P] zeroinitializer, ptr %da, align 8
  store [2 x %P] zeroinitializer, ptr %db, align 8
  store [2 x %P] zeroinitializer, ptr %ea, align 8
  store [2 x %P] zeroinitializer, ptr %eb, align 8
  store double 1.0, ptr %dout, align 8
  call void (...) @__enzyme_autodiff(ptr @copyP,
      metadata !"enzyme_dup", ptr %a, ptr %da, metadata !"enzyme_dup", ptr %b, ptr %db,
      metadata !"enzyme_const", i64 0, metadata !"enzyme_const", i64 1,
      metadata !"enzyme_const", i1 %move, metadata !"enzyme_dup", ptr %out, ptr %dout)
  %scalarP = call i1 @check(ptr %db, double 1.0)
  store double 1.0, ptr %dout, align 8
  store double 3.0, ptr %eout, align 8
  call void (...) @__enzyme_autodiff(ptr @copyP, metadata !"enzyme_width", i64 2,
      metadata !"enzyme_dup", ptr %a, ptr %da, ptr %ea, metadata !"enzyme_dup", ptr %b, ptr %db, ptr %eb,
      metadata !"enzyme_const", i64 0, metadata !"enzyme_const", i64 1,
      metadata !"enzyme_const", i1 %move, metadata !"enzyme_dup", ptr %out, ptr %dout, ptr %eout)
  %firstP = call i1 @check(ptr %db, double 2.0)
  %secondP = call i1 @check(ptr %eb, double 3.0)
  %bothP = and i1 %firstP, %secondP
  %okP = and i1 %scalarP, %bothP
  store [2 x %N] zeroinitializer, ptr %a, align 8
  store [2 x %N] zeroinitializer, ptr %b, align 8
  store [2 x %N] zeroinitializer, ptr %da, align 8
  store [2 x %N] zeroinitializer, ptr %db, align 8
  store [2 x %N] zeroinitializer, ptr %ea, align 8
  store [2 x %N] zeroinitializer, ptr %eb, align 8
  store double 1.0, ptr %dout, align 8
  call void (...) @__enzyme_autodiff(ptr @copyN,
      metadata !"enzyme_dup", ptr %a, ptr %da, metadata !"enzyme_dup", ptr %b, ptr %db,
      metadata !"enzyme_const", i64 0, metadata !"enzyme_const", i64 1,
      metadata !"enzyme_const", i1 %move, metadata !"enzyme_dup", ptr %out, ptr %dout)
  %scalarN = call i1 @check(ptr %db, double 1.0)
  store double 1.0, ptr %dout, align 8
  store double 3.0, ptr %eout, align 8
  call void (...) @__enzyme_autodiff(ptr @copyN, metadata !"enzyme_width", i64 2,
      metadata !"enzyme_dup", ptr %a, ptr %da, ptr %ea, metadata !"enzyme_dup", ptr %b, ptr %db, ptr %eb,
      metadata !"enzyme_const", i64 0, metadata !"enzyme_const", i64 1,
      metadata !"enzyme_const", i1 %move, metadata !"enzyme_dup", ptr %out, ptr %dout, ptr %eout)
  %firstN = call i1 @check(ptr %db, double 2.0)
  %secondN = call i1 @check(ptr %eb, double 3.0)
  %bothN = and i1 %firstN, %secondN
  %okN = and i1 %scalarN, %bothN
  %ok = and i1 %okP, %okN
  ret i1 %ok
}

define i32 @main() {
  %copy = call i1 @test(i1 false)
  %move = call i1 @test(i1 true)
  %ok = and i1 %copy, %move
  %result = select i1 %ok, i32 0, i32 1
  ret i32 %result
}

!0 = !{!"Simple C/C++ TBAA"}
!1 = !{!"omnipotent char", !0, i64 0}
!2 = !{!"any pointer", !1, i64 0}
!3 = !{!"long", !1, i64 0}
!4 = !{!2, !2, i64 0}
!5 = !{!3, !3, i64 0}
!6 = !{i64 32, i64 8, !4}
!7 = !{i64 32, i64 8, !5}
