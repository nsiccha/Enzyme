; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | %lli - | FileCheck %s; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,default<O2>,verify" -S | %lli - | FileCheck %s; fi

; Three records of {double, i64, double, double, i64}. Moving two records
; splits the copy into floating regions of unequal lengths. Integer fields
; carry nontrivial shadow contents, which must also move without cascading.
; All offsets start at the actual allocation: a mirrored segment must never
; temporarily form a negative inbounds displacement from its base.

declare void @__enzyme_autodiff(...)
declare void @__enzyme_fwddiff(...)
declare void @__enzyme_fwdsplit(...)
declare void @llvm.memmove.p0.p0.i64(ptr, ptr, i64, i1)
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)
declare i32 @printf(ptr, ...)
@seeds = private constant [15 x double] [double 1.0, double 2.0, double 3.0, double 4.0, double 5.0, double 6.0, double 7.0, double 8.0, double 9.0, double 10.0, double 11.0, double 12.0, double 13.0, double 14.0, double 15.0]
@format = private constant [46 x i8] c"%g %g %g %g %g %g %g %g %g %g %g %g %g %g %g\0A\00"

define void @move(ptr %dst, ptr %src) {
  call void @llvm.memmove.p0.p0.i64(ptr align 8 %dst, ptr align 8 %src, i64 80, i1 false), !enzyme_truetype !0
  ret void
}

!0 = !{!"Float@double", i64 0, !"Integer", i64 8, !"Float@double", i64 16, !"Integer", i64 32, !"Float@double", i64 40, !"Integer", i64 48, !"Float@double", i64 56, !"Integer", i64 72}

define void @reverse(ptr %dst, ptr %ddst, ptr %src, ptr %dsrc) {
  call void (...) @__enzyme_autodiff(ptr @move, metadata !"enzyme_dup", ptr %dst, ptr %ddst, metadata !"enzyme_dup", ptr %src, ptr %dsrc)
  ret void
}

define void @runtime(ptr %dst, ptr %ddst, ptr %src, ptr %dsrc) {
  call void (...) @__enzyme_autodiff(ptr @move, metadata !"enzyme_runtime_activity", metadata !"enzyme_dup", ptr %dst, ptr %ddst, metadata !"enzyme_dup", ptr %src, ptr %dsrc)
  ret void
}

define void @forward(ptr %dst, ptr %ddst, ptr %src, ptr %dsrc) {
  call void (...) @__enzyme_fwddiff(ptr @move, metadata !"enzyme_runtime_activity", metadata !"enzyme_dup", ptr %dst, ptr %ddst, metadata !"enzyme_dup", ptr %src, ptr %dsrc)
  ret void
}

define void @splitforward(ptr %dst, ptr %ddst, ptr %src, ptr %dsrc) {
  call void (...) @__enzyme_fwdsplit(ptr @move, metadata !"enzyme_runtime_activity", metadata !"enzyme_dup", ptr %dst, ptr %ddst, metadata !"enzyme_dup", ptr %src, ptr %dsrc, ptr null)
  ret void
}

define void @test(ptr %derivative, i64 %dstidx, i64 %srcidx) {
  %a = alloca [15 x double], align 8
  %da = alloca [15 x double], align 8
  call void @llvm.memset.p0.i64(ptr %a, i8 0, i64 120, i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr %da, ptr @seeds, i64 120, i1 false)
  %dst = getelementptr inbounds double, ptr %a, i64 %dstidx
  %src = getelementptr inbounds double, ptr %a, i64 %srcidx
  %ddst = getelementptr inbounds double, ptr %da, i64 %dstidx
  %dsrc = getelementptr inbounds double, ptr %da, i64 %srcidx
  call void %derivative(ptr %dst, ptr %ddst, ptr %src, ptr %dsrc)
  %p0 = getelementptr inbounds double, ptr %da, i64 0
  %v0 = load double, ptr %p0, align 8
  %p1 = getelementptr inbounds double, ptr %da, i64 1
  %v1 = load double, ptr %p1, align 8
  %p2 = getelementptr inbounds double, ptr %da, i64 2
  %v2 = load double, ptr %p2, align 8
  %p3 = getelementptr inbounds double, ptr %da, i64 3
  %v3 = load double, ptr %p3, align 8
  %p4 = getelementptr inbounds double, ptr %da, i64 4
  %v4 = load double, ptr %p4, align 8
  %p5 = getelementptr inbounds double, ptr %da, i64 5
  %v5 = load double, ptr %p5, align 8
  %p6 = getelementptr inbounds double, ptr %da, i64 6
  %v6 = load double, ptr %p6, align 8
  %p7 = getelementptr inbounds double, ptr %da, i64 7
  %v7 = load double, ptr %p7, align 8
  %p8 = getelementptr inbounds double, ptr %da, i64 8
  %v8 = load double, ptr %p8, align 8
  %p9 = getelementptr inbounds double, ptr %da, i64 9
  %v9 = load double, ptr %p9, align 8
  %p10 = getelementptr inbounds double, ptr %da, i64 10
  %v10 = load double, ptr %p10, align 8
  %p11 = getelementptr inbounds double, ptr %da, i64 11
  %v11 = load double, ptr %p11, align 8
  %p12 = getelementptr inbounds double, ptr %da, i64 12
  %v12 = load double, ptr %p12, align 8
  %p13 = getelementptr inbounds double, ptr %da, i64 13
  %v13 = load double, ptr %p13, align 8
  %p14 = getelementptr inbounds double, ptr %da, i64 14
  %v14 = load double, ptr %p14, align 8
  call i32 (ptr, ...) @printf(ptr @format, double %v0, double %v1, double %v2, double %v3, double %v4, double %v5, double %v6, double %v7, double %v8, double %v9, double %v10, double %v11, double %v12, double %v13, double %v14)
  ret void
}

define i32 @main() {
  call void @test(ptr @reverse, i64 0, i64 5)
  call void @test(ptr @reverse, i64 5, i64 0)
  call void @test(ptr @runtime, i64 0, i64 5)
  call void @test(ptr @runtime, i64 5, i64 0)
  call void @test(ptr @forward, i64 0, i64 5)
  call void @test(ptr @forward, i64 5, i64 0)
  call void @test(ptr @splitforward, i64 0, i64 5)
  call void @test(ptr @splitforward, i64 5, i64 0)
  ret i32 0
}

; reverse: dst=0, src=5
; CHECK: 0 7 0 0 10 1 12 3 4 15 17 12 21 23 15
; reverse: dst=5, src=0
; CHECK: 7 2 11 13 5 11 2 13 14 5 0 7 0 0 10
; runtime: dst=0, src=5
; CHECK: 0 7 0 0 10 1 12 3 4 15 17 12 21 23 15
; runtime: dst=5, src=0
; CHECK: 7 2 11 13 5 11 2 13 14 5 0 7 0 0 10
; forward: dst=0, src=5
; CHECK: 6 7 8 9 10 11 12 13 14 15 11 12 13 14 15
; forward: dst=5, src=0
; CHECK: 1 2 3 4 5 1 2 3 4 5 6 7 8 9 10
; splitforward: dst=0, src=5
; CHECK: 6 2 8 9 5 11 7 13 14 10 11 12 13 14 15
; splitforward: dst=5, src=0
; CHECK: 1 2 3 4 5 1 7 3 4 10 6 12 8 9 15
