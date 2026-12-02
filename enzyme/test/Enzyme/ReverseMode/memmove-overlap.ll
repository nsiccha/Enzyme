; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | %lli - | FileCheck %s; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,default<O2>,verify" -S | %lli - | FileCheck %s; fi

; The adjoint must consume each output seed once, even when source and
; destination share storage. Seeds outside the overwritten range accumulate.
; All cases use the same derivative with runtime pointers and length.
; Forward and split-forward must keep memmove's snapshot semantics too.

declare void @__enzyme_autodiff(...)
declare void @__enzyme_reverse(...)
declare void @__enzyme_fwddiff(...)
declare void @__enzyme_fwdsplit(...)
declare void @llvm.memmove.p0.p0.i64(ptr, ptr, i64, i1)
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)
declare i32 @printf(ptr, ...)

@seeds = private constant [8 x double] [double 1.0, double 2.0, double 3.0, double 4.0, double 5.0, double 6.0, double 7.0, double 8.0]
@format = private constant [25 x i8] c"%g %g %g %g %g %g %g %g\0A\00"

define void @move(ptr %dst, ptr %src, i64 %bytes) {
  call void @llvm.memmove.p0.p0.i64(ptr align 8 %dst, ptr align 8 %src, i64 %bytes, i1 false), !enzyme_truetype !0
  ret void
}

!0 = !{!"Float@double", i64 0}

define void @reverse(ptr %dst, ptr %ddst, ptr %src, ptr %dsrc, i64 %bytes) {
  call void (...) @__enzyme_autodiff(ptr @move, metadata !"enzyme_dup", ptr %dst, ptr %ddst, metadata !"enzyme_dup", ptr %src, ptr %dsrc, metadata !"enzyme_const", i64 %bytes)
  ret void
}

define void @splitreverse(ptr %dst, ptr %ddst, ptr %src, ptr %dsrc, i64 %bytes) {
  call void (...) @__enzyme_reverse(ptr @move, metadata !"enzyme_dup", ptr %dst, ptr %ddst, metadata !"enzyme_dup", ptr %src, ptr %dsrc, metadata !"enzyme_const", i64 %bytes, ptr null)
  ret void
}

define void @forward(ptr %dst, ptr %ddst, ptr %src, ptr %dsrc, i64 %bytes) {
  call void (...) @__enzyme_fwddiff(ptr @move, metadata !"enzyme_dup", ptr %dst, ptr %ddst, metadata !"enzyme_dup", ptr %src, ptr %dsrc, metadata !"enzyme_const", i64 %bytes)
  ret void
}

define void @splitforward(ptr %dst, ptr %ddst, ptr %src, ptr %dsrc, i64 %bytes) {
  call void (...) @__enzyme_fwdsplit(ptr @move, metadata !"enzyme_dup", ptr %dst, ptr %ddst, metadata !"enzyme_dup", ptr %src, ptr %dsrc, metadata !"enzyme_const", i64 %bytes, ptr null)
  ret void
}

define void @runtime(ptr %dst, ptr %ddst, ptr %src, ptr %dsrc, i64 %bytes) {
  call void (...) @__enzyme_autodiff(ptr @move, metadata !"enzyme_runtime_activity", metadata !"enzyme_dup", ptr %dst, ptr %ddst, metadata !"enzyme_dup", ptr %src, ptr %dsrc, metadata !"enzyme_const", i64 %bytes)
  ret void
}

define void @inactive_src(ptr %dst, ptr %ddst, ptr %src, ptr %dsrc, i64 %bytes) {
  call void (...) @__enzyme_autodiff(ptr @move, metadata !"enzyme_runtime_activity", metadata !"enzyme_dup", ptr %dst, ptr %ddst, metadata !"enzyme_dup", ptr %src, ptr %src, metadata !"enzyme_const", i64 %bytes)
  ret void
}

define void @inactive_dst(ptr %dst, ptr %ddst, ptr %src, ptr %dsrc, i64 %bytes) {
  call void (...) @__enzyme_autodiff(ptr @move, metadata !"enzyme_runtime_activity", metadata !"enzyme_dup", ptr %dst, ptr %dst, metadata !"enzyme_dup", ptr %src, ptr %dsrc, metadata !"enzyme_const", i64 %bytes)
  ret void
}

define void @test(ptr %derivative, i64 %dstidx, i64 %srcidx, i64 %bytes) {
  %a = alloca [8 x double], align 8
  %da = alloca [8 x double], align 8
  call void @llvm.memset.p0.i64(ptr %a, i8 0, i64 64, i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr %da, ptr @seeds, i64 64, i1 false)
  %dst = getelementptr inbounds double, ptr %a, i64 %dstidx
  %src = getelementptr inbounds double, ptr %a, i64 %srcidx
  %ddst = getelementptr inbounds double, ptr %da, i64 %dstidx
  %dsrc = getelementptr inbounds double, ptr %da, i64 %srcidx
  call void %derivative(ptr %dst, ptr %ddst, ptr %src, ptr %dsrc, i64 %bytes)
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
  call i32 (ptr, ...) @printf(ptr @format, double %v0, double %v1, double %v2, double %v3, double %v4, double %v5, double %v6, double %v7)
  ret void
}

define i32 @main() {
  call void @test(ptr @reverse, i64 0, i64 1, i64 24)
  call void @test(ptr @reverse, i64 1, i64 0, i64 24)
  call void @test(ptr @reverse, i64 0, i64 2, i64 32)
  call void @test(ptr @reverse, i64 0, i64 4, i64 24)
  call void @test(ptr @reverse, i64 4, i64 0, i64 24)
  call void @test(ptr @reverse, i64 0, i64 0, i64 32)
  call void @test(ptr @reverse, i64 0, i64 1, i64 0)
  call void @test(ptr @reverse, i64 0, i64 1, i64 8)
  call void @test(ptr @splitreverse, i64 0, i64 1, i64 24)
  call void @test(ptr @splitreverse, i64 1, i64 0, i64 24)
  call void @test(ptr @splitreverse, i64 0, i64 2, i64 32)
  call void @test(ptr @splitreverse, i64 0, i64 4, i64 24)
  call void @test(ptr @splitreverse, i64 4, i64 0, i64 24)
  call void @test(ptr @splitreverse, i64 0, i64 0, i64 32)
  call void @test(ptr @splitreverse, i64 0, i64 1, i64 0)
  call void @test(ptr @splitreverse, i64 0, i64 1, i64 8)
  call void @test(ptr @runtime, i64 0, i64 1, i64 24)
  call void @test(ptr @runtime, i64 1, i64 0, i64 24)
  call void @test(ptr @runtime, i64 0, i64 2, i64 32)
  call void @test(ptr @runtime, i64 0, i64 4, i64 24)
  call void @test(ptr @runtime, i64 4, i64 0, i64 24)
  call void @test(ptr @runtime, i64 0, i64 0, i64 32)
  call void @test(ptr @runtime, i64 0, i64 1, i64 0)
  call void @test(ptr @runtime, i64 0, i64 1, i64 8)
  call void @test(ptr @forward, i64 0, i64 1, i64 24)
  call void @test(ptr @forward, i64 1, i64 0, i64 24)
  call void @test(ptr @forward, i64 0, i64 4, i64 24)
  call void @test(ptr @forward, i64 0, i64 0, i64 32)
  call void @test(ptr @forward, i64 0, i64 1, i64 0)
  call void @test(ptr @splitforward, i64 0, i64 1, i64 24)
  call void @test(ptr @splitforward, i64 1, i64 0, i64 24)
  call void @test(ptr @splitforward, i64 0, i64 4, i64 24)
  call void @test(ptr @splitforward, i64 0, i64 0, i64 32)
  call void @test(ptr @splitforward, i64 0, i64 1, i64 0)
  call void @test(ptr @inactive_src, i64 0, i64 4, i64 24)
  call void @test(ptr @inactive_dst, i64 0, i64 4, i64 24)
  ret i32 0
}

; reverse: dst=0, src=1, elements=3
; CHECK: 0 1 2 7 5 6 7 8
; reverse: dst=1, src=0, elements=3
; CHECK-NEXT: 3 3 4 0 5 6 7 8
; reverse: dst=0, src=2, elements=4
; CHECK-NEXT: 0 0 1 2 8 10 7 8
; reverse: dst=0, src=4, elements=3
; CHECK-NEXT: 0 0 0 4 6 8 10 8
; reverse: dst=4, src=0, elements=3
; CHECK-NEXT: 6 8 10 4 0 0 0 8
; reverse: dst=0, src=0, elements=4
; CHECK-NEXT: 1 2 3 4 5 6 7 8
; reverse: dst=0, src=1, elements=0
; CHECK-NEXT: 1 2 3 4 5 6 7 8
; reverse: dst=0, src=1, elements=1
; CHECK-NEXT: 0 3 3 4 5 6 7 8
; splitreverse: dst=0, src=1, elements=3
; CHECK-NEXT: 0 1 2 7 5 6 7 8
; splitreverse: dst=1, src=0, elements=3
; CHECK-NEXT: 3 3 4 0 5 6 7 8
; splitreverse: dst=0, src=2, elements=4
; CHECK-NEXT: 0 0 1 2 8 10 7 8
; splitreverse: dst=0, src=4, elements=3
; CHECK-NEXT: 0 0 0 4 6 8 10 8
; splitreverse: dst=4, src=0, elements=3
; CHECK-NEXT: 6 8 10 4 0 0 0 8
; splitreverse: dst=0, src=0, elements=4
; CHECK-NEXT: 1 2 3 4 5 6 7 8
; splitreverse: dst=0, src=1, elements=0
; CHECK-NEXT: 1 2 3 4 5 6 7 8
; splitreverse: dst=0, src=1, elements=1
; CHECK-NEXT: 0 3 3 4 5 6 7 8
; runtime: dst=0, src=1, elements=3
; CHECK-NEXT: 0 1 2 7 5 6 7 8
; runtime: dst=1, src=0, elements=3
; CHECK-NEXT: 3 3 4 0 5 6 7 8
; runtime: dst=0, src=2, elements=4
; CHECK-NEXT: 0 0 1 2 8 10 7 8
; runtime: dst=0, src=4, elements=3
; CHECK-NEXT: 0 0 0 4 6 8 10 8
; runtime: dst=4, src=0, elements=3
; CHECK-NEXT: 6 8 10 4 0 0 0 8
; runtime: dst=0, src=0, elements=4
; CHECK-NEXT: 1 2 3 4 5 6 7 8
; runtime: dst=0, src=1, elements=0
; CHECK-NEXT: 1 2 3 4 5 6 7 8
; runtime: dst=0, src=1, elements=1
; CHECK-NEXT: 0 3 3 4 5 6 7 8
; forward: dst=0, src=1, elements=3
; CHECK-NEXT: 2 3 4 4 5 6 7 8
; forward: dst=1, src=0, elements=3
; CHECK-NEXT: 1 1 2 3 5 6 7 8
; forward: dst=0, src=4, elements=3
; CHECK-NEXT: 5 6 7 4 5 6 7 8
; forward: dst=0, src=0, elements=4
; CHECK-NEXT: 1 2 3 4 5 6 7 8
; forward: dst=0, src=1, elements=0
; CHECK-NEXT: 1 2 3 4 5 6 7 8
; splitforward: dst=0, src=1, elements=3
; CHECK-NEXT: 2 3 4 4 5 6 7 8
; splitforward: dst=1, src=0, elements=3
; CHECK-NEXT: 1 1 2 3 5 6 7 8
; splitforward: dst=0, src=4, elements=3
; CHECK-NEXT: 5 6 7 4 5 6 7 8
; splitforward: dst=0, src=0, elements=4
; CHECK-NEXT: 1 2 3 4 5 6 7 8
; splitforward: dst=0, src=1, elements=0
; CHECK-NEXT: 1 2 3 4 5 6 7 8
; inactive_src: dst=0, src=4, elements=3
; CHECK-NEXT: 0 0 0 4 5 6 7 8
; inactive_dst: dst=0, src=4, elements=3
; CHECK-NEXT: 1 2 3 4 5 6 7 8
