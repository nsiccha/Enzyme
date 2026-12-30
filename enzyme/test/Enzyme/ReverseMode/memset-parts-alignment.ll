; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -opaque-pointers -enzyme-preopt=false -enzyme-detect-readthrow=0 -enzyme -S | FileCheck %s; fi
; RUN: %opt < %s %newLoadEnzyme -opaque-pointers -enzyme-preopt=false -enzyme-detect-readthrow=0 -passes="enzyme" -S | FileCheck %s

; The shadow of a struct with a number and two integers is cleared and copied in
; parts. Each part has the alignment of its own place. The parts kept the
; alignment and the size of the whole, and the program stopped at an instruction
; that needs the alignment.

declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1)
declare void @llvm.memcpy.p0.p0.i64(ptr nocapture writeonly, ptr nocapture readonly, i64, i1)
declare void @__enzyme_autodiff(...)

define void @f(ptr noalias %x, ptr noalias %y) {
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %x, i8 0, i64 24, i1 false), !enzyme_truetype !0
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %y, ptr noundef nonnull align 16 dereferenceable(24) %x, i64 24, i1 false), !enzyme_truetype !0
  ret void
}

define void @df(ptr %x, ptr %dx, ptr %y, ptr %dy) {
  call void (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %y, ptr %dy)
  ret void
}

!0 = !{!"Float@double", i64 0, !"Integer", i64 8}

; CHECK: define internal void @diffef(
; CHECK-NOT: call void @llvm.memset.p0.i64({{.*}}align 16{{.*}}i64 16
; CHECK-DAG: [[SET:%.+]] = getelementptr inbounds i8, ptr %"x'", i{{32|64}} 8
; CHECK-DAG: call void @llvm.memset.p0.i64(ptr noundef nonnull align 8 [[SET]], i8 0, i64 16, i1 false)
; CHECK-DAG: call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 8 %{{.+}}, ptr noundef nonnull align 8 %{{.+}}, i64 16, i1 false)
; CHECK-DAG: call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %"x'", i8 0, i64 8, i1 false)
; CHECK: ret void
