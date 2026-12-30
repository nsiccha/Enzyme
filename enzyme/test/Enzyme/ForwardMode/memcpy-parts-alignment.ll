; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -opaque-pointers -enzyme-preopt=false -enzyme-detect-readthrow=0 -enzyme -S | FileCheck %s; fi
; RUN: %opt < %s %newLoadEnzyme -opaque-pointers -enzyme-preopt=false -enzyme-detect-readthrow=0 -passes="enzyme" -S | FileCheck %s

; The shadow of a struct with a number and two integers is copied in parts if the
; source is constant data. Each part has the alignment of its own place. It had
; that of the whole struct, and the program stopped at an instruction that needs
; the alignment.

@data = private constant { double, i64, i64 } { double 5.0, i64 1, i64 2 }, align 16

declare void @llvm.memcpy.p0.p0.i64(ptr nocapture writeonly, ptr nocapture readonly, i64, i1)
declare void @__enzyme_fwddiff(...)

define void @f(ptr noalias %x) {
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %x, ptr noundef nonnull align 32 dereferenceable(24) @data, i64 24, i1 false), !enzyme_truetype !0
  ret void
}

define void @df(ptr %x, ptr %dx) {
  call void (...) @__enzyme_fwddiff(ptr @f, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret void
}

!0 = !{!"Float@double", i64 0, !"Integer", i64 8}

; CHECK: define internal void @fwddiffef(
; CHECK: call void @llvm.memset.p0.i64(ptr align 16 %"x'", i8 0, i64 8, i1 false)
; CHECK-NEXT: [[TO:%.+]] = getelementptr inbounds i8, ptr %"x'", i64 8
; CHECK-NEXT: call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 8 [[TO]], ptr noundef nonnull align 8 getelementptr inbounds (i8, ptr @data, i64 8), i64 16, i1 false)
; CHECK-NEXT: call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(24) %x, ptr noundef nonnull align 32 dereferenceable(24) @data, i64 24, i1 false)
; CHECK-NEXT: ret void
