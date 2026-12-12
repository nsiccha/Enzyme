; RUN: if [ %llvmver -ge 16 ]; then %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes=enzyme -S %s -o %t && %lli %t; fi
; RUN: if [ %llvmver -ge 16 ]; then sed 's/store ptr null, ptr %init/store ptr %x, ptr %init/' %s > %t.mixed; not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes=enzyme -S %t.mixed -o /dev/null 2>&1 | %FileCheck %s; fi
; RUN: if [ %llvmver -ge 16 ]; then sed 's/^target triple = .*/target triple = "wasm32-unknown-wasip1"/;s/e-m:e-i64/e-m:e-p:32:32-i64/;s/i64 0, i64 8, !1/i64 0, i64 4, !1/' %s > %t.wasm; %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes=enzyme -S %t.wasm -o /dev/null; fi
; RUN: if [ %llvmver -ge 16 ]; then sed 's/, !tbaa.struct !3$//' %s > %t.untagged; not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes=enzyme -S %t.untagged -o /dev/null 2>&1 | %FileCheck %s; fi
; RUN: if [ %llvmver -ge 16 ]; then sed '/^  %r = call double @product/i\  store ptr %out, ptr @published, align 8' %s > %t.escaped; echo '@published = global ptr null' >> %t.escaped; not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes=enzyme -S %t.escaped -o /dev/null 2>&1 | %FileCheck %s; fi
; CHECK: error: {{.*}}Enzyme: Mismatched activity for:   store ptr %w
;
; A record is copied into an array, filled with an enzyme_const pointer and
; copied out again for an out-of-line call. The index is not known to be
; positive. Only the field tags distinguish the pointer in the header.
; The 32-bit version has four bytes of padding between the pointer and the
; length. The negative cases check an active input, a header that can no
; longer be ruled out and an unseen reader of the copied record.

target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

%view = type { ptr, i64 }

declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1 immarg)
declare double @__enzyme_autodiff(ptr, ...)
declare double @__enzyme_fwddiff(ptr, ...)

define internal double @product(ptr %v, ptr %x) noinline {
  %p = load ptr, ptr %v, align 8, !tbaa !1
  %w = load double, ptr %p, align 8
  %a = load double, ptr %x, align 8
  %r = fmul double %a, %w
  ret double %r
}

define double @weighted(ptr %x, ptr %w, i64 %i) {
  %block = alloca [3 x %view], align 8, !enzyme_active !0
  %init = alloca %view, align 8
  %out = alloca %view, align 8, !enzyme_active !0
  store ptr %x, ptr %block, align 8, !tbaa !2
  %row = getelementptr %view, ptr %block, i64 %i
  store ptr null, ptr %init, align 8, !tbaa !1
  %len = getelementptr %view, ptr %init, i64 0, i32 1
  store i64 1, ptr %len, align 8
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %row, ptr align 8 %init, i64 16, i1 false), !tbaa.struct !3
  store ptr %w, ptr %row, align 8, !tbaa !1
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %out, ptr align 8 %row, i64 16, i1 false), !tbaa.struct !3
  %r = call double @product(ptr %out, ptr %x)
  ret double %r
}

define i32 @main() {
  %x = alloca double, align 8
  %dx = alloca double, align 8
  %w = alloca double, align 8
  store double 3.0, ptr %x, align 8
  store double 0.0, ptr %dx, align 8
  store double 5.0, ptr %w, align 8
  call double (ptr, ...) @__enzyme_autodiff(ptr @weighted, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %w, metadata !"enzyme_const", i64 2)
  %grad = load double, ptr %dx, align 8
  %r = fcmp oeq double %grad, 5.0
  store double 2.0, ptr %dx, align 8
  %tangent = call double (ptr, ...) @__enzyme_fwddiff(ptr @weighted, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %w, metadata !"enzyme_const", i64 1)
  %f = fcmp oeq double %tangent, 10.0
  %weight = load double, ptr %w, align 8
  %c = fcmp oeq double %weight, 5.0
  %rf = and i1 %r, %f
  %ok = and i1 %rf, %c
  %status = select i1 %ok, i32 0, i32 1
  ret i32 %status
}

!0 = !{}
!1 = !{!4, !4, i64 0}
!2 = !{!5, !5, i64 0}
!3 = !{i64 0, i64 8, !1, i64 8, i64 8, !8}
!4 = !{!"view pointer", !6, i64 0}
!5 = !{!"header pointer", !6, i64 0}
!6 = !{!"omnipotent char", !7, i64 0}
!7 = !{!"Simple C++ TBAA"}
!8 = !{!9, !9, i64 0}
!9 = !{!"long", !6, i64 0}
