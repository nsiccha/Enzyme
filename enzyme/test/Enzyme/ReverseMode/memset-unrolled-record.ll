; RUN: if [ %llvmver -ge 16 ]; then %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes=enzyme -S %s -o %t && %lli %t; fi
; RUN: if [ %llvmver -ge 16 ]; then sed 's/add nuw i64 %k, 1/add nuw i64 %k, 2/' %s > %t.even; not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes=enzyme -S %t.even -o /dev/null 2>&1 | %FileCheck %s; fi
; RUN: if [ %llvmver -ge 16 ]; then sed 's/^;CONFLICT //' %s > %t.mixed; not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes=enzyme -S %t.mixed -o /dev/null 2>&1 | %FileCheck %s; fi
; RUN: if [ %llvmver -ge 16 ]; then sed 's/store <2 x i64> <i64 3, i64 5>/store i64 3/' %s > %t.partial; not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes=enzyme -S %t.partial -o /dev/null 2>&1 | %FileCheck %s; fi
; CHECK: Cannot deduce type of memset

; After a header, a loop writes pairs of integers. Clang unrolls a second
; loop into addresses of the form (data + lane)[8*i]. Keep the first and
; last lanes. Only data has a known layout. Reject a walk by two pairs,
; a conflicting double in the next pair or a half-known record.

target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

%pair = type { i64, i64 }
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)
declare double @__enzyme_autodiff(ptr, ...)

define double @model(ptr %p, i64 %i, i64 %n) {
entry:
  %x = load double, ptr %p
  %data = getelementptr inbounds i8, ptr %p, i64 16
;CONFLICT %other = getelementptr inbounds i8, ptr %data, i64 16
;CONFLICT store double 1.0, ptr %other
  br label %fill

fill:
  %k = phi i64 [ 0, %entry ], [ %next, %fill ]
  %slot = getelementptr inbounds %pair, ptr %data, i64 %k
  store <2 x i64> <i64 3, i64 5>, ptr %slot, align 8, !tbaa !3
  %next = add nuw i64 %k, 1
  %done = icmp eq i64 %next, %n
  br i1 %done, label %clear, label %fill

clear:
  %last = getelementptr inbounds i8, ptr %data, i64 112
  %step = shl i64 %i, 3
  %a = getelementptr inbounds %pair, ptr %data, i64 %step
  %b = getelementptr inbounds %pair, ptr %last, i64 %step
  call void @llvm.memset.p0.i64(ptr %a, i8 0, i64 16, i1 false)
  call void @llvm.memset.p0.i64(ptr %b, i8 0, i64 16, i1 false)
  %y = fmul double %x, %x
  ret double %y
}

define void @gradient(ptr %p, ptr %dp, i64 %i, i64 %n) {
  %r = call double (ptr, ...) @__enzyme_autodiff(ptr @model, metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_const", i64 %i, metadata !"enzyme_const", i64 %n)
  ret void
}

define i32 @main() {
  %p = alloca [272 x i8], align 16
  %dp = alloca [272 x i8], align 16
  store double 3.0, ptr %p
  call void @llvm.memset.p0.i64(ptr %dp, i8 0, i64 272, i1 false)
  call void @gradient(ptr %p, ptr %dp, i64 1, i64 16)
  %dx = load double, ptr %dp
  %correct = fcmp oeq double %dx, 6.0
  %addr = getelementptr inbounds i8, ptr %p, i64 256
  %v = load i64, ptr %addr
  %cleared = icmp eq i64 %v, 0
  %ok = and i1 %correct, %cleared
  %status = select i1 %ok, i32 0, i32 1
  ret i32 %status
}

!0 = !{!"Simple C++ TBAA"}
!1 = !{!"omnipotent char", !0, i64 0}
!2 = !{!"long", !1, i64 0}
!3 = !{!2, !2, i64 0}
