; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes=print-type-analysis -type-analysis-func=f -S -o /dev/null 2>&1 | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes=print-type-analysis -type-analysis-func=known_integer -S -o /dev/null 2>&1 | FileCheck %s --check-prefix=KNOWN; fi

; A loop carries the address of a vector as an integer. The increment can
; see a trial integer type before the masked load disproves it. Reporting
; that trial as an error aborts differentiation in frontends like Julia.
; CHECK-NOT: could not perform minus one
; CHECK: f - {[-1]:Float@double}
; CHECK: %base = ptrtoint ptr %x to i64: {[-1]:Pointer}
; CHECK: %i = phi i64 {{.*}}: {[-1]:Integer}
; CHECK: %data = call <8 x double> {{.*}}: {[-1]:Float@double}

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"
declare <8 x double> @llvm.masked.load.v8f64.p0(ptr, i32 immarg, <8 x i1>, <8 x double>)

define <8 x double> @f(ptr %x, i64 %n, i64 %stride, <8 x i1> %mask) {
entry:
  %base = ptrtoint ptr %x to i64
  br label %loop
loop:
  %addr = phi i64 [ %base, %entry ], [ %again, %loop ]
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %p = inttoptr i64 %addr to ptr
  %data = call <8 x double> @llvm.masked.load.v8f64.p0(ptr %p, i32 8, <8 x i1> %mask, <8 x double> zeroinitializer)
  %q = inttoptr i64 %addr to ptr
  %next = getelementptr inbounds i8, ptr %q, i64 %stride
  %again = ptrtoint ptr %next to i64
  %inc = add nuw i64 %i, 1
  %done = icmp eq i64 %inc, %n
  br i1 %done, label %exit, label %loop
exit:
  ret <8 x double> %data
}

; A concrete integer outside a PHI trial must still report the conflict.
; KNOWN: could not perform minus one for gep'd: {{.*}}%q = getelementptr
define i64 @known_integer(i64 %address, i64 %step) {
  %p = inttoptr i64 %address to ptr
  %q = getelementptr inbounds i8, ptr %p, i64 %step
  %r = ptrtoint ptr %q to i64
  ret i64 %r
}
