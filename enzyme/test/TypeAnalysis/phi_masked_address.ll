; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes=print-type-analysis -type-analysis-func=f -S -o /dev/null 2>&1 | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes=print-type-analysis -type-analysis-func=nested -S -o /dev/null 2>&1 | FileCheck %s --check-prefix=NESTED; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes=print-type-analysis -type-analysis-func=two_types -S -o /dev/null 2>&1 | FileCheck %s --check-prefix=TWO; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes=print-type-analysis -type-analysis-func=unproven -S -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNPROVEN; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes=print-type-analysis -type-analysis-func=distance -S -o /dev/null 2>&1 | FileCheck %s --check-prefix=DISTANCE; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes=print-type-analysis -type-analysis-func=reversed -S -o /dev/null 2>&1 | FileCheck %s --check-prefix=REVERSED; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes=print-type-analysis -type-analysis-func=joint -S -o /dev/null 2>&1 | FileCheck %s --check-prefix=JOINT; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes=print-type-analysis -type-analysis-func=count -S -o /dev/null 2>&1 | FileCheck %s --check-prefix=COUNT; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes=print-type-analysis -type-analysis-func=far -S -o /dev/null 2>&1 | FileCheck %s --check-prefix=FAR; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes=print-type-analysis -type-analysis-func=row -S -o /dev/null 2>&1 | FileCheck %s --check-prefix=ROW; fi

; A loop carries an address as an integer and reads through it only under a
; mask, which does not say that it is a pointer. It is one as it starts at a
; pointer and each iteration moves it by an integer.

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"
declare <8 x double> @llvm.masked.load.v8f64.p0(ptr, i32 immarg, <8 x i1>, <8 x double>)
declare ptr @array()

; What the array holds at every offset is known of the moved address, too.
; CHECK: f - {[-1]:Float@double}
; CHECK: %addr = phi i64 {{.*}}: {[-1]:Pointer, [-1,-1]:Float@double}
; CHECK: %p = inttoptr i64 %addr to ptr: {[-1]:Pointer, [-1,-1]:Float@double}
; CHECK: %again = ptrtoint ptr %next to i64: {[-1]:Pointer, [-1,-1]:Float@double}
define <8 x double> @f(i64 %n, i64 %stride, <8 x i1> %mask) {
entry:
  %x = call ptr @array(), !enzyme_type !0
  %base = ptrtoint ptr %x to i64
  br label %loop
loop:
  %addr = phi i64 [ %base, %entry ], [ %again, %loop ]
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %p = inttoptr i64 %addr to ptr
  %data = call <8 x double> @llvm.masked.load.v8f64.p0(ptr %p, i32 8, <8 x i1> %mask, <8 x double> zeroinitializer)
  %next = getelementptr inbounds i8, ptr %p, i64 %stride
  %again = ptrtoint ptr %next to i64
  %inc = add nuw i64 %i, 1
  %done = icmp eq i64 %inc, %n
  br i1 %done, label %exit, label %loop
exit:
  ret <8 x double> %data
}

; Neither PHI can be proven without the other one.
; NESTED: nested - {[-1]:Float@double}
; NESTED: %outer.addr = phi i64 {{.*}}: {[-1]:Pointer}
; NESTED: %addr = phi i64 {{.*}}: {[-1]:Pointer}
define <8 x double> @nested(ptr %x, i64 %n, i64 %m, i64 %stride, <8 x i1> %mask) {
entry:
  %base = ptrtoint ptr %x to i64
  br label %outer
outer:
  %outer.addr = phi i64 [ %base, %entry ], [ %gap, %latch ]
  %j = phi i64 [ 0, %entry ], [ %j.inc, %latch ]
  br label %loop
loop:
  %addr = phi i64 [ %outer.addr, %outer ], [ %again, %loop ]
  %i = phi i64 [ 0, %outer ], [ %inc, %loop ]
  %p = inttoptr i64 %addr to ptr
  %data = call <8 x double> @llvm.masked.load.v8f64.p0(ptr %p, i32 8, <8 x i1> %mask, <8 x double> zeroinitializer)
  %next = getelementptr inbounds i8, ptr %p, i64 %stride
  %again = ptrtoint ptr %next to i64
  %inc = add nuw i64 %i, 1
  %done = icmp eq i64 %inc, %n
  br i1 %done, label %latch, label %loop
latch:
  %gap = add i64 %again, 64
  %j.inc = add nuw i64 %j, 1
  %stop = icmp eq i64 %j.inc, %m
  br i1 %stop, label %exit, label %outer
exit:
  ret <8 x double> %data
}

; The address may be that of either array, so only that it is one is known.
; TWO: two_types - {[-1]:Float@double}
; TWO: %addr = phi i64 {{.*}}: {[-1]:Pointer}{{ *$}}
define <8 x double> @two_types(i1 %c, i64 %n, i64 %stride, <8 x i1> %mask) {
entry:
  %x = call ptr @array(), !enzyme_type !0
  %y = call ptr @array(), !enzyme_type !3
  %base = ptrtoint ptr %x to i64
  br i1 %c, label %loop, label %other
other:
  %base2 = ptrtoint ptr %y to i64
  br label %loop
loop:
  %addr = phi i64 [ %base, %entry ], [ %base2, %other ], [ %again, %loop ]
  %i = phi i64 [ 0, %entry ], [ 0, %other ], [ %inc, %loop ]
  %p = inttoptr i64 %addr to ptr
  %data = call <8 x double> @llvm.masked.load.v8f64.p0(ptr %p, i32 8, <8 x i1> %mask, <8 x double> zeroinitializer)
  %next = getelementptr inbounds i8, ptr %p, i64 %stride
  %again = ptrtoint ptr %next to i64
  %inc = add nuw i64 %i, 1
  %done = icmp eq i64 %inc, %n
  br i1 %done, label %exit, label %loop
exit:
  ret <8 x double> %data
}

; Nothing is known of %other, so nothing is of the PHI.
; UNPROVEN: unproven - {[-1]:Float@double}
; UNPROVEN: %addr = phi i64 {{.*}}: {}{{ *$}}
define <8 x double> @unproven(ptr %x, ptr %slot, i64 %n, i1 %c, i64 %stride, <8 x i1> %mask) {
entry:
  %base = ptrtoint ptr %x to i64
  br label %loop
loop:
  %addr = phi i64 [ %base, %entry ], [ %merged, %loop ]
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %p = inttoptr i64 %addr to ptr
  %data = call <8 x double> @llvm.masked.load.v8f64.p0(ptr %p, i32 8, <8 x i1> %mask, <8 x double> zeroinitializer)
  %next = getelementptr inbounds i8, ptr %p, i64 %stride
  %again = ptrtoint ptr %next to i64
  %other = load i64, ptr %slot
  %merged = select i1 %c, i64 %again, i64 %other
  %inc = add nuw i64 %i, 1
  %done = icmp eq i64 %inc, %n
  br i1 %done, label %exit, label %loop
exit:
  ret <8 x double> %data
}

; The integer that moves the address may be the distance to another array, so
; what the first array holds is not known of the PHI.
; DISTANCE: distance - {[-1]:Float@double}
; DISTANCE: %addr = phi i64 {{.*}}: {[-1]:Pointer}{{ *$}}
define <8 x double> @distance(i64 %n, <8 x i1> %mask) {
entry:
  %x = call ptr @array(), !enzyme_type !0
  %y = call ptr @array(), !enzyme_type !3
  %base = ptrtoint ptr %x to i64
  %other = ptrtoint ptr %y to i64
  %d = sub i64 %other, %base
  br label %loop
loop:
  %addr = phi i64 [ %base, %entry ], [ %again, %loop ]
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %p = inttoptr i64 %addr to ptr
  %data = call <8 x double> @llvm.masked.load.v8f64.p0(ptr %p, i32 8, <8 x i1> %mask, <8 x double> zeroinitializer)
  %again = add i64 %addr, %d
  %inc = add nuw i64 %i, 1
  %done = icmp eq i64 %inc, %n
  br i1 %done, label %exit, label %loop
exit:
  ret <8 x double> %data
}

; `offset - src` is small here and so has the type of an integer, but adding an
; address to it gives a distance, not an address.
; REVERSED: reversed - {[-1]:Float@double}
; REVERSED: %start = add i64 %base, %neg: {}{{ *$}}
; REVERSED: %addr = phi i64 {{.*}}: {}{{ *$}}
define <8 x double> @reversed(ptr %x, ptr %src, i64 %n, <8 x i1> %mask) {
entry:
  %base = ptrtoint ptr %x to i64
  %s = ptrtoint ptr %src to i64
  %neg = sub i64 16, %s
  %near = icmp ult i64 %neg, 64
  %start = add i64 %base, %neg
  br label %loop
loop:
  %addr = phi i64 [ %start, %entry ], [ %again, %loop ]
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %p = inttoptr i64 %addr to ptr
  %data = call <8 x double> @llvm.masked.load.v8f64.p0(ptr %p, i32 8, <8 x i1> %mask, <8 x double> zeroinitializer)
  %again = add i64 %addr, 8
  %inc = add nuw i64 %i, 1
  %done = icmp eq i64 %inc, %n
  br i1 %done, label %exit, label %loop
exit:
  ret <8 x double> %data
}

; No type describes the bits of two addresses, but a program may use them, as to
; test the alignment of both. This must not stop the analysis.
; JOINT: joint - {[-1]:Float@double}
; JOINT: %bases = or i64 %base, %other: {}{{ *$}}
; JOINT: %ends = or i64 %end, %other: {}{{ *$}}
; JOINT: %addr = phi i64 {{.*}}: {[-1]:Pointer}{{ *$}}
; JOINT: %both = xor i64 %addr, %other: {}{{ *$}}
define <8 x double> @joint(ptr %x, ptr %y, ptr %slot, i64 %n, i64 %stride, <8 x i1> %mask) {
entry:
  %base = ptrtoint ptr %x to i64
  %other = ptrtoint ptr %y to i64
  %bases = or i64 %base, %other
  %end = load i64, ptr %slot
  %ends = or i64 %end, %other
  br label %loop
loop:
  %addr = phi i64 [ %base, %entry ], [ %again, %loop ]
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %p = inttoptr i64 %addr to ptr
  %data = call <8 x double> @llvm.masked.load.v8f64.p0(ptr %p, i32 8, <8 x i1> %mask, <8 x double> zeroinitializer)
  %both = xor i64 %addr, %other
  %in = icmp ult i64 %addr, %end
  %next = getelementptr inbounds i8, ptr %p, i64 %stride
  %again = ptrtoint ptr %next to i64
  %inc = add nuw i64 %i, 1
  %done = icmp eq i64 %inc, %n
  br i1 %done, label %exit, label %loop
exit:
  ret <8 x double> %data
}

; A loop that counts up from null does not carry the address of an object.
; COUNT: count - {[-1]:Float@double}
; COUNT: %addr = phi i64 {{.*}}: {}{{ *$}}
define <8 x double> @count(i64 %n, i64 %stride, i1 %c, <8 x i1> %mask) {
entry:
  %null = select i1 %c, ptr null, ptr null
  %base = ptrtoint ptr %null to i64
  br label %loop
loop:
  %addr = phi i64 [ %base, %entry ], [ %again, %loop ]
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %p = inttoptr i64 %addr to ptr
  %data = call <8 x double> @llvm.masked.load.v8f64.p0(ptr %p, i32 8, <8 x i1> %mask, <8 x double> zeroinitializer)
  %next = getelementptr inbounds i8, ptr %p, i64 %stride
  %again = ptrtoint ptr %next to i64
  %inc = add nuw i64 %i, 1
  %done = icmp eq i64 %inc, %n
  br i1 %done, label %exit, label %loop
exit:
  ret <8 x double> %data
}

; A large constant may be an address, and the difference of two is none.
; FAR: far - {[-1]:Float@double}
; FAR: %addr = phi i64 {{.*}}: {}{{ *$}}
define <8 x double> @far(ptr %x, i64 %n, i64 %stride, <8 x i1> %mask) {
entry:
  %base = ptrtoint ptr %x to i64
  %start = sub i64 %base, 140737488355328
  br label %loop
loop:
  %addr = phi i64 [ %start, %entry ], [ %again, %loop ]
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %p = inttoptr i64 %addr to ptr
  %data = call <8 x double> @llvm.masked.load.v8f64.p0(ptr %p, i32 8, <8 x i1> %mask, <8 x double> zeroinitializer)
  %next = getelementptr inbounds i8, ptr %p, i64 %stride
  %again = ptrtoint ptr %next to i64
  %inc = add nuw i64 %i, 1
  %done = icmp eq i64 %inc, %n
  br i1 %done, label %exit, label %loop
exit:
  ret <8 x double> %data
}

; Adding one keeps the address, but it may leave the array.
; ROW: row - {[-1]:Float@double}
; ROW: %addr = phi i64 {{.*}}: {[-1]:Pointer}{{ *$}}
define <8 x double> @row(i64 %n, i64 %stride, <8 x i1> %mask) {
entry:
  %x = call ptr @array(), !enzyme_type !0
  %base = ptrtoint ptr %x to i64
  br label %loop
loop:
  %addr = phi i64 [ %base, %entry ], [ %again, %loop ]
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %p = inttoptr i64 %addr to ptr
  %data = call <8 x double> @llvm.masked.load.v8f64.p0(ptr %p, i32 8, <8 x i1> %mask, <8 x double> zeroinitializer)
  %next = getelementptr inbounds i8, ptr %p, i64 %stride
  %moved = ptrtoint ptr %next to i64
  %again = add i64 %moved, 8192
  %inc = add nuw i64 %i, 1
  %done = icmp eq i64 %inc, %n
  br i1 %done, label %exit, label %loop
exit:
  ret <8 x double> %data
}

!0 = !{!"Unknown", i32 -1, !1}
!1 = !{!"Pointer", i32 -1, !2}
!2 = !{!"Float@double"}
!3 = !{!"Unknown", i32 -1, !4}
!4 = !{!"Pointer", i32 -1, !5}
!5 = !{!"Integer"}
