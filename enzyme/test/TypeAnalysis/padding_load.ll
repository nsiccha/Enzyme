; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=merged -S -o /dev/null | FileCheck %s --check-prefix=MERGED; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=merged -enzyme-padding-loads=0 -S -o /dev/null | FileCheck %s --check-prefix=OFF; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=elements -S -o /dev/null | FileCheck %s --check-prefix=ELEMENTS; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=byval -S -o /dev/null | FileCheck %s --check-prefix=BYVAL; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=data -S -o /dev/null | FileCheck %s --check-prefix=DATA; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=lane -S -o /dev/null | FileCheck %s --check-prefix=LANE; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=written -S -o /dev/null | FileCheck %s --check-prefix=WRITTEN; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=moved -S -o /dev/null | FileCheck %s --check-prefix=MOVED; fi

; On wasm32, {double *, int64_t} has four bytes of padding between the
; 4-byte pointer and the 8-byte aligned int64_t. Splitting a copy of such a
; record, SROA gives those bytes a load of their own. No access types them,
; so the load, a phi merging two of them and the stores of that phi had no
; type, and Reverse stopped with "Cannot deduce type of phi". Bytes that the
; declared type of a stack object leaves as padding hold no value: a load
; that reads only those, and that nothing else types, is typed Anything. A
; load that also reads data has only its padding bytes that nothing types
; typed Anything.

target datalayout = "e-m:e-p:32:32-p10:8:8-p20:8:8-i64:64-i128:128-n32:64-S128-ni:1:10:20"
target triple = "wasm32-unknown-unknown"

%rec = type { ptr, i64 }
%inner = type { i8, double }

declare void @make(ptr sret(%rec))
declare void @use(ptr byval(%rec))
declare ptr @malloc(i32)

define void @merged(i1 %c) {
entry:
  %tmp = alloca %rec, align 8
  %copy = alloca %rec, align 8
  call void @make(ptr sret(%rec) %tmp)
  br i1 %c, label %left, label %right

left:
  %padl = getelementptr inbounds i8, ptr %tmp, i32 4
  %l = load i32, ptr %padl, align 4
  br label %join

right:
  %padr = getelementptr inbounds i8, ptr %tmp, i32 4
  %r = load i32, ptr %padr, align 4
  br label %join

join:
  %pad = phi i32 [ %l, %left ], [ %r, %right ]
  %copypad = getelementptr inbounds i8, ptr %copy, i32 4
  store i32 %pad, ptr %copypad, align 4
  call void @use(ptr byval(%rec) %copy)
  ret void
}

; MERGED: merged
; MERGED: %l = load i32, ptr %padl, align 4: {[-1]:Anything}
; MERGED: %r = load i32, ptr %padr, align 4: {[-1]:Anything}
; MERGED: %pad = phi i32 [ %l, %left ], [ %r, %right ]: {[-1]:Anything}

; OFF: merged
; OFF: %l = load i32, ptr %padl, align 4: {}
; OFF: %pad = phi i32 [ %l, %left ], [ %r, %right ]: {}

; Padding inside a nested record, in the second element of an array.
define void @elements() {
entry:
  %arr = alloca [2 x { i32, %inner }], align 8
  %p = getelementptr inbounds i8, ptr %arr, i32 28
  %v = load i32, ptr %p, align 4
  %q = getelementptr inbounds i8, ptr %arr, i32 4
  %w = load i32, ptr %q, align 4
  %r = getelementptr inbounds i8, ptr %arr, i32 33
  %x = load i32, ptr %r, align 4
  ret void
}

; ELEMENTS: elements
; ELEMENTS: %v = load i32, ptr %p, align 4: {[-1]:Anything}
; ELEMENTS: %w = load i32, ptr %q, align 4: {[-1]:Anything}
; ELEMENTS: %x = load i32, ptr %r, align 4: {[-1]:Anything}

; The padding of a record passed by value.
define void @byval(ptr byval(%rec) %r) {
entry:
  %p = getelementptr inbounds i8, ptr %r, i32 4
  %v = load i32, ptr %p, align 4
  ret void
}

; BYVAL: byval
; BYVAL: %v = load i32, ptr %p, align 4: {[-1]:Anything}

; Bytes that hold data in the declared type stay untyped: the second i32 of
; {i32, i32, i64}, the pointer of %rec read together with the padding after
; it, whose padding alone is typed, and bytes of a pointer argument, whose
; object may have any layout.
define void @data(ptr %arg) {
entry:
  %ints = alloca { i32, i32, i64 }, align 8
  %p = getelementptr inbounds i8, ptr %ints, i32 4
  %v = load i32, ptr %p, align 4
  %tmp = alloca %rec, align 8
  %w = load i64, ptr %tmp, align 8
  %q = getelementptr inbounds i8, ptr %arg, i32 4
  %x = load i32, ptr %q, align 4
  ret void
}

; DATA: data
; DATA: %v = load i32, ptr %p, align 4: {}
; DATA: %w = load i64, ptr %tmp, align 8: {[4]:Anything, [5]:Anything, [6]:Anything, [7]:Anything}
; DATA: %x = load i32, ptr %q, align 4: {}

; An int32_t and the four bytes of padding after it in {int32_t, int64_t},
; read as one i64 or as <2 x i32>, as SROA and the SLP vectorizer read them
; when they split a copy of the record. The int keeps its type, the padding
; is typed Anything, and a phi that merges the lane with the constant -1 and
; 0, which may be anything, keeps both: joined by key, {[-1]:Anything} left
; the phi with no type.
define void @lane(i1 %c) {
entry:
  %tmp = alloca { i32, i64 }, align 8
  store i32 7, ptr %tmp, align 8
  br i1 %c, label %read, label %join

read:
  %w = load i64, ptr %tmp, align 8
  %v = load <2 x i32>, ptr %tmp, align 8
  br label %join

join:
  %m = phi i64 [ 4294967295, %entry ], [ %w, %read ]
  %n = phi <2 x i32> [ <i32 -1, i32 0>, %entry ], [ %v, %read ]
  ret void
}

; LANE: lane
; LANE: %w = load i64, ptr %tmp, align 8: {[0]:Integer, [1]:Integer, [2]:Integer, [3]:Integer, [4]:Anything, [5]:Anything, [6]:Anything, [7]:Anything}
; LANE: %v = load <2 x i32>, ptr %tmp, align 8: {[0]:Integer, [1]:Integer, [2]:Integer, [3]:Integer, [4]:Anything, [5]:Anything, [6]:Anything, [7]:Anything}
; LANE: %m = phi i64 [ 4294967295, %entry ], [ %w, %read ]: {[0]:Integer, [1]:Integer, [2]:Integer, [3]:Integer, [4]:Anything, [5]:Anything, [6]:Anything, [7]:Anything}
; LANE: %n = phi <2 x i32> [ <i32 -1, i32 0>, %entry ], [ %v, %read ]: {[0]:Integer, [1]:Integer, [2]:Integer, [3]:Integer, [4]:Anything, [5]:Anything, [6]:Anything, [7]:Anything}

; Bytes of the padding that something writes keep the type written there.
define void @written(float %f) {
entry:
  %tmp = alloca %rec, align 8
  %p = getelementptr inbounds i8, ptr %tmp, i32 4
  store float %f, ptr %p, align 4
  %v = load i32, ptr %p, align 4
  ret void
}

; WRITTEN: written
; WRITTEN: %v = load i32, ptr %p, align 4: {[-1]:Float@float}

; A function differentiated in split mode has its stack slots moved to the
; heap before it is analysed; the allocation that replaces a slot records the
; slot's declared type in enzyme_fromstack. Its padding is padding still,
; also in a later element. A plain allocation fixes no layout.
define void @moved() {
entry:
  %slot = call ptr @malloc(i32 32), !enzyme_fromstack !0
  %p = getelementptr inbounds i8, ptr %slot, i32 4
  %v = load i32, ptr %p, align 4
  %q = getelementptr inbounds i8, ptr %slot, i32 20
  %w = load i32, ptr %q, align 4
  %heap = call ptr @malloc(i32 16)
  %r = getelementptr inbounds i8, ptr %heap, i32 4
  %x = load i32, ptr %r, align 4
  ret void
}

!0 = !{i64 8, %rec poison}

; MOVED: moved
; MOVED: %v = load i32, ptr %p, align 4: {[-1]:Anything}
; MOVED: %w = load i32, ptr %q, align 4: {[-1]:Anything}
; MOVED: %x = load i32, ptr %r, align 4: {}
