; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=copyvec -S -o /dev/null | FileCheck %s --check-prefix=VEC; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=copyvec -enzyme-declared-pointee-types=0 -S -o /dev/null | FileCheck %s --check-prefix=OFF; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=merged -S -o /dev/null | FileCheck %s --check-prefix=MERGED; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=becomes -S -o /dev/null | FileCheck %s --check-prefix=BECOMES; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=agree -S -o /dev/null | FileCheck %s --check-prefix=AGREE; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=onlyone -S -o /dev/null | FileCheck %s --check-prefix=ONLYONE; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=ints -S -o /dev/null | FileCheck %s --check-prefix=INTS; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=pointers -S -o /dev/null | FileCheck %s --check-prefix=POINTERS; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=records -S -o /dev/null | FileCheck %s --check-prefix=RECORDS; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=bytes -S -o /dev/null | FileCheck %s --check-prefix=BYTES; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=differ -S -o /dev/null | FileCheck %s --check-prefix=DIFFER; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=accessed -S -o /dev/null | FileCheck %s --check-prefix=ACCESSED; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=fixedlen -S -o /dev/null | FileCheck %s --check-prefix=FIXEDLEN; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=offset -S -o /dev/null | FileCheck %s --check-prefix=OFFSET; fi

; A function that only moves a buffer, such as the copy constructor of a
; std::vector<double> that is not inlined, reads and writes none of its
; elements: it loads the begin and end pointers, allocates, and copies bytes.
; No access types the buffer, so the derivative of the copy, which has to
; know whether it moves floating-point values, stopped with "Cannot deduce
; type of copy". Since clang 20 the TBAA of a pointer names its pointee
; ("p1 double" is a double *). Where nothing else types the first element of
; a memcpy or memmove, type analysis takes the type its pointers were declared
; to point to.

target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

declare noalias ptr @_Znwm(i64)
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
declare void @llvm.memmove.p0.p0.i64(ptr, ptr, i64, i1)

; The source is read out of a double * field and the fresh allocation is
; written into one.
define void @copyvec(ptr %out, ptr %in) {
entry:
  %endslot = getelementptr inbounds i8, ptr %in, i64 8
  %end = load ptr, ptr %endslot, align 8, !tbaa !5
  %begin = load ptr, ptr %in, align 8, !tbaa !1
  %endint = ptrtoint ptr %end to i64
  %beginint = ptrtoint ptr %begin to i64
  %bytes = sub i64 %endint, %beginint
  %fresh = call noalias ptr @_Znwm(i64 %bytes)
  store ptr %fresh, ptr %out, align 8, !tbaa !1
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %fresh, ptr align 8 %begin, i64 %bytes, i1 false)
  ret void
}

; VEC: copyvec
; VEC: %begin = load ptr, ptr %in, align 8, !tbaa !{{[0-9]+}}: {[-1]:Pointer, [-1,0]:Float@double}
; VEC: %fresh = call noalias ptr @_Znwm(i64 %bytes): {[-1]:Pointer, [-1,0]:Float@double}

; OFF: copyvec
; OFF: %begin = load ptr, ptr %in, align 8, !tbaa !{{[0-9]+}}: {[-1]:Pointer}
; OFF: %fresh = call noalias ptr @_Znwm(i64 %bytes): {[-1]:Pointer}

; The destination is a null pointer or the allocation, and it is that merged
; pointer the function stores. The source carries no declaration.
define void @merged(ptr %out, ptr %begin, i64 %bytes) {
entry:
  %empty = icmp eq i64 %bytes, 0
  br i1 %empty, label %join, label %alloc

alloc:
  %fresh = call noalias ptr @_Znwm(i64 %bytes)
  br label %join

join:
  %start = phi ptr [ null, %entry ], [ %fresh, %alloc ]
  store ptr %start, ptr %out, align 8, !tbaa !1
  call void @llvm.memmove.p0.p0.i64(ptr align 8 %start, ptr align 8 %begin, i64 %bytes, i1 false)
  ret void
}

; MERGED: merged
; MERGED: ptr %begin: {[-1]:Pointer, [-1,0]:Float@double}
; MERGED: %start = phi ptr [ null, %entry ], [ %fresh, %alloc ]: {[-1]:Pointer, [-1,0]:Float@double}

; The copy writes the allocation itself, and the function stores a pointer
; that is the allocation on one path: storing it declares the allocation too.
define void @becomes(ptr %out, ptr %begin, i64 %bytes) {
entry:
  %empty = icmp eq i64 %bytes, 0
  br i1 %empty, label %join, label %alloc

alloc:
  %fresh = call noalias ptr @_Znwm(i64 %bytes)
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %fresh, ptr align 8 %begin, i64 %bytes, i1 false)
  br label %join

join:
  %start = phi ptr [ null, %entry ], [ %fresh, %alloc ]
  store ptr %start, ptr %out, align 8, !tbaa !1
  ret void
}

; BECOMES: becomes
; BECOMES: ptr %begin: {[-1]:Pointer, [-1,0]:Float@double}
; BECOMES: %fresh = call noalias ptr @_Znwm(i64 %bytes): {[-1]:Pointer, [-1,0]:Float@double}

; The source is one of two pointers, both read out of double * fields.
define void @agree(ptr %dst, ptr %a, ptr %b, i1 %which, i64 %bytes) {
entry:
  %pa = load ptr, ptr %a, align 8, !tbaa !1
  %pb = load ptr, ptr %b, align 8, !tbaa !1
  %src = select i1 %which, ptr %pa, ptr %pb
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %dst, ptr align 8 %src, i64 %bytes, i1 false)
  ret void
}

; AGREE: agree
; AGREE: ptr %dst: {[-1]:Pointer, [-1,0]:Float@double}
; AGREE: %src = select i1 %which, ptr %pa, ptr %pb: {[-1]:Pointer, [-1,0]:Float@double}

; One of the two is an argument nothing declares: the declared one says
; nothing about it, so the copy stays untyped.
define void @onlyone(ptr %dst, ptr %a, ptr %pb, i1 %which, i64 %bytes) {
entry:
  %pa = load ptr, ptr %a, align 8, !tbaa !1
  %src = select i1 %which, ptr %pa, ptr %pb
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %dst, ptr align 8 %src, i64 %bytes, i1 false)
  ret void
}

; ONLYONE: onlyone
; ONLYONE: ptr %dst: {[-1]:Pointer}
; ONLYONE: %src = select i1 %which, ptr %pa, ptr %pb: {[-1]:Pointer}

; An int * declares integers,
define void @ints(ptr %dst, ptr %in, i64 %bytes) {
entry:
  %begin = load ptr, ptr %in, align 8, !tbaa !9
  call void @llvm.memcpy.p0.p0.i64(ptr align 4 %dst, ptr align 4 %begin, i64 %bytes, i1 false)
  ret void
}

; INTS: ints
; INTS: ptr %dst: {[-1]:Pointer, [-1,0]:Integer}
; INTS: %begin = load ptr, ptr %in, align 8, !tbaa !{{[0-9]+}}: {[-1]:Pointer, [-1,0]:Integer}

; and a double ** declares pointers.
define void @pointers(ptr %dst, ptr %in, i64 %bytes) {
entry:
  %begin = load ptr, ptr %in, align 8, !tbaa !13
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %dst, ptr align 8 %begin, i64 %bytes, i1 false)
  ret void
}

; POINTERS: pointers
; POINTERS: ptr %dst: {[-1]:Pointer, [-1,0]:Pointer}
; POINTERS: %begin = load ptr, ptr %in, align 8, !tbaa !{{[0-9]+}}: {[-1]:Pointer, [-1,0]:Pointer}

; A pointer to a record names the record, not what it starts with,
define void @records(ptr %dst, ptr %in, i64 %bytes) {
entry:
  %begin = load ptr, ptr %in, align 8, !tbaa !16
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %dst, ptr align 8 %begin, i64 %bytes, i1 false)
  ret void
}

; RECORDS: records
; RECORDS: ptr %dst: {[-1]:Pointer}
; RECORDS: %begin = load ptr, ptr %in, align 8, !tbaa !{{[0-9]+}}: {[-1]:Pointer}

; and a char * may point to anything.
define void @bytes(ptr %dst, ptr %in, i64 %bytes) {
entry:
  %begin = load ptr, ptr %in, align 8, !tbaa !19
  call void @llvm.memcpy.p0.p0.i64(ptr align 1 %dst, ptr align 1 %begin, i64 %bytes, i1 false)
  ret void
}

; BYTES: bytes
; BYTES: ptr %dst: {[-1]:Pointer}
; BYTES: %begin = load ptr, ptr %in, align 8, !tbaa !{{[0-9]+}}: {[-1]:Pointer}

; A copy from a double * to an int * has two declarations and takes neither.
define void @differ(ptr %out, ptr %in, i64 %bytes) {
entry:
  %from = load ptr, ptr %in, align 8, !tbaa !1
  %to = load ptr, ptr %out, align 8, !tbaa !9
  call void @llvm.memcpy.p0.p0.i64(ptr align 4 %to, ptr align 4 %from, i64 %bytes, i1 false)
  ret void
}

; DIFFER: differ
; DIFFER: %from = load ptr, ptr %in, align 8, !tbaa !{{[0-9]+}}: {[-1]:Pointer}
; DIFFER: %to = load ptr, ptr %out, align 8, !tbaa !{{[0-9]+}}: {[-1]:Pointer}

; An access outranks a declaration: the function writes a long where the
; copy starts, so the copy moves integers whatever the source was declared.
define void @accessed(ptr %dst, ptr %in, i64 %bytes, i64 %first) {
entry:
  %begin = load ptr, ptr %in, align 8, !tbaa !1
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %dst, ptr align 8 %begin, i64 %bytes, i1 false)
  store i64 %first, ptr %dst, align 8, !tbaa !20
  ret void
}

; ACCESSED: accessed
; ACCESSED: ptr %dst: {[-1]:Pointer, [-1,0]:Integer, [-1,1]:Integer, [-1,2]:Integer, [-1,3]:Integer, [-1,4]:Integer, [-1,5]:Integer, [-1,6]:Integer, [-1,7]:Integer}
; ACCESSED: %begin = load ptr, ptr %in, align 8, !tbaa !{{[0-9]+}}: {[-1]:Pointer, [-1,0]:Integer}

; A copy of a fixed length that nothing types takes the declaration for its
; first element as well.
define void @fixedlen(ptr %dst, ptr %in) {
entry:
  %begin = load ptr, ptr %in, align 8, !tbaa !1
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %dst, ptr align 8 %begin, i64 24, i1 false)
  ret void
}

; FIXEDLEN: fixedlen
; FIXEDLEN: ptr %dst: {[-1]:Pointer, [-1,0]:Float@double}
; FIXEDLEN: %begin = load ptr, ptr %in, align 8, !tbaa !{{[0-9]+}}: {[-1]:Pointer, [-1,0]:Float@double}

; A pointer computed from a declared one is a different pointer: at an
; offset known only at run time it may be past the last element, or inside
; a record the declared pointer leads into.
define void @offset(ptr %dst, ptr %in, i64 %skip, i64 %bytes) {
entry:
  %begin = load ptr, ptr %in, align 8, !tbaa !1
  %from = getelementptr inbounds i8, ptr %begin, i64 %skip
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %dst, ptr align 8 %from, i64 %bytes, i1 false)
  ret void
}

; OFFSET: offset
; OFFSET: ptr %dst: {[-1]:Pointer}
; OFFSET: %from = getelementptr inbounds i8, ptr %begin, i64 %skip: {[-1]:Pointer}

!0 = !{!"Simple C++ TBAA"}
!1 = !{!2, !3, i64 0}
!2 = !{!"_ZTSNSt12_Vector_baseIdSaIdEE17_Vector_impl_dataE", !3, i64 0, !3, i64 8, !3, i64 16}
!3 = !{!"p1 double", !4, i64 0}
!4 = !{!"any pointer", !6, i64 0}
!5 = !{!2, !3, i64 8}
!6 = !{!"omnipotent char", !0, i64 0}
!7 = !{!"int", !6, i64 0}
!8 = !{!"p1 int", !4, i64 0}
!9 = !{!8, !8, i64 0}
!10 = !{!"any p2 pointer", !4, i64 0}
!11 = !{!"p2 double", !10, i64 0}
!12 = !{!"double", !6, i64 0}
!13 = !{!11, !11, i64 0}
!14 = !{!"_ZTS6Record", !12, i64 0, !7, i64 8}
!15 = !{!"p1 _ZTS6Record", !4, i64 0}
!16 = !{!15, !15, i64 0}
!17 = !{!"p1 omnipotent char", !4, i64 0}
!18 = !{!"long", !6, i64 0}
!19 = !{!17, !17, i64 0}
!20 = !{!18, !18, i64 0}
