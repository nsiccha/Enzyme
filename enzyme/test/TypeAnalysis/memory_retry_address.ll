; RUN: if [ %llvmver -ge 15 ]; then not %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -enzyme-print-type -type-analysis-func=load -S -o /dev/null 2>&1 | FileCheck %s --check-prefix=LOAD; fi
; RUN: if [ %llvmver -ge 15 ]; then not %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -enzyme-print-type -type-analysis-func=store -S -o /dev/null 2>&1 | FileCheck %s --check-prefix=STORE; fi
;
; One value %p that points at a double on one path and at a record whose
; first field is a pointer on another, as one Julia value of a union type is a
; boxed Float64 on one path and an Array on another. Type analysis gives %p's
; first field the double's type, so the pointer %data loaded from it takes the
; type of a double too. Reading or writing through %data then conflicts with
; that, and the conflict is left to the next memory retry step: the query
; starts again from there. The load and the store went on to read through
; %data as an address all the same, and its tree has no pointer at offset 0:
; the process aborted in TypeTree::Lookup. Now they stop there, the query
; starts again at each step, and at the last step the conflict is the ordinary
; type analysis error.

declare void @use_float(ptr "enzyme_type"="{[-1]:Pointer, [-1,0]:Float@double}")

define void @load(ptr %p, i1 %c) {
entry:
  br i1 %c, label %scalar, label %record

scalar:
  call void @use_float(ptr %p)
  br label %exit

record:
  %data = load ptr, ptr %p, align 8
  %v = load i64, ptr %data, align 8
  br label %exit

exit:
  ret void
}

; LOAD: type conflict at memory retry step 0 in load: the query starts again at the next step
; LOAD-NEXT: analyzing function load at memory retry step 1
; LOAD: type conflict at memory retry step 1 in load: the query starts again at the next step
; LOAD-NEXT: analyzing function load at memory retry step 2
; LOAD: Illegal updateAnalysis prev:{[-1]:Float@double} new: {[-1]:Pointer}
; LOAD-NEXT: val: %data = load ptr, ptr %p, align 8 origin= %v = load i64, ptr %data, align 8

define void @store(ptr %p, i1 %c, i64 %x) {
entry:
  br i1 %c, label %scalar, label %record

scalar:
  call void @use_float(ptr %p)
  br label %exit

record:
  %data = load ptr, ptr %p, align 8
  store i64 %x, ptr %data, align 8
  br label %exit

exit:
  ret void
}

; STORE: type conflict at memory retry step 0 in store: the query starts again at the next step
; STORE-NEXT: analyzing function store at memory retry step 1
; STORE: type conflict at memory retry step 1 in store: the query starts again at the next step
; STORE-NEXT: analyzing function store at memory retry step 2
; STORE: Illegal updateAnalysis prev:{[-1]:Float@double} new: {[-1]:Pointer, [-1,0]:Integer
; STORE-NEXT: val: %data = load ptr, ptr %p, align 8 origin= store i64 %x, ptr %data, align 8
