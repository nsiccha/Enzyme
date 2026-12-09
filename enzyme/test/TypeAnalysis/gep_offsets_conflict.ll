; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -print-type-analysis -opaque-pointers=1 -type-analysis-func=slots -o /dev/null 2>&1 | FileCheck %s; fi
; RUN: %opt < %s %newLoadEnzyme -passes="print-type-analysis" -opaque-pointers=1 -type-analysis-func=slots -S -o /dev/null 2>&1 | FileCheck %s

; %g addresses slot 0 or slot 1 of %slots (%i is 0 or 1). Through %g, the slot
; it addresses holds a pointer to a double and the next slot a pointer to a
; float, so slot 1 would hold both. Merging the two offsets' layouts in the
; pointer operand of %g aborted the process ("Performed illegal
; ConcreteType::orIn"). The conflict now goes through updateAnalysis as any
; other: the analysis starts again at memory retry step 1, where a store tells
; the place only that it holds a pointer, and finishes. A Julia
; Vector{AbstractFloat} that holds Float64 and Float32 boxes side by side
; reached the same merge.

define void @slots(ptr %slots, i1 %c, ptr %d, ptr %f) {
entry:
  %dv = load double, ptr %d, align 8
  %dv2 = fadd double %dv, 1.000000e+00
  %fv = load float, ptr %f, align 4
  %fv2 = fadd float %fv, 1.000000e+00
  br i1 %c, label %zero, label %one

zero:
  br label %join

one:
  br label %join

join:
  %i = phi i64 [ 0, %zero ], [ 1, %one ]
  %g = getelementptr inbounds ptr, ptr %slots, i64 %i
  store ptr %d, ptr %g, align 8
  %g1 = getelementptr inbounds ptr, ptr %g, i64 1
  store ptr %f, ptr %g1, align 8
  ret void
}

; CHECK: slots: memory retry step 1
; CHECK: ptr %slots: {[-1]:Pointer, [-1,0]:Pointer, [-1,8]:Pointer, [-1,16]:Pointer}
; CHECK: %g = getelementptr inbounds ptr, ptr %slots, i64 %i: {[-1]:Pointer, [-1,0]:Pointer, [-1,8]:Pointer}
; CHECK: %g1 = getelementptr inbounds ptr, ptr %g, i64 1: {[-1]:Pointer, [-1,0]:Pointer}
; CHECK-NOT: Illegal
