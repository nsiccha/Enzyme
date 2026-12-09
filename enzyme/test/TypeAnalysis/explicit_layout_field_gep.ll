; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -print-type-analysis -type-analysis-func=caller -o /dev/null | FileCheck %s; fi
; RUN: %opt < %s %newLoadEnzyme -passes="print-type-analysis" -type-analysis-func=caller -S -o /dev/null | FileCheck %s

; A GEP into an object whose explicit layout extends past the 500-byte
; inference budget takes only the bytes its loads and stores reach, not the
; rest of the layout. A record stored field by field through one such GEP per
; field otherwise copies the record's layout once per field.
declare void @fill(i8* "enzyme_type"="{[-1]:Pointer, [-1,0]:Float@double, [-1,512]:Float@double, [-1,520]:Pointer, [-1,528]:Float@double}")

declare void @use(i8*)

define void @caller(i8* %x, double %v) {
entry:
  call void @fill(i8* %x)
  %field = getelementptr inbounds i8, i8* %x, i64 512
  %fieldd = bitcast i8* %field to double*
  store double %v, double* %fieldd
  %escape = getelementptr inbounds i8, i8* %x, i64 512
  call void @use(i8* %escape)
  ret void
}

; CHECK: caller - {} |{[-1]:Pointer}:{} {[-1]:Float@double}:{}
; CHECK-NEXT: i8* %x: {[-1]:Pointer, [-1,0]:Float@double, [-1,512]:Float@double, [-1,520]:Pointer, [-1,528]:Float@double}
; CHECK-NEXT: double %v: {[-1]:Float@double}
; CHECK-NEXT: entry
; CHECK-NEXT:   call void @fill(i8* %x): {}
; CHECK-NEXT:   %field = getelementptr inbounds i8, i8* %x, i64 512: {[-1]:Pointer, [-1,0]:Float@double}
; CHECK-NEXT:   %fieldd = bitcast i8* %field to double*: {[-1]:Pointer, [-1,0]:Float@double}
; CHECK-NEXT:   store double %v, double* %fieldd{{(, align 8)?}}: {}
; CHECK-NEXT:   %escape = getelementptr inbounds i8, i8* %x, i64 512: {[-1]:Pointer, [-1,0]:Float@double, [-1,8]:Pointer, [-1,16]:Float@double}
; CHECK-NEXT:   call void @use(i8* %escape): {}
; CHECK-NEXT:   ret void: {}
