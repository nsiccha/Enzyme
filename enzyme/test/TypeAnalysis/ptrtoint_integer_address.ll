; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=stored -o /dev/null | FileCheck %s --check-prefix=STORED; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=stored -disable-output | FileCheck %s --check-prefix=STORED
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=compared -o /dev/null | FileCheck %s --check-prefix=COMPARED; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=compared -disable-output | FileCheck %s --check-prefix=COMPARED
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=mixed -o /dev/null | FileCheck %s --check-prefix=MIXED; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=mixed -disable-output | FileCheck %s --check-prefix=MIXED
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=untyped -o /dev/null | FileCheck %s --check-prefix=UNTYPED; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=untyped -disable-output | FileCheck %s --check-prefix=UNTYPED

; An address which is stored as an integer and checked for overflow.
define i1 @stored(ptr %p, ptr %out, i64 %size) {
entry:
  %value = load double, ptr %p, align 8, !tbaa !4
  %address = ptrtoint ptr %p to i64
  store i64 %address, ptr %out, align 8, !tbaa !0
  %remaining = xor i64 %address, -1
  %overflow = icmp ugt i64 %size, %remaining
  ret i1 %overflow
}

; An address which is compared against a bound loaded as an integer.
define i1 @compared(ptr %p, ptr %bound) {
entry:
  %value = load double, ptr %p, align 8, !tbaa !4
  %address = ptrtoint ptr %p to i64
  %begin = load i64, ptr %bound, align 8, !tbaa !0
  %below = icmp ult i64 %address, %begin
  ret i1 %below
}

; Two addresses which are compared, only one of them is stored as an integer.
define i1 @mixed(ptr %p, ptr %q, ptr %out) {
entry:
  %first = ptrtoint ptr %p to i64
  %second = ptrtoint ptr %q to i64
  store i64 %first, ptr %out, align 8, !tbaa !0
  %below = icmp ult i64 %first, %second
  ret i1 %below
}

; An address which is stored without a type remains a pointer, as does the
; memory it is stored to.
define void @untyped(ptr %p, ptr %out) {
entry:
  %value = load double, ptr %p, align 8, !tbaa !4
  %address = ptrtoint ptr %p to i64
  store i64 %address, ptr %out, align 8
  ret void
}

!0 = !{!1, !1, i64 0}
!1 = !{!"long", !2, i64 0}
!2 = !{!"omnipotent char", !3, i64 0}
!3 = !{!"Simple C++ TBAA"}
!4 = !{!5, !5, i64 0}
!5 = !{!"double", !2, i64 0}

; STORED: stored - {[-1]:Integer} |{[-1]:Pointer}:{} {[-1]:Pointer}:{} {[-1]:Integer}:{}
; STORED-NEXT: ptr %p: {[-1]:Pointer, [-1,0]:Float@double}
; STORED-NEXT: ptr %out: {[-1]:Pointer, [-1,0]:Integer, [-1,1]:Integer, [-1,2]:Integer, [-1,3]:Integer, [-1,4]:Integer, [-1,5]:Integer, [-1,6]:Integer, [-1,7]:Integer}
; STORED-NEXT: i64 %size: {[-1]:Integer}
; STORED-NEXT: entry
; STORED-NEXT:   %value = load double, ptr %p, align 8, !tbaa !{{[0-9]+}}: {[-1]:Float@double}
; STORED-NEXT:   %address = ptrtoint ptr %p to i64: {[-1]:Integer}
; STORED-NEXT:   store i64 %address, ptr %out, align 8, !tbaa !{{[0-9]+}}: {}
; STORED-NEXT:   %remaining = xor i64 %address, -1: {[-1]:Integer}
; STORED-NEXT:   %overflow = icmp ugt i64 %size, %remaining: {[-1]:Integer}
; STORED-NEXT:   ret i1 %overflow: {}

; COMPARED: compared - {[-1]:Integer} |{[-1]:Pointer}:{} {[-1]:Pointer}:{}
; COMPARED-NEXT: ptr %p: {[-1]:Pointer, [-1,0]:Float@double}
; COMPARED-NEXT: ptr %bound: {[-1]:Pointer, [-1,0]:Integer, [-1,1]:Integer, [-1,2]:Integer, [-1,3]:Integer, [-1,4]:Integer, [-1,5]:Integer, [-1,6]:Integer, [-1,7]:Integer}
; COMPARED-NEXT: entry
; COMPARED-NEXT:   %value = load double, ptr %p, align 8, !tbaa !{{[0-9]+}}: {[-1]:Float@double}
; COMPARED-NEXT:   %address = ptrtoint ptr %p to i64: {[-1]:Pointer, [-1,0]:Float@double}
; COMPARED-NEXT:   %begin = load i64, ptr %bound, align 8, !tbaa !{{[0-9]+}}: {[-1]:Integer}
; COMPARED-NEXT:   %below = icmp ult i64 %address, %begin: {[-1]:Integer}
; COMPARED-NEXT:   ret i1 %below: {}

; MIXED: mixed - {[-1]:Integer} |{[-1]:Pointer}:{} {[-1]:Pointer}:{} {[-1]:Pointer}:{}
; MIXED-NEXT: ptr %p: {[-1]:Pointer}
; MIXED-NEXT: ptr %q: {[-1]:Pointer}
; MIXED-NEXT: ptr %out: {[-1]:Pointer, [-1,0]:Integer, [-1,1]:Integer, [-1,2]:Integer, [-1,3]:Integer, [-1,4]:Integer, [-1,5]:Integer, [-1,6]:Integer, [-1,7]:Integer}
; MIXED-NEXT: entry
; MIXED-NEXT:   %first = ptrtoint ptr %p to i64: {[-1]:Integer}
; MIXED-NEXT:   %second = ptrtoint ptr %q to i64: {[-1]:Pointer}
; MIXED-NEXT:   store i64 %first, ptr %out, align 8, !tbaa !{{[0-9]+}}: {}
; MIXED-NEXT:   %below = icmp ult i64 %first, %second: {[-1]:Integer}
; MIXED-NEXT:   ret i1 %below: {}

; UNTYPED: untyped - {} |{[-1]:Pointer}:{} {[-1]:Pointer}:{}
; UNTYPED-NEXT: ptr %p: {[-1]:Pointer, [-1,0]:Float@double}
; UNTYPED-NEXT: ptr %out: {[-1]:Pointer, [-1,0]:Pointer, [-1,0,0]:Float@double}
; UNTYPED-NEXT: entry
; UNTYPED-NEXT:   %value = load double, ptr %p, align 8, !tbaa !{{[0-9]+}}: {[-1]:Float@double}
; UNTYPED-NEXT:   %address = ptrtoint ptr %p to i64: {[-1]:Pointer, [-1,0]:Float@double}
; UNTYPED-NEXT:   store i64 %address, ptr %out, align 8: {}
; UNTYPED-NEXT:   ret void: {}
