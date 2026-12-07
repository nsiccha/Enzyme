; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=stored -S -o /dev/null | FileCheck %s --check-prefix=STORED; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=reread -S -o /dev/null | FileCheck %s --check-prefix=REREAD; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=pair -S -o /dev/null | FileCheck %s --check-prefix=PAIR; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=typed -S -o /dev/null | FileCheck %s --check-prefix=TYPED; fi
;
; One memory place that holds pointers to objects of different layouts over
; time (a `void *` field), where TBAA does not name pointees (Clang 19 and
; earlier, -fno-pointer-tbaa): every pointer is an `any pointer`. The ordinary
; analysis merges the layouts and raises a conflict, so the query is answered
; again from the start: at memory retry step 1 a store tells the place only
; what kind each stored byte is (here: a pointer); at step 2 a load exchanges
; only that with it too. A query without a conflict is not retried.

declare void @use_float(ptr "enzyme_type"="{[-1]:Pointer, [-1,0]:Float@double}")
declare void @use_int(ptr "enzyme_type"="{[-1]:Pointer, [-1,0]:Integer}")

; slot->data = a (a double array), later slot->data = b (an int64_t array)
define void @stored(ptr %slot, ptr %a, ptr %b) {
entry:
  call void @use_float(ptr %a)
  call void @use_int(ptr %b)
  store ptr %a, ptr %slot, align 8, !tbaa !4
  store ptr %b, ptr %slot, align 8, !tbaa !4
  ret void
}

; STORED: stored: memory retry step 1
; STORED: ptr %slot: {[-1]:Pointer, [-1,0]:Pointer}
; STORED-NEXT: ptr %a: {[-1]:Pointer, [-1,0]:Float@double}
; STORED-NEXT: ptr %b: {[-1]:Pointer, [-1,0]:Integer}

; (double *)slot->data, later (int64_t *)slot->data
define void @reread(ptr %slot) {
entry:
  %a = load ptr, ptr %slot, align 8, !tbaa !4
  call void @use_float(ptr %a)
  %b = load ptr, ptr %slot, align 8, !tbaa !4
  call void @use_int(ptr %b)
  ret void
}

; REREAD: reread: memory retry step 2
; REREAD: ptr %slot: {[-1]:Pointer, [-1,0]:Pointer}
; REREAD: %a = load ptr, ptr %slot, align 8, !tbaa !{{[0-9]+}}: {[-1]:Pointer, [-1,0]:Float@double}
; REREAD: %b = load ptr, ptr %slot, align 8, !tbaa !{{[0-9]+}}: {[-1]:Pointer, [-1,0]:Integer}

; Two pointer fields written at once, as SLP vectorization merges them: the
; node first holds {a, b}, later {b, a}.
define void @pair(ptr %slot, ptr %a, ptr %b) {
entry:
  call void @use_float(ptr %a)
  call void @use_int(ptr %b)
  %ab0 = insertelement <2 x ptr> poison, ptr %a, i64 0
  %ab = insertelement <2 x ptr> %ab0, ptr %b, i64 1
  store <2 x ptr> %ab, ptr %slot, align 8, !tbaa !4
  %ba0 = insertelement <2 x ptr> poison, ptr %b, i64 0
  %ba = insertelement <2 x ptr> %ba0, ptr %a, i64 1
  store <2 x ptr> %ba, ptr %slot, align 8, !tbaa !4
  ret void
}

; PAIR: pair: memory retry step 1
; PAIR: ptr %slot: {[-1]:Pointer, [-1,0]:Pointer, [-1,8]:Pointer}
; PAIR-NEXT: ptr %a: {[-1]:Pointer, [-1,0]:Float@double}
; PAIR-NEXT: ptr %b: {[-1]:Pointer, [-1,0]:Integer}

; One layout through the field: no conflict, so no retry, and the pointee of
; the stored pointer still reaches the place and the pointer read back.
define void @typed(ptr %slot, ptr %a) {
entry:
  call void @use_float(ptr %a)
  store ptr %a, ptr %slot, align 8, !tbaa !4
  %read = load ptr, ptr %slot, align 8, !tbaa !4
  ret void
}

; TYPED-NOT: memory retry step
; TYPED: ptr %slot: {[-1]:Pointer, [-1,0]:Pointer, [-1,0,0]:Float@double}
; TYPED: %read = load {{.*}}: {[-1]:Pointer, [-1,0]:Float@double}

!0 = !{!"Simple C++ TBAA"}
!1 = !{!"omnipotent char", !0, i64 0}
!2 = !{!"any pointer", !1, i64 0}
!3 = !{!"_ZTS5owner", !2, i64 0, !2, i64 8}
!4 = !{!3, !2, i64 0}
