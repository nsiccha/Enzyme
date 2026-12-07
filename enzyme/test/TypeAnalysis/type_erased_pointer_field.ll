; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=erased -S -o /dev/null | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=copied -S -o /dev/null | FileCheck %s --check-prefix=COPY; fi
;
; A `void *` field can hold objects of different layouts over time, as in a
; list that owns a `double` array and an `int64_t` array through one
; `struct owner { void *data; owner *next; }`. Clang 20 and later name the
; TBAA type of a pointer after its pointee ("p1 _ZTS5owner" for `owner *`)
; and keep `any pointer` for a `void *`, so in such a module a pointer
; stored through `any pointer` gives the field only that it holds a pointer:
; the layout of the object stored first does not become the field's layout,
; and storing the next one does not conflict with it.
;
;   struct owner { void *data; owner *next; };
;   void erased(owner *slot, double *a, long *b) {
;     use_float(a); slot->data = a; use_integer(b); slot->data = b;
;     (void)slot->data;
;   }
;
; Everything else still flows: a typed read of the field types the field, so
; another read of it (the untyped copy of a generic vector's buffer,
; ReverseMode/type-erased-generic-vector.ll) and the next pointer stored there
; take that type.
;
;   void copied(owner *slot, double *dst, void *fresh) {
;     use_float(slot->data); memcpy(dst, slot->data, 16); slot->data = fresh;
;   }
declare void @use_float(ptr "enzyme_type"="{[-1]:Pointer, [-1,0]:Float@double}")
declare void @use_integer(ptr "enzyme_type"="{[-1]:Pointer, [-1,0]:Integer}")
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)

define void @erased(ptr %slot, ptr %a, ptr %b) {
entry:
  call void @use_float(ptr %a)
  store ptr %a, ptr %slot, align 8, !tbaa !5
  call void @use_integer(ptr %b)
  store ptr %b, ptr %slot, align 8, !tbaa !5
  %read = load ptr, ptr %slot, align 8, !tbaa !5
  ret void
}

define void @copied(ptr %slot, ptr %dst, ptr %fresh) {
entry:
  %typed = load ptr, ptr %slot, align 8, !tbaa !5
  call void @use_float(ptr %typed)
  %old = load ptr, ptr %slot, align 8, !tbaa !5
  call void @llvm.memcpy.p0.p0.i64(ptr %dst, ptr %old, i64 16, i1 false)
  store ptr %fresh, ptr %slot, align 8, !tbaa !5
  ret void
}

!0 = !{!"Simple C++ TBAA"}
!1 = !{!"omnipotent char", !0, i64 0}
!2 = !{!"any pointer", !1, i64 0}
!3 = !{!"p1 _ZTS5owner", !2, i64 0}
!4 = !{!"_ZTS5owner", !2, i64 0, !3, i64 8}
!5 = !{!4, !2, i64 0}

; CHECK: ptr %slot: {[-1]:Pointer, [-1,0]:Pointer}
; CHECK: ptr %a: {[-1]:Pointer, [-1,0]:Float@double}
; CHECK: ptr %b: {[-1]:Pointer, [-1,0]:Integer}
; CHECK: %read = load {{.*}}: {[-1]:Pointer}

; COPY: ptr %slot: {[-1]:Pointer, [-1,0]:Pointer, [-1,0,0]:Float@double}
; COPY: ptr %dst: {[-1]:Pointer, [-1,0]:Float@double}
; COPY: ptr %fresh: {[-1]:Pointer, [-1,0]:Float@double}
; COPY: %old = load {{.*}}: {[-1]:Pointer, [-1,0]:Float@double}
