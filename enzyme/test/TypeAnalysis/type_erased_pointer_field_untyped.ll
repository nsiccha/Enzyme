; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=untyped -S -o /dev/null | FileCheck %s; fi
;
; Before Clang 20, or with -fno-pointer-tbaa, every pointer is an `any
; pointer`, so the tag says nothing about what a pointer may point to: the
; pointee of a pointer stored through it still reaches the memory that holds
; it, and the pointer read back (type_erased_pointer_field.ll is the module
; whose TBAA names pointees).
;
;   struct holder { double *data; holder *next; };
;   void untyped(holder *slot, double *a) {
;     use_float(a); slot->data = a; (void)slot->data;
;   }
declare void @use_float(ptr "enzyme_type"="{[-1]:Pointer, [-1,0]:Float@double}")

define void @untyped(ptr %slot, ptr %a) {
entry:
  call void @use_float(ptr %a)
  store ptr %a, ptr %slot, align 8, !tbaa !4
  %read = load ptr, ptr %slot, align 8, !tbaa !4
  ret void
}

!0 = !{!"Simple C++ TBAA"}
!1 = !{!"omnipotent char", !0, i64 0}
!2 = !{!"any pointer", !1, i64 0}
!3 = !{!"_ZTS6holder", !2, i64 0, !2, i64 8}
!4 = !{!3, !2, i64 0}

; CHECK: ptr %slot: {[-1]:Pointer, [-1,0]:Pointer, [-1,0,0]:Float@double}
; CHECK: ptr %a: {[-1]:Pointer, [-1,0]:Float@double}
; CHECK: %read = load {{.*}}: {[-1]:Pointer, [-1,0]:Float@double}
