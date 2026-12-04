; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s; fi

; @sum and @sum_unbounded receive a record of four elements, each two doubles,
; and call a callee on each element. What the caller knows about the record
; past an element describes the elements after it, so it differs between the
; calls. @elem declares that it reaches only the 16 bytes of its element, so
; its calls carry the same type information and share a derivative.
; @elem_unbounded declares nothing, so each of its calls gets its own. The
; last call gets a derivative of its own either way.

define internal double @elem(ptr "enzyme_pointee_size"="16" %e) {
entry:
  %a = load double, ptr %e
  %p = getelementptr inbounds i8, ptr %e, i64 8
  %b = load double, ptr %p
  %m = fmul double %a, %b
  ret double %m
}

define internal double @elem_unbounded(ptr %e) {
entry:
  %a = load double, ptr %e
  %p = getelementptr inbounds i8, ptr %e, i64 8
  %b = load double, ptr %p
  %m = fmul double %a, %b
  ret double %m
}

define double @sum(ptr "enzyme_type"="{[-1]:Pointer, [-1,0]:Float@double, [-1,8]:Float@double, [-1,16]:Float@double, [-1,24]:Float@double, [-1,32]:Float@double, [-1,40]:Float@double, [-1,48]:Float@double, [-1,56]:Float@double}" %r) {
entry:
  %e1 = getelementptr inbounds i8, ptr %r, i64 16
  %e2 = getelementptr inbounds i8, ptr %r, i64 32
  %e3 = getelementptr inbounds i8, ptr %r, i64 48
  %x0 = call double @elem(ptr %r)
  %x1 = call double @elem(ptr %e1)
  %x2 = call double @elem(ptr %e2)
  %x3 = call double @elem(ptr %e3)
  %s1 = fadd double %x0, %x1
  %s2 = fadd double %s1, %x2
  %s3 = fadd double %s2, %x3
  ret double %s3
}

define double @sum_unbounded(ptr "enzyme_type"="{[-1]:Pointer, [-1,0]:Float@double, [-1,8]:Float@double, [-1,16]:Float@double, [-1,24]:Float@double, [-1,32]:Float@double, [-1,40]:Float@double, [-1,48]:Float@double, [-1,56]:Float@double}" %r) {
entry:
  %e1 = getelementptr inbounds i8, ptr %r, i64 16
  %e2 = getelementptr inbounds i8, ptr %r, i64 32
  %e3 = getelementptr inbounds i8, ptr %r, i64 48
  %x0 = call double @elem_unbounded(ptr %r)
  %x1 = call double @elem_unbounded(ptr %e1)
  %x2 = call double @elem_unbounded(ptr %e2)
  %x3 = call double @elem_unbounded(ptr %e3)
  %s1 = fadd double %x0, %x1
  %s2 = fadd double %s1, %x2
  %s3 = fadd double %s2, %x3
  ret double %s3
}

declare void @__enzyme_autodiff(...)

define void @test(ptr %r, ptr %dr) {
entry:
  call void (...) @__enzyme_autodiff(ptr @sum, metadata !"enzyme_dup", ptr %r, ptr %dr)
  call void (...) @__enzyme_autodiff(ptr @sum_unbounded, metadata !"enzyme_dup", ptr %r, ptr %dr)
  ret void
}

; CHECK-LABEL: define internal void @diffesum(
; CHECK: call void @diffeelem(ptr %e3,
; CHECK: call void @[[SHARED:diffeelem\.[0-9]+]](ptr %e2,
; CHECK: call void @[[SHARED]](ptr %e1,
; CHECK: call void @[[SHARED]](ptr %r,
; CHECK-COUNT-2: define internal void @diffeelem{{(\.[0-9]+)?}}(
; CHECK-NOT: define internal void @diffeelem{{(\.[0-9]+)?}}(

; CHECK-LABEL: define internal void @diffesum_unbounded(
; CHECK-COUNT-4: define internal void @diffeelem_unbounded{{(\.[0-9]+)?}}(
