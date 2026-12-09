; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s; fi

; The shape of a C++ wrapper around generated code: @wrapper calls @body and
; then stores a status code through its pointer argument, with the int tag.
; @body passes the data pointer of an array that a helper returned, and its
; own argument x, to @dot, which reads both with the double tag only. Without
; the tags the status store may overwrite either: where the helper's array
; comes from is unknown to @body, and x may share memory with the status. @dot
; reads through those arguments with no tag that may alias int, and @body
; passes x on to @dot alone, so the store cannot change what @dot read: the
; augmented @dot keeps no copy of either array, and the reverse pass loads
; them again.

declare void @__enzyme_autodiff(...)
declare noalias ptr @malloc(i64)

; A new array {data, n} holding the n values at w.
define linkonce_odr { ptr, i64 } @copy(ptr %w, i64 %n) {
entry:
  %bytes = shl i64 %n, 3
  %data = call ptr @malloc(i64 %bytes)
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %wp = getelementptr inbounds double, ptr %w, i64 %i
  %wv = load double, ptr %wp, !tbaa !5
  %dp = getelementptr inbounds double, ptr %data, i64 %i
  store double %wv, ptr %dp, !tbaa !5
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop
exit:
  %agg = insertvalue { ptr, i64 } poison, ptr %data, 0
  %agg2 = insertvalue { ptr, i64 } %agg, i64 %n, 1
  ret { ptr, i64 } %agg2
}

; The sum of a[i] * x[i].
define linkonce_odr double @dot(ptr %a, ptr %x, i64 %n) {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %s = phi double [ 0.0, %entry ], [ %s.next, %loop ]
  %ap = getelementptr inbounds double, ptr %a, i64 %i
  %av = load double, ptr %ap, !tbaa !5
  %xp = getelementptr inbounds double, ptr %x, i64 %i
  %xv = load double, ptr %xp, !tbaa !5
  %prod = fmul double %av, %xv
  %s.next = fadd double %s, %prod
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop
exit:
  ret double %s.next
}

define linkonce_odr double @body(ptr %w, ptr %x, i64 %n) {
entry:
  %c = call { ptr, i64 } @copy(ptr %w, i64 %n)
  %cd = extractvalue { ptr, i64 } %c, 0
  %r = call double @dot(ptr %cd, ptr %x, i64 %n)
  ret double %r
}

define double @wrapper(ptr %w, ptr %x, i64 %n, ptr %status) {
entry:
  %r = call double @body(ptr %w, ptr %x, i64 %n)
  store i32 0, ptr %status, !tbaa !3
  ret double %r
}

define void @test(ptr %w, ptr %x, ptr %dx, i64 %n, ptr %status) {
entry:
  call void (...) @__enzyme_autodiff(ptr @wrapper, metadata !"enzyme_const", ptr %w, ptr %x, ptr %dx, i64 %n, metadata !"enzyme_const", ptr %status)
  ret void
}

!0 = !{!"Simple C++ TBAA"}
!1 = !{!"omnipotent char", !0, i64 0}
!2 = !{!"int", !1, i64 0}
!3 = !{!2, !2, i64 0}
!4 = !{!"double", !1, i64 0}
!5 = !{!4, !4, i64 0}

; CHECK: define internal {{.*}} @augmented_dot(
; CHECK-NOT: _malloccache
; CHECK: {{^}}}{{$}}
; CHECK: define internal {{.*}} @diffedot(
; CHECK-DAG: %av_unwrap = load double, ptr %ap_unwrap
; CHECK-DAG: %xv_unwrap = load double, ptr %xp_unwrap
