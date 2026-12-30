; RUN: if [ %llvmver -ge 15 ] && [ %llvmver -lt 17 ]; then %opt < %s %newLoadEnzyme -opaque-pointers -passes="enzyme-run-attributor" -S | FileCheck %s; fi

; The first argument of the recursive call is the second argument of its
; caller. Only the base case can be replaced by %a.
; CHECK-LABEL: define dso_local ptr @pick(
; CHECK-NOT: returned
; CHECK: %x = call ptr @pick(
; CHECK: %r = phi ptr
; CHECK: ret ptr %r
define dso_local ptr @pick(ptr %a, ptr %b, i64 %n) noinline {
entry:
  %zero = icmp eq i64 %n, 0
  br i1 %zero, label %exit, label %recur
recur:
  %dec = sub i64 %n, 1
  %x = call ptr @pick(ptr %b, ptr %a, i64 %dec)
  br label %exit
exit:
  %r = phi ptr [ %a, %entry ], [ %x, %recur ]
  ret ptr %r
}

define ptr @result(ptr %a, ptr %b, i64 %n) {
  %x = call ptr @pick(ptr %a, ptr %b, i64 %n)
  ret ptr %x
}

; CHECK-LABEL: define ptr @result(
; CHECK-NOT: returned
; CHECK: %x = call ptr @pick(
; CHECK: ret ptr %x
