; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=fields -S -o /dev/null | FileCheck %s

; Resolve only the requested field, following nested inserts/extracts,
; selects, constant arithmetic and every return. Other fields stay active.
; CHECK: %constant = extractvalue { ptr, { double, double } } %r, 1, 0: icv:1
; CHECK: %active = extractvalue { ptr, { double, double } } %r, 1, 1: icv:0
; CHECK: %unknown = extractvalue { ptr, double } %different, 1: icv:0
; CHECK: %cycle = extractvalue { ptr, double } %looped, 1: icv:0
; CHECK: %weak = extractvalue { ptr, double } %replaceable, 1: icv:0

define internal { ptr, { double, double } } @nested(ptr %p, double %x, double %z, i1 %c) noinline {
entry:
  %sum = fadd double %z, 0.000000e+00
  %same = select i1 %c, double %sum, double 0.000000e+00
  %inner0 = insertvalue { double, double } poison, double %same, 0
  %inner1 = insertvalue { double, double } %inner0, double %x, 1
  %extracted = extractvalue { double, double } %inner1, 0
  %inner2 = insertvalue { double, double } %inner1, double %extracted, 0
  %r0 = insertvalue { ptr, { double, double } } poison, ptr %p, 0
  %r1 = insertvalue { ptr, { double, double } } %r0, { double, double } %inner2, 1
  ret { ptr, { double, double } } %r1
}

define internal { ptr, double } @multiple_returns(ptr %p, double %x, i1 %c) noinline {
entry:
  %r0 = insertvalue { ptr, double } poison, ptr %p, 0
  br i1 %c, label %a, label %b
a:
  %ra = insertvalue { ptr, double } %r0, double 0.000000e+00, 1
  ret { ptr, double } %ra
b:
  %rb = insertvalue { ptr, double } %r0, double %x, 1
  ret { ptr, double } %rb
}

define internal { ptr, double } @loop(ptr %p, double %x, i64 %n) noinline {
entry:
  br label %body
body:
  %i = phi i64 [ 0, %entry ], [ %next, %body ]
  %v = phi double [ 0.000000e+00, %entry ], [ %added, %body ]
  %added = fadd double %v, %x
  %next = add i64 %i, 1
  %again = icmp slt i64 %next, %n
  br i1 %again, label %body, label %done
done:
  %r0 = insertvalue { ptr, double } poison, ptr %p, 0
  %r1 = insertvalue { ptr, double } %r0, double %v, 1
  ret { ptr, double } %r1
}

; This implementation's constant field does not constrain an overriding one.
define weak { ptr, double } @interposable(ptr %p, double %x) noinline {
entry:
  %r0 = insertvalue { ptr, double } poison, ptr %p, 0
  %r1 = insertvalue { ptr, double } %r0, double 0.000000e+00, 1
  ret { ptr, double } %r1
}

define double @fields(ptr %p, double %x, i1 %c, i64 %n) {
entry:
  %r = call { ptr, { double, double } } @nested(ptr %p, double %x, double 0.000000e+00, i1 %c)
  %constant = extractvalue { ptr, { double, double } } %r, 1, 0
  %active = extractvalue { ptr, { double, double } } %r, 1, 1
  %different = call { ptr, double } @multiple_returns(ptr %p, double %x, i1 %c)
  %unknown = extractvalue { ptr, double } %different, 1
  %looped = call { ptr, double } @loop(ptr %p, double %x, i64 %n)
  %cycle = extractvalue { ptr, double } %looped, 1
  %replaceable = call { ptr, double } @interposable(ptr %p, double %x)
  %weak = extractvalue { ptr, double } %replaceable, 1
  %s0 = fadd double %constant, %active
  %s1 = fadd double %s0, %unknown
  %s2 = fadd double %s1, %cycle
  %s3 = fadd double %s2, %weak
  ret double %s3
}
