; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s

; The bound of a loop is a chain of merges, each of which uses the one before it
; both for its branch and for an incoming value, as in the broadcast of several
; arrays. The reverse function is separate from the forward one, so it rebuilds
; the bound. In @widths it rebuilt a merge once for each merge after it. In @sums
; it cannot rebuild the merges after the first, and tried each again for both of
; its uses, which took time exponential in the length of the chain.

; CHECK-LABEL: define internal void @diffewidths(
; CHECK: invertloop:
; CHECK: %[[E1:.+]] = icmp eq i64 %l0, %l1
; CHECK-NEXT: %[[N1:.+]] = select i1 %[[E1]], i64 %l0, i64 %l1
; CHECK-NEXT: %[[E2:.+]] = icmp eq i64 %[[N1]], %l2
; CHECK-NEXT: %[[N2:.+]] = select i1 %[[E2]], i64 %[[N1]], i64 %l2
; CHECK-NEXT: %[[E3:.+]] = icmp eq i64 %[[N2]], %l3
; CHECK-NEXT: %[[N3:.+]] = select i1 %[[E3]], i64 %[[N2]], i64 %l3
; CHECK-NEXT: %[[E4:.+]] = icmp eq i64 %[[N3]], %l4
; CHECK-NEXT: %[[LEN:.+]] = select i1 %[[E4]], i64 %[[N3]], i64 %l4
; CHECK-NEXT: add i64 %[[LEN]], -1
; CHECK-NOT: select i1

; CHECK-LABEL: define internal void @diffesums(
; CHECK: invertloop:
; CHECK: %[[E1:.+]] = icmp eq i64 %l0, %l1
; CHECK-NEXT: br i1 %[[E1]], label %[[SAME:.+]], label %[[ADD:.+]]
; CHECK: [[ADD]]:
; CHECK-NEXT: %[[V1:.+]] = add i64 %l0, %l1
; CHECK: %[[N1:.+]] = phi i64 [ %l0, %[[SAME]] ], [ %[[V1]], %[[ADD]] ]
; CHECK-NEXT: icmp eq i64 %[[N1]], %l2
; CHECK-NEXT: icmp eq i64 %n2, %l3
; CHECK-NEXT: icmp eq i64 %n3, %l4
; CHECK-NEXT: add i64 %len, -1
; CHECK-NOT: phi i64
; CHECK: invertouter.end:

declare double @__enzyme_autodiff(...)

define double @widths(ptr nocapture %x, i64 %l0, i64 %l1, i64 %l2, i64 %l3, i64 %l4) noinline {
entry:
  br label %s1

s1:
  %e1 = icmp eq i64 %l0, %l1
  br i1 %e1, label %s2, label %t1

t1:
  br label %s2

s2:
  %n1 = phi i64 [ %l0, %s1 ], [ %l1, %t1 ]
  %e2 = icmp eq i64 %n1, %l2
  br i1 %e2, label %s3, label %t2

t2:
  br label %s3

s3:
  %n2 = phi i64 [ %n1, %s2 ], [ %l2, %t2 ]
  %e3 = icmp eq i64 %n2, %l3
  br i1 %e3, label %s4, label %t3

t3:
  br label %s4

s4:
  %n3 = phi i64 [ %n2, %s3 ], [ %l3, %t3 ]
  %e4 = icmp eq i64 %n3, %l4
  br i1 %e4, label %s5, label %t4

t4:
  br label %s5

s5:
  %len = phi i64 [ %n3, %s4 ], [ %l4, %t4 ]
  br label %outer

outer:
  %j = phi i64 [ 0, %s5 ], [ %j1, %outer.end ]
  br label %loop

loop:
  %i = phi i64 [ 0, %outer ], [ %i1, %loop ]
  %g = getelementptr inbounds double, ptr %x, i64 %i
  %a = load double, ptr %g, align 8
  %b = fmul double %a, %a
  store double %b, ptr %g, align 8
  %i1 = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i1, %len
  br i1 %done, label %outer.end, label %loop

outer.end:
  %j1 = add nuw nsw i64 %j, 1
  %odone = icmp eq i64 %j1, 3
  br i1 %odone, label %exit, label %outer

exit:
  %r = load double, ptr %x, align 8
  ret double %r
}

define double @widths_caller(ptr nocapture %x, i64 %l0, i64 %l1, i64 %l2, i64 %l3, i64 %l4) {
  %r = call double @widths(ptr %x, i64 %l0, i64 %l1, i64 %l2, i64 %l3, i64 %l4)
  %z = fmul double %r, %r
  store double 0.000000e+00, ptr %x, align 8
  ret double %z
}

define void @dwidths(ptr %x, ptr %dx, i64 %l0, i64 %l1, i64 %l2, i64 %l3, i64 %l4) {
  call double (...) @__enzyme_autodiff(ptr @widths_caller, metadata !"enzyme_dup", ptr %x, ptr %dx, i64 %l0, i64 %l1, i64 %l2, i64 %l3, i64 %l4)
  ret void
}

define double @sums(ptr nocapture %x, i64 %l0, i64 %l1, i64 %l2, i64 %l3, i64 %l4) noinline {
entry:
  br label %s1

s1:
  %e1 = icmp eq i64 %l0, %l1
  br i1 %e1, label %s2, label %t1

t1:
  %v1 = add i64 %l0, %l1
  br label %s2

s2:
  %n1 = phi i64 [ %l0, %s1 ], [ %v1, %t1 ]
  %e2 = icmp eq i64 %n1, %l2
  br i1 %e2, label %s3, label %t2

t2:
  %v2 = add i64 %n1, %l2
  br label %s3

s3:
  %n2 = phi i64 [ %n1, %s2 ], [ %v2, %t2 ]
  %e3 = icmp eq i64 %n2, %l3
  br i1 %e3, label %s4, label %t3

t3:
  %v3 = add i64 %n2, %l3
  br label %s4

s4:
  %n3 = phi i64 [ %n2, %s3 ], [ %v3, %t3 ]
  %e4 = icmp eq i64 %n3, %l4
  br i1 %e4, label %s5, label %t4

t4:
  %v4 = add i64 %n3, %l4
  br label %s5

s5:
  %len = phi i64 [ %n3, %s4 ], [ %v4, %t4 ]
  br label %outer

outer:
  %j = phi i64 [ 0, %s5 ], [ %j1, %outer.end ]
  br label %loop

loop:
  %i = phi i64 [ 0, %outer ], [ %i1, %loop ]
  %g = getelementptr inbounds double, ptr %x, i64 %i
  %a = load double, ptr %g, align 8
  %b = fmul double %a, %a
  store double %b, ptr %g, align 8
  %i1 = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i1, %len
  br i1 %done, label %outer.end, label %loop

outer.end:
  %j1 = add nuw nsw i64 %j, 1
  %odone = icmp eq i64 %j1, 3
  br i1 %odone, label %exit, label %outer

exit:
  %r = load double, ptr %x, align 8
  ret double %r
}

define double @sums_caller(ptr nocapture %x, i64 %l0, i64 %l1, i64 %l2, i64 %l3, i64 %l4) {
  %r = call double @sums(ptr %x, i64 %l0, i64 %l1, i64 %l2, i64 %l3, i64 %l4)
  %z = fmul double %r, %r
  store double 0.000000e+00, ptr %x, align 8
  ret double %z
}

define void @dsums(ptr %x, ptr %dx, i64 %l0, i64 %l1, i64 %l2, i64 %l3, i64 %l4) {
  call double (...) @__enzyme_autodiff(ptr @sums_caller, metadata !"enzyme_dup", ptr %x, ptr %dx, i64 %l0, i64 %l1, i64 %l2, i64 %l3, i64 %l4)
  ret void
}
