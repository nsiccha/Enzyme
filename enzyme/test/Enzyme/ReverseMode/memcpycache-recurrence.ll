; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | %lli - | FileCheck %s --check-prefix=EXEC; fi

; A load whose address advances by its own size each iteration, and whose
; value the reverse pass needs, can be cached in one piece: a memcpy in the
; loop's preheader copies everything the loop will read. That copy holds the
; values from before the loop, so it is only right when no iteration writes
; what a later iteration reads.
;
; @recurrence fills an array from its own previous element, a[i] = a[i-1] * q.
; Within one iteration a[i] and a[i-1] do not overlap, but the element one
; iteration writes is the element the next one reads, so the load is cached per
; iteration. Copying a[0..n-2] ahead of the loop cached the array as it was
; before the loop: both derivatives lost every term but the first (3.6 instead
; of 12.63168 with respect to q).
;
; @othertype and @othertag keep the single copy. Their loops also write memory
; that cannot be told from the array by its address, but never the type the
; load reads, which holds for every iteration: by the stored value's type in
; @othertype, by the TBAA tags alone in @othertag, where both are doubles.

declare double @__enzyme_autodiff(...)
declare i32 @printf(ptr, ...)
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)

@fmt = private constant [10 x i8] c"%f %f %f\0A\00"

define double @recurrence(ptr noalias %a, i64 %n, i64 %seeds, double %q) {
entry:
  %enter = icmp sgt i64 %n, 1
  br i1 %enter, label %loop, label %exit

loop:
  %i = phi i64 [ 1, %entry ], [ %i.next, %latch ]
  %s = phi double [ 0.000000e+00, %entry ], [ %s.next, %latch ]
  %cur = getelementptr inbounds double, ptr %a, i64 %i
  %seeded = icmp slt i64 %i, %seeds
  br i1 %seeded, label %grow, label %latch

grow:
  %prev.ptr = getelementptr inbounds double, ptr %cur, i64 -1
  %prev = load double, ptr %prev.ptr, align 8
  %grown = fmul double %prev, %q
  br label %latch

latch:
  %v = phi double [ %grown, %grow ], [ 0.000000e+00, %loop ]
  store double %v, ptr %cur, align 8
  %sq = fmul double %v, %v
  %s.next = fadd double %s, %sq
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %clear, label %loop

clear:
  store double 1.000000e+00, ptr %a, align 8
  br label %exit

exit:
  %r = phi double [ 0.000000e+00, %entry ], [ %s.next, %clear ]
  ret double %r
}

define double @othertype(ptr %a, ptr %idx, i64 %n, double %q) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %s = phi double [ 0.000000e+00, %entry ], [ %s.next, %loop ]
  %idx.ptr = getelementptr inbounds i64, ptr %idx, i64 %i
  store i64 %i, ptr %idx.ptr, align 8
  %x.ptr = getelementptr inbounds double, ptr %a, i64 %i
  %x = load double, ptr %x.ptr, align 8
  %sq = fmul double %x, %x
  %term = fmul double %sq, %q
  %s.next = fadd double %s, %term
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %clear, label %loop

clear:
  store double 1.000000e+00, ptr %a, align 8
  ret double %s.next
}

define double @othertag(ptr %a, ptr %b, i64 %n, double %q) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %s = phi double [ 0.000000e+00, %entry ], [ %s.next, %loop ]
  %b.ptr = getelementptr inbounds double, ptr %b, i64 %i
  store double 2.000000e+00, ptr %b.ptr, align 8, !tbaa !6
  %x.ptr = getelementptr inbounds double, ptr %a, i64 %i
  %x = load double, ptr %x.ptr, align 8, !tbaa !0
  %sq = fmul double %x, %x
  %term = fmul double %sq, %q
  %s.next = fadd double %s, %term
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %clear, label %loop

clear:
  store double 1.000000e+00, ptr %a, align 8, !tbaa !0
  ret double %s.next
}

define i32 @main() {
entry:
  %a = alloca [5 x double], align 8
  %da = alloca [5 x double], align 8
  call void @llvm.memset.p0.i64(ptr %a, i8 0, i64 40, i1 false)
  call void @llvm.memset.p0.i64(ptr %da, i8 0, i64 40, i1 false)
  store double 1.500000e+00, ptr %a, align 8
  %dq = call double (...) @__enzyme_autodiff(ptr @recurrence, metadata !"enzyme_dup", ptr %a, ptr %da, metadata !"enzyme_const", i64 5, metadata !"enzyme_const", i64 4, metadata !"enzyme_out", double 8.000000e-01)
  %da0 = load double, ptr %da, align 8
  %da1.ptr = getelementptr inbounds double, ptr %da, i64 1
  %da1 = load double, ptr %da1.ptr, align 8
  %out = call i32 (ptr, ...) @printf(ptr @fmt, double %dq, double %da0, double %da1)
  ret i32 0
}

define double @dothertype(ptr %a, ptr %da, ptr %idx, i64 %n, double %q) {
entry:
  %dq = call double (...) @__enzyme_autodiff(ptr @othertype, metadata !"enzyme_dup", ptr %a, ptr %da, metadata !"enzyme_const", ptr %idx, metadata !"enzyme_const", i64 %n, metadata !"enzyme_out", double %q)
  ret double %dq
}

define double @dothertag(ptr %a, ptr %da, ptr %b, i64 %n, double %q) {
entry:
  %dq = call double (...) @__enzyme_autodiff(ptr @othertag, metadata !"enzyme_dup", ptr %a, ptr %da, metadata !"enzyme_const", ptr %b, metadata !"enzyme_const", i64 %n, metadata !"enzyme_out", double %q)
  ret double %dq
}

!0 = !{!1, !2, i64 0}
!1 = !{!"read", !2, i64 0}
!2 = !{!"double", !3, i64 0}
!3 = !{!"omnipotent char", !4, i64 0}
!4 = !{!"Simple C/C++ TBAA"}
!5 = !{!"written", !2, i64 0}
!6 = !{!5, !2, i64 0}

; With a[0] = 1.5, q = 0.8, n = 5 and seeds = 4 the result is the sum over
; i = 1, 2, 3 of (1.5 * 0.8^i)^2: its derivative is 12.63168 with respect to
; q and 3.935232 with respect to a[0], and 0 with respect to a[1], which the
; loop overwrites before reading it.
; EXEC: 12.631680 3.935232 0.000000

; The recurrence stores each loaded element into its cache slot as it runs.
; CHECK-LABEL: define internal { double } @differecurrence(
; CHECK-NOT: @llvm.memcpy
; CHECK: grow:
; CHECK:   %prev = load double, ptr %prev.ptr, align 8
; CHECK-NEXT:   %[[slot:.+]] = getelementptr inbounds double, ptr %{{.+}}, i64 %iv
; CHECK-NEXT:   store double %prev, ptr %[[slot]], align 8
; CHECK-NOT: @llvm.memcpy

; The two loops that write another type copy the array once, before the loop.
; CHECK-LABEL: define internal { double } @diffeothertype(
; CHECK: entry:
; CHECK:   %[[typecache:.+]] = tail call noalias nonnull {{.*}}@malloc(i64 %{{.+}})
; CHECK:   call void @llvm.memcpy.p0.p0.i64(ptr nonnull align 8 %[[typecache]], ptr nonnull align 8 %a, i64 %{{.+}}, i1 false)
; CHECK-NEXT:   br label %loop

; CHECK-LABEL: define internal { double } @diffeothertag(
; CHECK: entry:
; CHECK:   %[[tagcache:.+]] = tail call noalias nonnull {{.*}}@malloc(i64 %{{.+}})
; CHECK:   call void @llvm.memcpy.p0.p0.i64(ptr nonnull align 8 %[[tagcache]], ptr nonnull align 8 %a, i64 %{{.+}}, i1 false)
; CHECK-NEXT:   br label %loop
