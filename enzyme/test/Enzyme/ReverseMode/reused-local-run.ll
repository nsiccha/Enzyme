; RUN: if [ %llvmver -ge 16 ]; then %opt %s %OPnewLoadEnzyme -passes="enzyme,default<O2>" -S -o %t.ll && %lli %t.ll; fi
; RUN: if [ %llvmver -ge 16 ] && [ %llvmver -lt 18 ]; then %opt %s %OPnewLoadEnzyme -passes="enzyme" -S | %FileCheck %s --check-prefix=PLAIN; fi
; RUN: if [ %llvmver -ge 18 ]; then %opt %s %OPnewLoadEnzyme -passes="enzyme" -S | %FileCheck %s --check-prefix=MARKED; fi

; A loop uses the same local variable in each step, and another function sets
; it: a number in @numbers, a pointer in @rows. Reverse keeps what the variable
; held in each step in a cache, whose loads and stores had !invariant.group.
; Before LLVM 18, GVN moved that mark on to the load of the variable, and LLVM
; took the variable to be the same in all steps. main returns 0 if the
; derivatives are right.
;
; void parts(double x, double *ip, double *fr) { *ip = (long)x; *fr = x - *ip; }
; double numbers(double *a, int n) {
;   double s = 0;
;   for (int i = 0; i < n; i++) { double ip, fr; parts(a[i], &ip, &fr); a[i] = ip; s += fr * ip; }
;   for (int i = 0; i < n; i++) s += a[i] * a[i];
;   return s;
; }
;
; void row(double *a, long i, double **p) { *p = a + 2 * i; }
; double rows(double *a, long n) {
;   double s = 0;
;   for (long i = 0; i < n; i++) { double *p; row(a, i, &p); s += p[0] * p[1] * p[1]; p[0] = s; }
;   return s;
; }

; PLAIN-NOT: !invariant.group
; MARKED: !invariant.group

define void @parts(double %x, ptr nocapture writeonly %ip, ptr nocapture writeonly %fr) #0 {
  %l = fptosi double %x to i64
  %t = sitofp i64 %l to double
  store double %t, ptr %ip, align 8, !tbaa !0
  %d = fsub double %x, %t
  store double %d, ptr %fr, align 8, !tbaa !0
  ret void
}

define double @numbers(ptr nocapture %a, i64 %n) #1 {
entry:
  %ip = alloca double, align 8
  %fr = alloca double, align 8
  br label %first

first:
  %i = phi i64 [ 0, %entry ], [ %i.next, %first ]
  %s = phi double [ 0.0, %entry ], [ %s.next, %first ]
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %ip)
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %fr)
  %at = getelementptr inbounds double, ptr %a, i64 %i
  %x = load double, ptr %at, align 8, !tbaa !0
  call void @parts(double %x, ptr nonnull %ip, ptr nonnull %fr)
  %ipv = load double, ptr %ip, align 8, !tbaa !0
  store double %ipv, ptr %at, align 8, !tbaa !0
  %frv = load double, ptr %fr, align 8, !tbaa !0
  %m = fmul double %frv, %ipv
  %s.next = fadd double %s, %m
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %fr)
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %ip)
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %second, label %first

second:
  %j = phi i64 [ 0, %first ], [ %j.next, %second ]
  %r = phi double [ %s.next, %first ], [ %r.next, %second ]
  %at2 = getelementptr inbounds double, ptr %a, i64 %j
  %y = load double, ptr %at2, align 8, !tbaa !0
  %sq = fmul double %y, %y
  %r.next = fadd double %r, %sq
  %j.next = add nuw nsw i64 %j, 1
  %end = icmp eq i64 %j.next, %n
  br i1 %end, label %exit, label %second

exit:
  ret double %r.next
}

define void @row(ptr %a, i64 %i, ptr nocapture writeonly %p) #0 {
  %k = shl nuw nsw i64 %i, 1
  %at = getelementptr inbounds double, ptr %a, i64 %k
  store ptr %at, ptr %p, align 8, !tbaa !3
  ret void
}

define double @rows(ptr %a, i64 %n) #1 {
entry:
  %slot = alloca ptr, align 8
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %s = phi double [ 0.0, %entry ], [ %s.next, %loop ]
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %slot)
  call void @row(ptr %a, i64 %i, ptr nonnull %slot)
  %p = load ptr, ptr %slot, align 8, !tbaa !3
  %u = load double, ptr %p, align 8, !tbaa !0
  %q = getelementptr inbounds double, ptr %p, i64 1
  %w = load double, ptr %q, align 8, !tbaa !0
  %uw = fmul double %u, %w
  %uww = fmul double %uw, %w
  %s.next = fadd double %s, %uww
  store double %s.next, ptr %p, align 8, !tbaa !0
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %slot)
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret double %s.next
}

@a = global [4 x double] [double 1.5, double 2.5, double 3.5, double 4.5]
@da = global [4 x double] zeroinitializer
@b = global [4 x double] [double 1.5, double 2.0, double 3.0, double 4.0]
@db = global [4 x double] zeroinitializer
@wanta = constant [4 x double] [double 1.0, double 2.0, double 3.0, double 4.0]
@wantb = constant [4 x double] [double 4.0, double 6.0, double 16.0, double 24.0]

; The number of elements in which the arrays differ.
define internal i32 @wrong(ptr %got, ptr %want) noinline {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %bad = phi i32 [ 0, %entry ], [ %bad.next, %loop ]
  %gp = getelementptr double, ptr %got, i64 %i
  %wp = getelementptr double, ptr %want, i64 %i
  %g = load double, ptr %gp
  %w = load double, ptr %wp
  %ne = fcmp une double %g, %w
  %one = zext i1 %ne to i32
  %bad.next = add i32 %bad, %one
  %i.next = add i64 %i, 1
  %done = icmp eq i64 %i.next, 4
  br i1 %done, label %exit, label %loop
exit:
  ret i32 %bad.next
}

define i32 @main() {
  %1 = call double (...) @__enzyme_autodiff(ptr @numbers, metadata !"enzyme_dup", ptr @a, ptr @da, i64 4)
  %2 = call double (...) @__enzyme_autodiff(ptr @rows, metadata !"enzyme_dup", ptr @b, ptr @db, i64 2)
  %3 = call i32 @wrong(ptr @da, ptr @wanta)
  %4 = call i32 @wrong(ptr @db, ptr @wantb)
  %5 = shl i32 %4, 3
  %6 = or i32 %3, %5
  ret i32 %6
}

declare double @__enzyme_autodiff(...)
declare void @llvm.lifetime.start.p0(i64 immarg, ptr nocapture)
declare void @llvm.lifetime.end.p0(i64 immarg, ptr nocapture)

attributes #0 = { mustprogress nofree noinline norecurse nosync nounwind willreturn memory(argmem: write) }
attributes #1 = { nofree nosync nounwind }

!0 = !{!1, !1, i64 0}
!1 = !{!"double", !2, i64 0}
!2 = !{!"omnipotent char", !5, i64 0}
!3 = !{!4, !4, i64 0}
!4 = !{!"any pointer", !2, i64 0}
!5 = !{!"Simple C/C++ TBAA"}
