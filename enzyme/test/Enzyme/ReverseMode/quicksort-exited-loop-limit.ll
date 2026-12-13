; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | %lli -
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-group-packed-caches=false -enzyme-pack-dynamic-caches=false -passes="enzyme,verify" -S | %lli -
;
; A recursive quicksort (std::sort's median-of-three and unguarded partition,
; without its final insertion sort) reverses a call whose first argument is
; where the left scan of the last partition round stopped. That scan's and the
; partition's trip counts are only known when they exit, so the reverse pass
; rebuilds the argument from the scan's cached trip count at the partition's
; last round, read from the partition's own cached trip count: the
; partition's reverse counter is not set before its reverse starts.
; The second function sorts the active doubles themselves: there the stale
; counter gave wrong derivatives without crashing.
; The third sorts indices by keys it only compares: its partition is wholly
; inactive, and was read at its first round.
; CHECK-LABEL: define internal void @diffeqs(
; CHECK-LABEL: define internal void @diffeqsd(
; CHECK-LABEL: define internal void @diffeqsk(

declare ptr @malloc(i64)
declare void @free(ptr)
declare void @__enzyme_autodiff(...)

define internal void @qs(ptr %first, ptr %last, i64 %depth) {
entry:
  %sub.ptr.rhs.cast = ptrtoint ptr %first to i64
  %sub.ptr.lhs.cast26 = ptrtoint ptr %last to i64
  %sub.ptr.sub27 = sub i64 %sub.ptr.lhs.cast26, %sub.ptr.rhs.cast
  %cmp28 = icmp slt i64 %sub.ptr.sub27, 136
  %cmp129 = icmp eq i64 %depth, 0
  %or.cond30 = or i1 %cmp28, %cmp129
  br i1 %or.cond30, label %while.end, label %if.end.lr.ph

if.end.lr.ph:                                     ; preds = %entry
  %add.ptr6 = getelementptr inbounds i64, ptr %first, i64 1
  br label %if.end

if.end:                                           ; preds = %if.end.lr.ph, %partitioned
  %sub.ptr.sub33 = phi i64 [ %sub.ptr.sub27, %if.end.lr.ph ], [ %sub.ptr.sub, %partitioned ]
  %last.addr.032 = phi ptr [ %last, %if.end.lr.ph ], [ %first.addr.1.i, %partitioned ]
  %depth.addr.031 = phi i64 [ %depth, %if.end.lr.ph ], [ %dec, %partitioned ]
  %sub.ptr.div = lshr i64 %sub.ptr.sub33, 4
  %dec = add nsw i64 %depth.addr.031, -1
  %add.ptr = getelementptr inbounds i64, ptr %first, i64 %sub.ptr.div
  %add.ptr7 = getelementptr inbounds i64, ptr %last.addr.032, i64 -1
  %0 = load i64, ptr %add.ptr6, align 8
  %1 = load i64, ptr %add.ptr, align 8
  %cmp.i = icmp slt i64 %0, %1
  %2 = load i64, ptr %add.ptr7, align 8
  br i1 %cmp.i, label %if.then.i, label %if.else7.i

if.then.i:                                        ; preds = %if.end
  %cmp1.i = icmp slt i64 %1, %2
  br i1 %cmp1.i, label %if.then2.i, label %if.else.i

if.then2.i:                                       ; preds = %if.then.i
  %3 = load i64, ptr %first, align 8
  store i64 %1, ptr %first, align 8
  store i64 %3, ptr %add.ptr, align 8
  br label %while.body.i.preheader

if.else.i:                                        ; preds = %if.then.i
  %cmp3.i = icmp slt i64 %0, %2
  %4 = load i64, ptr %first, align 8
  br i1 %cmp3.i, label %if.then4.i, label %if.else5.i

if.then4.i:                                       ; preds = %if.else.i
  store i64 %2, ptr %first, align 8
  store i64 %4, ptr %add.ptr7, align 8
  br label %while.body.i.preheader

if.else5.i:                                       ; preds = %if.else.i
  store i64 %0, ptr %first, align 8
  store i64 %4, ptr %add.ptr6, align 8
  br label %while.body.i.preheader

if.else7.i:                                       ; preds = %if.end
  %cmp8.i = icmp slt i64 %0, %2
  br i1 %cmp8.i, label %if.then9.i, label %if.else10.i

if.then9.i:                                       ; preds = %if.else7.i
  %5 = load i64, ptr %first, align 8
  store i64 %0, ptr %first, align 8
  store i64 %5, ptr %add.ptr6, align 8
  br label %while.body.i.preheader

if.else10.i:                                      ; preds = %if.else7.i
  %cmp11.i = icmp slt i64 %1, %2
  %6 = load i64, ptr %first, align 8
  br i1 %cmp11.i, label %if.then12.i, label %if.else13.i

if.then12.i:                                      ; preds = %if.else10.i
  store i64 %2, ptr %first, align 8
  store i64 %6, ptr %add.ptr7, align 8
  br label %while.body.i.preheader

if.else13.i:                                      ; preds = %if.else10.i
  store i64 %1, ptr %first, align 8
  store i64 %6, ptr %add.ptr, align 8
  br label %while.body.i.preheader

while.body.i.preheader:                           ; preds = %if.then2.i, %if.then4.i, %if.else5.i, %if.then9.i, %if.then12.i, %if.else13.i
  br label %while.body.i

while.body.i:                                     ; preds = %while.body.i.preheader, %if.end.i
  %last.addr.0.i = phi ptr [ %last.addr.1.i, %if.end.i ], [ %last.addr.032, %while.body.i.preheader ]
  %first.addr.0.i = phi ptr [ %incdec.ptr.i, %if.end.i ], [ %add.ptr6, %while.body.i.preheader ]
  %7 = load i64, ptr %first, align 8
  br label %while.cond1.i

while.cond1.i:                                    ; preds = %while.cond1.i, %while.body.i
  %first.addr.1.i = phi ptr [ %first.addr.0.i, %while.body.i ], [ %incdec.ptr.i, %while.cond1.i ]
  %8 = load i64, ptr %first.addr.1.i, align 8
  %cmp.i23 = icmp slt i64 %8, %7
  %incdec.ptr.i = getelementptr inbounds i64, ptr %first.addr.1.i, i64 1
  br i1 %cmp.i23, label %while.cond1.i, label %while.cond4.i

while.cond4.i:                                    ; preds = %while.cond1.i, %while.cond4.i
  %last.addr.0.pn.i = phi ptr [ %last.addr.1.i, %while.cond4.i ], [ %last.addr.0.i, %while.cond1.i ]
  %last.addr.1.i = getelementptr inbounds i64, ptr %last.addr.0.pn.i, i64 -1
  %9 = load i64, ptr %last.addr.1.i, align 8
  %cmp5.i = icmp slt i64 %7, %9
  br i1 %cmp5.i, label %while.cond4.i, label %while.end8.i

while.end8.i:                                     ; preds = %while.cond4.i
  %cmp9.i = icmp ult ptr %first.addr.1.i, %last.addr.1.i
  br i1 %cmp9.i, label %if.end.i, label %partitioned

if.end.i:                                         ; preds = %while.end8.i
  store i64 %9, ptr %first.addr.1.i, align 8
  store i64 %8, ptr %last.addr.1.i, align 8
  br label %while.body.i

partitioned:                         ; preds = %while.end8.i
  call void @qs(ptr %first.addr.1.i, ptr %last.addr.032, i64 %dec)
  %sub.ptr.lhs.cast = ptrtoint ptr %first.addr.1.i to i64
  %sub.ptr.sub = sub i64 %sub.ptr.lhs.cast, %sub.ptr.rhs.cast
  %cmp = icmp slt i64 %sub.ptr.sub, 136
  %cmp1 = icmp eq i64 %dec, 0
  %or.cond = select i1 %cmp, i1 true, i1 %cmp1
  br i1 %or.cond, label %while.end, label %if.end

while.end:                                        ; preds = %partitioned, %entry
  ret void
}

; The sum of x[p[i]] over a permutation p of 0..n-1, sorted in place first.
define double @loss(ptr %x, i64 %n) {
entry:
  %bytes = shl i64 %n, 3
  %p = call ptr @malloc(i64 %bytes)
  br label %fill

fill:
  %i = phi i64 [ 0, %entry ], [ %i.next, %fill ]
  %scaled = mul i64 %i, 7919
  %index = urem i64 %scaled, %n
  %slot = getelementptr inbounds i64, ptr %p, i64 %i
  store i64 %index, ptr %slot, align 8
  %i.next = add nuw i64 %i, 1
  %filled = icmp eq i64 %i.next, %n
  br i1 %filled, label %sort, label %fill

sort:
  %end = getelementptr inbounds i64, ptr %p, i64 %n
  call void @qs(ptr %p, ptr %end, i64 64)
  br label %sum

sum:
  %j = phi i64 [ 0, %sort ], [ %j.next, %sum ]
  %acc = phi double [ 0.000000e+00, %sort ], [ %acc.next, %sum ]
  %pj = getelementptr inbounds i64, ptr %p, i64 %j
  %k = load i64, ptr %pj, align 8
  %xk = getelementptr inbounds double, ptr %x, i64 %k
  %v = load double, ptr %xk, align 8
  %acc.next = fadd double %acc, %v
  %j.next = add nuw i64 %j, 1
  %summed = icmp eq i64 %j.next, %n
  br i1 %summed, label %done, label %sum

done:
  call void @free(ptr %p)
  ret double %acc.next
}

define void @test(ptr %x, ptr %dx, i64 %n) {
  call void (...) @__enzyme_autodiff(ptr @loss, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i64 %n)
  ret void
}

define internal void @qsd(ptr %first, ptr %last, i64 %depth) {
entry:
  %sub.ptr.rhs.cast = ptrtoint ptr %first to i64
  %sub.ptr.lhs.cast26 = ptrtoint ptr %last to i64
  %sub.ptr.sub27 = sub i64 %sub.ptr.lhs.cast26, %sub.ptr.rhs.cast
  %cmp28 = icmp slt i64 %sub.ptr.sub27, 136
  %cmp129 = icmp eq i64 %depth, 0
  %or.cond30 = or i1 %cmp28, %cmp129
  br i1 %or.cond30, label %while.end, label %if.end.lr.ph

if.end.lr.ph:                                     ; preds = %entry
  %add.ptr6 = getelementptr inbounds double, ptr %first, i64 1
  br label %if.end

if.end:                                           ; preds = %if.end.lr.ph, %partitioned
  %sub.ptr.sub33 = phi i64 [ %sub.ptr.sub27, %if.end.lr.ph ], [ %sub.ptr.sub, %partitioned ]
  %last.addr.032 = phi ptr [ %last, %if.end.lr.ph ], [ %first.addr.1.i, %partitioned ]
  %depth.addr.031 = phi i64 [ %depth, %if.end.lr.ph ], [ %dec, %partitioned ]
  %sub.ptr.div = lshr i64 %sub.ptr.sub33, 4
  %dec = add nsw i64 %depth.addr.031, -1
  %add.ptr = getelementptr inbounds double, ptr %first, i64 %sub.ptr.div
  %add.ptr7 = getelementptr inbounds double, ptr %last.addr.032, i64 -1
  %0 = load double, ptr %add.ptr6, align 8
  %1 = load double, ptr %add.ptr, align 8
  %cmp.i = fcmp olt double %0, %1
  %2 = load double, ptr %add.ptr7, align 8
  br i1 %cmp.i, label %if.then.i, label %if.else7.i

if.then.i:                                        ; preds = %if.end
  %cmp1.i = fcmp olt double %1, %2
  br i1 %cmp1.i, label %if.then2.i, label %if.else.i

if.then2.i:                                       ; preds = %if.then.i
  %3 = load double, ptr %first, align 8
  store double %1, ptr %first, align 8
  store double %3, ptr %add.ptr, align 8
  br label %while.body.i.preheader

if.else.i:                                        ; preds = %if.then.i
  %cmp3.i = fcmp olt double %0, %2
  %4 = load double, ptr %first, align 8
  br i1 %cmp3.i, label %if.then4.i, label %if.else5.i

if.then4.i:                                       ; preds = %if.else.i
  store double %2, ptr %first, align 8
  store double %4, ptr %add.ptr7, align 8
  br label %while.body.i.preheader

if.else5.i:                                       ; preds = %if.else.i
  store double %0, ptr %first, align 8
  store double %4, ptr %add.ptr6, align 8
  br label %while.body.i.preheader

if.else7.i:                                       ; preds = %if.end
  %cmp8.i = fcmp olt double %0, %2
  br i1 %cmp8.i, label %if.then9.i, label %if.else10.i

if.then9.i:                                       ; preds = %if.else7.i
  %5 = load double, ptr %first, align 8
  store double %0, ptr %first, align 8
  store double %5, ptr %add.ptr6, align 8
  br label %while.body.i.preheader

if.else10.i:                                      ; preds = %if.else7.i
  %cmp11.i = fcmp olt double %1, %2
  %6 = load double, ptr %first, align 8
  br i1 %cmp11.i, label %if.then12.i, label %if.else13.i

if.then12.i:                                      ; preds = %if.else10.i
  store double %2, ptr %first, align 8
  store double %6, ptr %add.ptr7, align 8
  br label %while.body.i.preheader

if.else13.i:                                      ; preds = %if.else10.i
  store double %1, ptr %first, align 8
  store double %6, ptr %add.ptr, align 8
  br label %while.body.i.preheader

while.body.i.preheader:                           ; preds = %if.then2.i, %if.then4.i, %if.else5.i, %if.then9.i, %if.then12.i, %if.else13.i
  br label %while.body.i

while.body.i:                                     ; preds = %while.body.i.preheader, %if.end.i
  %last.addr.0.i = phi ptr [ %last.addr.1.i, %if.end.i ], [ %last.addr.032, %while.body.i.preheader ]
  %first.addr.0.i = phi ptr [ %incdec.ptr.i, %if.end.i ], [ %add.ptr6, %while.body.i.preheader ]
  %7 = load double, ptr %first, align 8
  br label %while.cond1.i

while.cond1.i:                                    ; preds = %while.cond1.i, %while.body.i
  %first.addr.1.i = phi ptr [ %first.addr.0.i, %while.body.i ], [ %incdec.ptr.i, %while.cond1.i ]
  %8 = load double, ptr %first.addr.1.i, align 8
  %cmp.i23 = fcmp olt double %8, %7
  %incdec.ptr.i = getelementptr inbounds double, ptr %first.addr.1.i, i64 1
  br i1 %cmp.i23, label %while.cond1.i, label %while.cond4.i

while.cond4.i:                                    ; preds = %while.cond1.i, %while.cond4.i
  %last.addr.0.pn.i = phi ptr [ %last.addr.1.i, %while.cond4.i ], [ %last.addr.0.i, %while.cond1.i ]
  %last.addr.1.i = getelementptr inbounds double, ptr %last.addr.0.pn.i, i64 -1
  %9 = load double, ptr %last.addr.1.i, align 8
  %cmp5.i = fcmp olt double %7, %9
  br i1 %cmp5.i, label %while.cond4.i, label %while.end8.i

while.end8.i:                                     ; preds = %while.cond4.i
  %cmp9.i = icmp ult ptr %first.addr.1.i, %last.addr.1.i
  br i1 %cmp9.i, label %if.end.i, label %partitioned

if.end.i:                                         ; preds = %while.end8.i
  store double %9, ptr %first.addr.1.i, align 8
  store double %8, ptr %last.addr.1.i, align 8
  br label %while.body.i

partitioned:                         ; preds = %while.end8.i
  call void @qsd(ptr %first.addr.1.i, ptr %last.addr.032, i64 %dec)
  %sub.ptr.lhs.cast = ptrtoint ptr %first.addr.1.i to i64
  %sub.ptr.sub = sub i64 %sub.ptr.lhs.cast, %sub.ptr.rhs.cast
  %cmp = icmp slt i64 %sub.ptr.sub, 136
  %cmp1 = icmp eq i64 %dec, 0
  %or.cond = select i1 %cmp, i1 true, i1 %cmp1
  br i1 %or.cond, label %while.end, label %if.end

while.end:                                        ; preds = %partitioned, %entry
  ret void
}

; The doubles themselves, sorted in place, each weighted by where it ends up.
define double @wloss(ptr %x, i64 %n) {
entry:
  %end = getelementptr inbounds double, ptr %x, i64 %n
  call void @qsd(ptr %x, ptr %end, i64 64)
  br label %sum

sum:
  %i = phi i64 [ 0, %entry ], [ %i.next, %sum ]
  %acc = phi double [ 0.000000e+00, %entry ], [ %acc.next, %sum ]
  %xi = getelementptr inbounds double, ptr %x, i64 %i
  %v = load double, ptr %xi, align 8
  %r = urem i64 %i, 7
  %r1 = add nuw nsw i64 %r, 1
  %w = uitofp i64 %r1 to double
  %t = fmul double %v, %w
  %acc.next = fadd double %acc, %t
  %i.next = add nuw i64 %i, 1
  %summed = icmp eq i64 %i.next, %n
  br i1 %summed, label %done, label %sum

done:
  ret double %acc.next
}

define void @wtest(ptr %x, ptr %dx, i64 %n) {
  call void (...) @__enzyme_autodiff(ptr @wloss, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i64 %n)
  ret void
}

; The third sorts indices by keys it only compares, and adds the key at each
; round's first position. The indices are a constant argument, so the
; partition and its scans are wholly inactive and their reverse runs a single
; iteration; the first position each recursive call is given must still be
; rebuilt from the scan's trip count at the partition's last round, not its
; first.
define internal double @qsk(ptr %p, ptr %k, i64 %first, i64 %last, i64 %depth) {
entry:
  %p.prev = getelementptr i8, ptr %p, i64 -8
  %len = sub nsw i64 %last, %first
  %short = icmp slt i64 %len, 17
  %spent = icmp eq i64 %depth, 0
  %stop = or i1 %short, %spent
  br i1 %stop, label %done, label %rounds.ph

rounds.ph:
  %kfirst = getelementptr inbounds double, ptr %k, i64 %first
  %first1 = add nsw i64 %first, 1
  %pfirst1 = getelementptr inbounds i64, ptr %p, i64 %first1
  %pfirst = getelementptr i64, ptr %p, i64 %first
  br label %round

round:
  %len.r = phi i64 [ %len, %rounds.ph ], [ %len.next, %recurse ]
  %last.r = phi i64 [ %last, %rounds.ph ], [ %cut, %recurse ]
  %s = phi double [ 0.000000e+00, %rounds.ph ], [ %s.next, %recurse ]
  %depth.r = phi i64 [ %depth, %rounds.ph ], [ %dec, %recurse ]
  %kf = load double, ptr %kfirst, align 8
  %s.k = fadd double %s, %kf
  %dec = add nsw i64 %depth.r, -1
  %half = lshr i64 %len.r, 1
  %ia = load i64, ptr %pfirst1, align 8
  %ka.p = getelementptr inbounds double, ptr %k, i64 %ia
  %ka = load double, ptr %ka.p, align 8
  %pmid = getelementptr i64, ptr %pfirst, i64 %half
  %ib = load i64, ptr %pmid, align 8
  %kb.p = getelementptr inbounds double, ptr %k, i64 %ib
  %kb = load double, ptr %kb.p, align 8
  %ab = fcmp olt double %ka, %kb
  %plast = getelementptr i64, ptr %p.prev, i64 %last.r
  %ic = load i64, ptr %plast, align 8
  %kc.p = getelementptr inbounds double, ptr %k, i64 %ic
  %kc = load double, ptr %kc.p, align 8
  br i1 %ab, label %ab.lt, label %ab.ge

ab.lt:
  %bc = fcmp olt double %kb, %kc
  br i1 %bc, label %pick.b, label %ab.lt.c

pick.b:
  %r.b = load i64, ptr %pfirst, align 8
  store i64 %ib, ptr %pfirst, align 8
  store i64 %r.b, ptr %pmid, align 8
  br label %partition

ab.lt.c:
  %ac = fcmp olt double %ka, %kc
  %r.ac = load i64, ptr %pfirst, align 8
  br i1 %ac, label %pick.c, label %pick.a

pick.c:
  store i64 %ic, ptr %pfirst, align 8
  store i64 %r.ac, ptr %plast, align 8
  br label %partition

pick.a:
  store i64 %ia, ptr %pfirst, align 8
  store i64 %r.ac, ptr %pfirst1, align 8
  br label %partition

ab.ge:
  %ac2 = fcmp olt double %ka, %kc
  br i1 %ac2, label %pick.a2, label %ab.ge.c

pick.a2:
  %r.a2 = load i64, ptr %pfirst, align 8
  store i64 %ia, ptr %pfirst, align 8
  store i64 %r.a2, ptr %pfirst1, align 8
  br label %partition

ab.ge.c:
  %bc2 = fcmp olt double %kb, %kc
  %r.bc = load i64, ptr %pfirst, align 8
  br i1 %bc2, label %pick.c2, label %pick.b2

pick.c2:
  store i64 %ic, ptr %pfirst, align 8
  store i64 %r.bc, ptr %plast, align 8
  br label %partition

pick.b2:
  store i64 %ib, ptr %pfirst, align 8
  store i64 %r.bc, ptr %pmid, align 8
  br label %partition

partition:
  %hi = phi i64 [ %down, %swap ], [ %last.r, %pick.b ], [ %last.r, %pick.c ], [ %last.r, %pick.a ], [ %last.r, %pick.a2 ], [ %last.r, %pick.c2 ], [ %last.r, %pick.b2 ]
  %lo = phi i64 [ %up.next, %swap ], [ %first1, %pick.b ], [ %first1, %pick.c ], [ %first1, %pick.a ], [ %first1, %pick.a2 ], [ %first1, %pick.c2 ], [ %first1, %pick.b2 ]
  %ipiv = load i64, ptr %pfirst, align 8
  %kpiv.p = getelementptr inbounds double, ptr %k, i64 %ipiv
  %kpiv = load double, ptr %kpiv.p, align 8
  br label %scanup

scanup:
  %up = phi i64 [ %lo, %partition ], [ %up.next, %scanup ]
  %pup = getelementptr inbounds i64, ptr %p, i64 %up
  %iup = load i64, ptr %pup, align 8
  %kup.p = getelementptr inbounds double, ptr %k, i64 %iup
  %kup = load double, ptr %kup.p, align 8
  %below = fcmp olt double %kup, %kpiv
  %up.next = add nsw i64 %up, 1
  br i1 %below, label %scanup, label %scandown.ph

scandown.ph:
  %pup.end = getelementptr inbounds i64, ptr %p, i64 %up
  br label %scandown

scandown:
  %dn = phi i64 [ %down, %scandown ], [ %hi, %scandown.ph ]
  %down = add nsw i64 %dn, -1
  %pdown = getelementptr inbounds i64, ptr %p, i64 %down
  %idown = load i64, ptr %pdown, align 8
  %kdown.p = getelementptr inbounds double, ptr %k, i64 %idown
  %kdown = load double, ptr %kdown.p, align 8
  %above = fcmp olt double %kpiv, %kdown
  br i1 %above, label %scandown, label %met

met:
  %crossed = icmp slt i64 %up, %down
  br i1 %crossed, label %swap, label %recurse

swap:
  %pdown.s = getelementptr inbounds i64, ptr %p, i64 %down
  store i64 %idown, ptr %pup.end, align 8
  store i64 %iup, ptr %pdown.s, align 8
  br label %partition

recurse:
  %cut = phi i64 [ %up, %met ]
  %right = call double @qsk(ptr %p, ptr %k, i64 %cut, i64 %last.r, i64 %dec)
  %s.next = fadd double %s.k, %right
  %len.next = sub nsw i64 %cut, %first
  %short.next = icmp slt i64 %len.next, 17
  %spent.next = icmp eq i64 %dec, 0
  %stop.next = select i1 %short.next, i1 true, i1 %spent.next
  br i1 %stop.next, label %done, label %round

done:
  %res = phi double [ 0.000000e+00, %entry ], [ %s.next, %recurse ]
  ret double %res
}

; The sum of the keys at the first position of each round of each call.
define double @kloss(ptr %x, ptr %p, i64 %n) {
entry:
  br label %fill

fill:
  %i = phi i64 [ 0, %entry ], [ %i.next, %fill ]
  %slot = getelementptr inbounds i64, ptr %p, i64 %i
  store i64 %i, ptr %slot, align 8
  %i.next = add nuw nsw i64 %i, 1
  %filled = icmp eq i64 %i.next, %n
  br i1 %filled, label %sort, label %fill

sort:
  %s = call double @qsk(ptr %p, ptr %x, i64 0, i64 %n, i64 64)
  ret double %s
}

define void @ktest(ptr %x, ptr %dx, ptr %p, i64 %n) {
  call void (...) @__enzyme_autodiff(ptr @kloss, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %p, metadata !"enzyme_const", i64 %n)
  ret void
}

; Each x[k] is summed once, so every partial derivative of loss is one (exit
; code bit 1). Then each partial derivative of wloss is the weight of the
; position its double was moved to (bit 2). Each partial derivative of kloss
; counts the rounds starting at its key's position, so the sum of each key
; times its derivative is kloss itself (bit 4).
define i32 @main() {
entry:
  %x = call ptr @malloc(i64 8024)
  %dx = call ptr @malloc(i64 8024)
  br label %init

init:
  %i = phi i64 [ 0, %entry ], [ %i.next, %init ]
  %xi = getelementptr inbounds double, ptr %x, i64 %i
  %fi = sitofp i64 %i to double
  store double %fi, ptr %xi, align 8
  %dxi = getelementptr inbounds double, ptr %dx, i64 %i
  store double 0.000000e+00, ptr %dxi, align 8
  %i.next = add nuw i64 %i, 1
  %inited = icmp eq i64 %i.next, 1003
  br i1 %inited, label %grad, label %init

grad:
  call void @test(ptr %x, ptr %dx, i64 1003)
  br label %check

check:
  %j = phi i64 [ 0, %grad ], [ %j.next, %check ]
  %bad = phi i32 [ 0, %grad ], [ %bad.next, %check ]
  %dxj = getelementptr inbounds double, ptr %dx, i64 %j
  %d = load double, ptr %dxj, align 8
  %wrong = fcmp une double %d, 1.000000e+00
  %w = zext i1 %wrong to i32
  %bad.next = or i32 %bad, %w
  %j.next = add nuw i64 %j, 1
  %checked = icmp eq i64 %j.next, 1003
  br i1 %checked, label %sorted, label %check

sorted:
  %y = call ptr @malloc(i64 8024)
  %pos = call ptr @malloc(i64 8024)
  br label %winit

winit:
  %a = phi i64 [ 0, %sorted ], [ %a.next, %winit ]
  %as = mul i64 %a, 7919
  %av = urem i64 %as, 1003
  %af = uitofp i64 %av to double
  %xa = getelementptr inbounds double, ptr %x, i64 %a
  store double %af, ptr %xa, align 8
  %ya = getelementptr inbounds double, ptr %y, i64 %a
  store double %af, ptr %ya, align 8
  %dxa = getelementptr inbounds double, ptr %dx, i64 %a
  store double 0.000000e+00, ptr %dxa, align 8
  %a.next = add nuw i64 %a, 1
  %winited = icmp eq i64 %a.next, 1003
  br i1 %winited, label %wgrad, label %winit

wgrad:
  call void @wtest(ptr %x, ptr %dx, i64 1003)
  br label %wpos

wpos:
  %b = phi i64 [ 0, %wgrad ], [ %b.next, %wpos ]
  %xb = getelementptr inbounds double, ptr %x, i64 %b
  %xbv = load double, ptr %xb, align 8
  %vb = fptoui double %xbv to i64
  %posb = getelementptr inbounds i64, ptr %pos, i64 %vb
  store i64 %b, ptr %posb, align 8
  %b.next = add nuw i64 %b, 1
  %posed = icmp eq i64 %b.next, 1003
  br i1 %posed, label %wcheck, label %wpos

wcheck:
  %c = phi i64 [ 0, %wpos ], [ %c.next, %wcheck ]
  %bad2 = phi i32 [ %bad.next, %wpos ], [ %bad2.next, %wcheck ]
  %yc = getelementptr inbounds double, ptr %y, i64 %c
  %ycv = load double, ptr %yc, align 8
  %vc = fptoui double %ycv to i64
  %posc = getelementptr inbounds i64, ptr %pos, i64 %vc
  %pc = load i64, ptr %posc, align 8
  %rc = urem i64 %pc, 7
  %rc1 = add nuw nsw i64 %rc, 1
  %want = uitofp i64 %rc1 to double
  %dxc = getelementptr inbounds double, ptr %dx, i64 %c
  %dc = load double, ptr %dxc, align 8
  %wrong2 = fcmp une double %dc, %want
  %w2 = select i1 %wrong2, i32 2, i32 0
  %bad2.next = or i32 %bad2, %w2
  %c.next = add nuw i64 %c, 1
  %wchecked = icmp eq i64 %c.next, 1003
  br i1 %wchecked, label %kinit, label %wcheck

kinit:
  %e = phi i64 [ 0, %wcheck ], [ %e.next, %kinit ]
  %es = mul i64 %e, 7919
  %ev = urem i64 %es, 1003
  %ef = uitofp i64 %ev to double
  %xe = getelementptr inbounds double, ptr %x, i64 %e
  store double %ef, ptr %xe, align 8
  %dxe = getelementptr inbounds double, ptr %dx, i64 %e
  store double 0.000000e+00, ptr %dxe, align 8
  %e.next = add nuw i64 %e, 1
  %kinited = icmp eq i64 %e.next, 1003
  br i1 %kinited, label %kgrad, label %kinit

kgrad:
  %p = call ptr @malloc(i64 8024)
  call void @ktest(ptr %x, ptr %dx, ptr %p, i64 1003)
  %kl = call double @kloss(ptr %x, ptr %p, i64 1003)
  br label %kdot

kdot:
  %f = phi i64 [ 0, %kgrad ], [ %f.next, %kdot ]
  %dot = phi double [ 0.000000e+00, %kgrad ], [ %dot.next, %kdot ]
  %xf = getelementptr inbounds double, ptr %x, i64 %f
  %xfv = load double, ptr %xf, align 8
  %dxf = getelementptr inbounds double, ptr %dx, i64 %f
  %df = load double, ptr %dxf, align 8
  %term = fmul double %xfv, %df
  %dot.next = fadd double %dot, %term
  %f.next = add nuw i64 %f, 1
  %dotted = icmp eq i64 %f.next, 1003
  br i1 %dotted, label %kcheck, label %kdot

kcheck:
  %wrong3 = fcmp une double %dot.next, %kl
  %w3 = select i1 %wrong3, i32 4, i32 0
  %bad3 = or i32 %bad2.next, %w3
  ret i32 %bad3
}
