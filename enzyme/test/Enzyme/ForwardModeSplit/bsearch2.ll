; RUN: %opt < %s %newLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,adce,correlated-propagation,%simplifycfg)" -enzyme-preopt=false -enzyme-detect-readthrow=0 -S | FileCheck %s --check-prefix=EXITPHI
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -enzyme -enzyme-pack-dynamic-caches=false -enzyme-preopt=false -enzyme-loop-exit-phis=0 -enzyme-detect-readthrow=0 -mem2reg -instsimplify -adce -correlated-propagation -simplifycfg -S | FileCheck %s; fi
; RUN: %opt < %s %newLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,adce,correlated-propagation,%simplifycfg)" -enzyme-pack-dynamic-caches=false -enzyme-preopt=false -enzyme-loop-exit-phis=0 -enzyme-detect-readthrow=0 -S | FileCheck %s
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %newLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,adce,correlated-propagation,%simplifycfg)" -enzyme-preopt=false -enzyme-loop-exit-phis=0 -enzyme-detect-readthrow=0 -S | FileCheck %s --check-prefix=PACKED; fi

; Function Attrs: noinline norecurse nounwind uwtable
define  double @f(double* nocapture %x, i64 %n) #0 {
entry:
  br label %loop

loop:
  %j = phi i64 [ %nj, %end ], [ 0, %entry ]
  %sum = phi double [ %nsum, %end ], [ 0.000000e+00, %entry ]
  %nj = add nsw nuw i64 %j, 1
  %g0 = getelementptr inbounds double, double* %x, i64 %j
  br label %body

body:                              ; preds = %entry, %for.cond.cleanup6
  %i = phi i64 [ %next, %body ], [ 0, %loop ]
  %idx = phi i64 [ %nidx, %body ], [ 0, %loop ]
  %gep = getelementptr inbounds double, double* %g0, i64 %i
  %ld = load double, double* %gep, align 8
  %cmp = fcmp oeq double %ld, 3.141592e+00
  %next = add nuw i64 %i, 1
  %int = fptoui double %ld to i64
  %nidx = add nuw i64 %idx, %int
  br i1 %cmp, label %body, label %end

end:
  %gep2 = getelementptr inbounds double, double* %x, i64 %idx
  %ld2 = load double, double* %gep2, align 8
  %nsum = fadd double %ld2, %sum
  %cmp2 = icmp ne i64 %nj, 10
  br i1 %cmp2, label %loop, label %exit

exit:
  ret double %nsum
}

; Function Attrs: noinline nounwind uwtable
define dso_local double @dsumsquare(double* %x, double* %xp, i64 %n) local_unnamed_addr #1 {
entry:
  %call = tail call double (...) @__enzyme_fwdsplit(i8* bitcast (double (double*, i64)* @f to i8*), metadata !"enzyme_nofree", double* %x, double* %xp, i64 %n, i8* null)
  ret double %call
}

declare dso_local double @__enzyme_fwdsplit(...)

attributes #0 = { noinline norecurse nounwind uwtable }
attributes #1 = { noinline nounwind uwtable }


; %idx is only used after the inner loop, so the tape holds one per outer
; iteration, read through a phi at that loop's exit (EXITPHI).

; EXITPHI: define internal double @fwddiffef(double* nocapture %x, double* nocapture %"x'", i64 %n, i8* %tapeArg)
; EXITPHI-NEXT: entry:
; EXITPHI-NEXT:   %0 = bitcast i8* %tapeArg to i64**
; EXITPHI-NEXT:   %[[tape:.+]] = load i64*, i64** %0

; EXITPHI: body:                                             ; preds = %body, %loop
; EXITPHI-NEXT:   %iv1 = phi i64 [ %iv.next2, %body ], [ 0, %loop ]
; EXITPHI-NEXT:   %iv.next2 = add nuw nsw i64 %iv1, 1
; EXITPHI-NEXT:   %gep = getelementptr inbounds double, double* %g0, i64 %iv1
; EXITPHI-NEXT:   %ld = load double, double* %gep, align 8
; EXITPHI-NEXT:   %cmp = fcmp oeq double %ld, 0x400921FAFC8B007A
; EXITPHI-NEXT:   br i1 %cmp, label %body, label %end

; EXITPHI: end:                                              ; preds = %body
; EXITPHI-NEXT:   %[[slot:.+]] = getelementptr inbounds i64, i64* %[[tape]], i64 %iv
; EXITPHI-NEXT:   %[[idx:.+]] = load i64, i64* %[[slot]], align 8
; EXITPHI-NEXT:   %"gep2'ipg" = getelementptr inbounds double, double* %"x'", i64 %[[idx]]

; Without that phi (-enzyme-loop-exit-phis=0) it holds one per inner iteration.
; The inner loop has no trip count at its entry, so by default each cached
; value of all its entries has one buffer (PACKED): a table holds the buffer
; in entry 0 and, behind it, where each of the ten outer iterations starts.
; With -enzyme-pack-dynamic-caches=false the tape holds one buffer per outer
; iteration (CHECK).

; PACKED: define internal double @fwddiffef(double* nocapture %x, double* nocapture %"x'", i64 %n, i8* %tapeArg)
; PACKED-NEXT: entry:
; PACKED-NEXT:   %0 = bitcast i8* %tapeArg to { i64**, double** }*
; PACKED-NEXT:   %truetape = load { i64**, double** }, { i64**, double** }* %0
; PACKED-DAG:    %[[idxs:.+]] = extractvalue { i64**, double** } %truetape, 0
; PACKED-DAG:    %[[lds:.+]] = extractvalue { i64**, double** } %truetape, 1
; PACKED-NEXT:   br label %loop

; PACKED: body:                                             ; preds = %body, %loop
; PACKED-NEXT:   %iv1 = phi i64 [ %iv.next2, %body ], [ 0, %loop ]
; PACKED-NEXT:   %[[row:.+]] = add i64 %iv, 1
; PACKED-NEXT:   %[[slot:.+]] = getelementptr inbounds i64*, i64** %[[idxs]], i64 %[[row]]
; PACKED-NEXT:   %[[saved:.+]] = load i64*, i64** %[[slot]], align 8
; PACKED-NEXT:   %[[start:.+]] = ptrtoint i64* %[[saved]] to i64
; PACKED-NEXT:   %[[buffer:.+]] = load i64*, i64** %[[idxs]], align 8
; PACKED-NEXT:   %[[index:.+]] = add nuw i64 %[[start]], %iv1
; PACKED-NEXT:   %[[value:.+]] = getelementptr inbounds i64, i64* %[[buffer]], i64 %[[index]]
; PACKED-NEXT:   %idx = load i64, i64* %[[value]], align 8, !alias.scope !{{[0-9]+}}, !invariant.group !
; PACKED-NEXT:   %iv.next2 = add nuw nsw i64 %iv1, 1
; PACKED-NEXT:   %[[row2:.+]] = add i64 %iv, 1
; PACKED-NEXT:   %[[slot2:.+]] = getelementptr inbounds double*, double** %[[lds]], i64 %[[row2]]
; PACKED-NEXT:   %[[saved2:.+]] = load double*, double** %[[slot2]], align 8
; PACKED-NEXT:   %[[start2:.+]] = ptrtoint double* %[[saved2]] to i64
; PACKED-NEXT:   %[[buffer2:.+]] = load double*, double** %[[lds]], align 8
; PACKED-NEXT:   %[[index2:.+]] = add nuw i64 %[[start2]], %iv1
; PACKED-NEXT:   %[[value2:.+]] = getelementptr inbounds double, double* %[[buffer2]], i64 %[[index2]]
; PACKED-NEXT:   %ld = load double, double* %[[value2]], align 8, !alias.scope !{{[0-9]+}}, !invariant.group !
; PACKED-NEXT:   %cmp = fcmp oeq double %ld, 0x400921FAFC8B007A
; PACKED-NEXT:   br i1 %cmp, label %body, label %end

; CHECK: define internal double @fwddiffef(double* nocapture %x, double* nocapture %"x'", i64 %n, i8* %tapeArg)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %0 = bitcast i8* %tapeArg to { i64**, double** }*
; CHECK-NEXT:   %truetape = load { i64**, double** }, { i64**, double** }* %0
; CHECK-DAG:    %[[i1:.+]] = extractvalue { i64**, double** } %truetape, 0
; CHECK-DAG:    %[[i2:.+]] = extractvalue { i64**, double** } %truetape, 1
; CHECK-NEXT:   br label %loop

; CHECK: loop:                                             ; preds = %end, %entry
; CHECK-DAG:   %iv = phi i64 [ %iv.next, %end ], [ 0, %entry ]
; CHECK-DAG:   %[[dsum:.+]] = phi {{(fast )?}}double [ %[[i8:.+]], %end ], [ 0.000000e+00, %entry ]
; CHECK-NEXT:   %iv.next = add nuw nsw i64 %iv, 1
; CHECK-NEXT:   br label %body

; CHECK: body:                                             ; preds = %body, %loop
; CHECK-NEXT:   %iv1 = phi i64 [ %iv.next2, %body ], [ 0, %loop ]
; CHECK-NEXT:    %[[i3:.+]] = getelementptr inbounds i64*, i64** %[[i1]], i64 %iv
; CHECK-NEXT:   %[[pre:.+]] = load i64*, i64** %[[i3]], align 8
; CHECK-NEXT:   %[[i5:.+]] = getelementptr inbounds i64, i64* %[[pre]], i64 %iv1
; CHECK-NEXT:   %idx = load i64, i64* %[[i5]], align 8, !alias.scope !{{[0-9]+}}, !invariant.group !
; CHECK-NEXT:   %iv.next2 = add nuw nsw i64 %iv1, 1
; CHECK-DAG:    %[[i4:.+]] = getelementptr inbounds double*, double** %[[i2]], i64 %iv
; CHECK-NEXT:   %[[pre2:.+]] = load double*, double** %[[i4]], align 8
; CHECK-NEXT:   %[[i6:.+]] = getelementptr inbounds double, double* %[[pre2]], i64 %iv1
; CHECK-NEXT:   %ld = load double, double* %[[i6]], align 8, !alias.scope !{{[0-9]+}}, !invariant.group !
; CHECK-NEXT:   %cmp = fcmp oeq double %ld, 0x400921FAFC8B007A
; CHECK-NEXT:   br i1 %cmp, label %body, label %end

; CHECK: end:                                              ; preds = %body
; CHECK-NEXT:   %"gep2'ipg" = getelementptr inbounds double, double* %"x'", i64 %idx
; CHECK-NEXT:   %[[i7:.+]] = load double, double* %"gep2'ipg"
; CHECK-NEXT:   %[[i8]] = fadd fast double %[[i7]], %[[dsum]]
; CHECK-NEXT:   %cmp2 = icmp ne i64 %iv.next, 10
; CHECK-NEXT:   br i1 %cmp2, label %loop, label %exit

; CHECK: exit:                                             ; preds = %end
; CHECK-NEXT:   ret double %[[i8]]
; CHECK-NEXT: }
