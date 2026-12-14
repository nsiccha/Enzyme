; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -enzyme -enzyme-pack-dynamic-caches=false -enzyme-preopt=false -enzyme-detect-readthrow=0 -mem2reg -instsimplify -correlated-propagation -adce -simplifycfg -S | FileCheck %s; fi
; RUN: %opt < %s %newLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,correlated-propagation,adce,%simplifycfg)" -enzyme-pack-dynamic-caches=false -enzyme-preopt=false -enzyme-detect-readthrow=0 -S | FileCheck %s
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %newLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,correlated-propagation,adce,%simplifycfg)" -enzyme-preopt=false -enzyme-detect-readthrow=0 -S | FileCheck %s --check-prefix=PACKED; fi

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
  %gep = getelementptr inbounds double, double* %g0, i64 %i
  %ld = load double, double* %gep, align 8
  %cmp = fcmp oeq double %ld, 3.141592e+00
  %next = add nuw i64 %i, 1
  br i1 %cmp, label %body, label %end

end:
  %gep2 = getelementptr inbounds double, double* %x, i64 %i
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


; The inner loop has no trip count at its entry, so by default the branch
; decisions of all its entries share one buffer (PACKED): the tape's table
; holds the buffer in entry 0 and, behind it, where each of the ten outer
; iterations starts. With -enzyme-pack-dynamic-caches=false the tape holds one
; buffer per outer iteration (CHECK).

; PACKED: define internal double @fwddiffef(double* nocapture %x, double* nocapture %"x'", i64 %n, i8* %tapeArg)
; PACKED-NEXT: entry:
; PACKED-NEXT:   %0 = bitcast i8* %tapeArg to i1***
; PACKED-NEXT:   %truetape = load i1**, i1*** %0
; PACKED-NEXT:   br label %loop

; PACKED: body:                                             ; preds = %body, %loop
; PACKED-NEXT:   %iv1 = phi i64 [ %iv.next2, %body ], [ 0, %loop ]
; PACKED-NEXT:   %iv.next2 = add nuw nsw i64 %iv1, 1
; PACKED-NEXT:   %[[row:.+]] = add i64 %iv, 1
; PACKED-NEXT:   %[[slot:.+]] = getelementptr inbounds i1*, i1** %truetape, i64 %[[row]]
; PACKED-NEXT:   %[[saved:.+]] = load i1*, i1** %[[slot]], align 8
; PACKED-NEXT:   %[[start:.+]] = ptrtoint i1* %[[saved]] to i64
; PACKED-NEXT:   %[[buffer:.+]] = load i1*, i1** %truetape, align 8
; PACKED-NEXT:   %[[index:.+]] = add nuw i64 %[[start]], %iv1
; PACKED-NEXT:   %[[value:.+]] = getelementptr inbounds i1, i1* %[[buffer]], i64 %[[index]]
; PACKED-NEXT:   %cmp = load i1, i1* %[[value]], align 1, !alias.scope !{{[0-9]+}}, !invariant.group !
; PACKED-NEXT:   br i1 %cmp, label %body, label %end

; CHECK: define internal double @fwddiffef(double* nocapture %x, double* nocapture %"x'", i64 %n, i8* %tapeArg)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %0 = bitcast i8* %tapeArg to i1***
; CHECK-NEXT:   %truetape = load i1**, i1*** %0
; CHECK-NEXT:   br label %loop

; CHECK: loop:                                             ; preds = %end, %entry
; CHECK-DAG:   %iv = phi i64 [ %iv.next, %end ], [ 0, %entry ]
; CHECK-DAG:   %[[dsum:.+]] = phi {{(fast )?}}double [ %[[i4:.+]], %end ], [ 0.000000e+00, %entry ]
; CHECK-NEXT:   %iv.next = add nuw nsw i64 %iv, 1
; CHECK-NEXT:   br label %body

; CHECK: body:                                             ; preds = %body, %loop
; CHECK-NEXT:   %iv1 = phi i64 [ %iv.next2, %body ], [ 0, %loop ]
; CHECK-NEXT:   %iv.next2 = add nuw nsw i64 %iv1, 1
; CHECK-NEXT:   %[[i1:.+]] = getelementptr inbounds i1*, i1** %truetape, i64 %iv
; CHECK-NEXT:   %[[pre:.+]] = load i1*, i1** %[[i1]], align 8
; CHECK-NEXT:   %[[i2:.+]] = getelementptr inbounds i1, i1* %[[pre]], i64 %iv1
; CHECK-NEXT:   %cmp = load i1, i1* %[[i2]], align 1, !alias.scope !{{[0-9]+}}, !invariant.group !
; CHECK-NEXT:   br i1 %cmp, label %body, label %end

; CHECK: end:                                              ; preds = %body
; CHECK-NEXT:   %"gep2'ipg" = getelementptr inbounds double, double* %"x'", i64 %iv1
; CHECK-NEXT:   %[[i3:.+]] = load double, double* %"gep2'ipg"
; CHECK-NEXT:   %[[i4]] = fadd fast double %[[i3]], %[[dsum]]
; CHECK-NEXT:   %cmp2 = icmp ne i64 %iv.next, 10
; CHECK-NEXT:   br i1 %cmp2, label %loop, label %exit

; CHECK: exit:                                             ; preds = %end
; CHECK-NEXT:   ret double %[[i4]]
; CHECK-NEXT: }
