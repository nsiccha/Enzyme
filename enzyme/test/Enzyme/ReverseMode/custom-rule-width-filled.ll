; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;FULL;//" %s | %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify" -S | FileCheck %s --check-prefix=FULL; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;SHORT;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=SHORT; fi

; A rule that clears its result and then adds into it (y = A x, one column after
; the other) reads only what the same call has written, so it can be called once
; per shadow. If it clears one number too few, the next call adds to what the
; call before it left there.

@__enzyme_register_gradient_mv = global [3 x ptr] [ptr @mv, ptr @mv_aug, ptr @mv_rev]

define internal void @mv(ptr noalias %x, ptr noalias %y, i64 %n) {
entry:
  call void @mv_aug(ptr %x, ptr %x, ptr %y, ptr %y, i64 %n, i64 %n)
  ret void
}

define internal void @mv_aug(ptr noalias %x, ptr %dx, ptr noalias %y, ptr %dy, i64 %n, i64 %dn) {
entry:
  %run = icmp sgt i64 %n, 0
  br i1 %run, label %clear, label %exit

clear:
;FULL;  %len = shl i64 %n, 3
;SHORT;  %n1 = sub i64 %n, 1
;SHORT;  %len = shl i64 %n1, 3
  call void @llvm.memset.p0.i64(ptr %y, i8 0, i64 %len, i1 false)
  br label %outer

outer:
  %j = phi i64 [ 0, %clear ], [ %j1, %next ]
  %xp = getelementptr inbounds double, ptr %x, i64 %j
  %xv = load double, ptr %xp
  br label %inner

inner:
  %i = phi i64 [ 0, %outer ], [ %i1, %inner ]
  %yp = getelementptr inbounds double, ptr %y, i64 %i
  %yv = load double, ptr %yp
  %ys = fadd double %yv, %xv
  store double %ys, ptr %yp
  %i1 = add nuw nsw i64 %i, 1
  %idone = icmp eq i64 %i1, %n
  br i1 %idone, label %next, label %inner

next:
  %j1 = add nuw nsw i64 %j, 1
  %jdone = icmp eq i64 %j1, %n
  br i1 %jdone, label %exit, label %outer

exit:
  ret void
}

declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)

define internal void @mv_rev(ptr %x, ptr %dx, ptr %y, ptr %dy, i64 %n, i64 %dn) {
entry:
  ret void
}

define void @f(ptr %x, ptr %y, i64 %n) {
entry:
  call void @mv(ptr %x, ptr %y, i64 %n)
  ret void
}

define void @caller(ptr %x, ptr %dx, ptr %dx2, ptr %y, ptr %dy, ptr %dy2, i64 %n) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr %x, ptr %dx, ptr %dx2, metadata !"enzyme_dup", ptr %y, ptr %dy, ptr %dy2, metadata !"enzyme_const", i64 %n)
  ret void
}

declare void @__enzyme_autodiff(...)

; FULL: define internal void @batchaugment_mv(

; SHORT: Enzyme: Cannot use the custom rule of mv for several shadows at once (enzyme_width).
; SHORT-NEXT: The augmented forward pass mv_aug reads and writes the memory of parameter 2 (y).
