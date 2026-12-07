; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s; fi

; A private output buffer allocated after either of two calls cannot overwrite
; their inputs, also when the function goes on for more blocks than
; llvm::isPotentiallyReachable explores (32) after the buffer's last use: that
; use cannot run before either call.

declare void @__enzyme_autodiff(...)
declare noalias ptr @enzyme_allocator(i64) #0
declare void @free(ptr)
declare void @consume(ptr) readonly nofree "enzyme_inactive"

define internal double @sqdist(ptr %arr, double %m) {
entry:
  %data = load ptr, ptr %arr
  %np = getelementptr inbounds i8, ptr %arr, i64 8
  %n = load i64, ptr %np
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %acc = phi double [ 0.0, %entry ], [ %acc.next, %loop ]
  %p = getelementptr inbounds double, ptr %data, i64 %i
  %y = load double, ptr %p
  %d = fsub double %y, %m
  %sq = fmul double %d, %d
  %acc.next = fadd double %acc, %sq
  %inc = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %inc, %n
  br i1 %done, label %exit, label %loop
exit:
  ret double %acc.next
}

define double @f(ptr %arr, double %m, i1 %which) {
entry:
  br i1 %which, label %left, label %right
left:
  %rl = call double @sqdist(ptr %arr, double %m)
  br label %merge
right:
  %h = fmul double %m, 5.000000e-01
  %rr = call double @sqdist(ptr %arr, double %h)
  br label %merge
merge:
  %r = phi double [ %rl, %left ], [ %rr, %right ]
  %obj = call noalias ptr @enzyme_allocator(i64 16), !enzyme_deallocator_fn !0
  %buffer = load ptr, ptr %obj
  %np = getelementptr inbounds i8, ptr %obj, i64 8
  store i64 1, ptr %np
  store double 0.0, ptr %buffer
  call void @consume(ptr %obj)
  br label %b0
b0:
  %c0 = fcmp olt double %r, 1.0
  br i1 %c0, label %b1, label %done
b1:
  %c1 = fcmp olt double %r, 2.0
  br i1 %c1, label %b2, label %done
b2:
  %c2 = fcmp olt double %r, 3.0
  br i1 %c2, label %b3, label %done
b3:
  %c3 = fcmp olt double %r, 4.0
  br i1 %c3, label %b4, label %done
b4:
  %c4 = fcmp olt double %r, 5.0
  br i1 %c4, label %b5, label %done
b5:
  %c5 = fcmp olt double %r, 6.0
  br i1 %c5, label %b6, label %done
b6:
  %c6 = fcmp olt double %r, 7.0
  br i1 %c6, label %b7, label %done
b7:
  %c7 = fcmp olt double %r, 8.0
  br i1 %c7, label %b8, label %done
b8:
  %c8 = fcmp olt double %r, 9.0
  br i1 %c8, label %b9, label %done
b9:
  %c9 = fcmp olt double %r, 10.0
  br i1 %c9, label %b10, label %done
b10:
  %c10 = fcmp olt double %r, 11.0
  br i1 %c10, label %b11, label %done
b11:
  %c11 = fcmp olt double %r, 12.0
  br i1 %c11, label %b12, label %done
b12:
  %c12 = fcmp olt double %r, 13.0
  br i1 %c12, label %b13, label %done
b13:
  %c13 = fcmp olt double %r, 14.0
  br i1 %c13, label %b14, label %done
b14:
  %c14 = fcmp olt double %r, 15.0
  br i1 %c14, label %b15, label %done
b15:
  %c15 = fcmp olt double %r, 16.0
  br i1 %c15, label %b16, label %done
b16:
  %c16 = fcmp olt double %r, 17.0
  br i1 %c16, label %b17, label %done
b17:
  %c17 = fcmp olt double %r, 18.0
  br i1 %c17, label %b18, label %done
b18:
  %c18 = fcmp olt double %r, 19.0
  br i1 %c18, label %b19, label %done
b19:
  %c19 = fcmp olt double %r, 20.0
  br i1 %c19, label %b20, label %done
b20:
  %c20 = fcmp olt double %r, 21.0
  br i1 %c20, label %b21, label %done
b21:
  %c21 = fcmp olt double %r, 22.0
  br i1 %c21, label %b22, label %done
b22:
  %c22 = fcmp olt double %r, 23.0
  br i1 %c22, label %b23, label %done
b23:
  %c23 = fcmp olt double %r, 24.0
  br i1 %c23, label %b24, label %done
b24:
  %c24 = fcmp olt double %r, 25.0
  br i1 %c24, label %b25, label %done
b25:
  %c25 = fcmp olt double %r, 26.0
  br i1 %c25, label %b26, label %done
b26:
  %c26 = fcmp olt double %r, 27.0
  br i1 %c26, label %b27, label %done
b27:
  %c27 = fcmp olt double %r, 28.0
  br i1 %c27, label %b28, label %done
b28:
  %c28 = fcmp olt double %r, 29.0
  br i1 %c28, label %b29, label %done
b29:
  %c29 = fcmp olt double %r, 30.0
  br i1 %c29, label %b30, label %done
b30:
  %c30 = fcmp olt double %r, 31.0
  br i1 %c30, label %b31, label %done
b31:
  %c31 = fcmp olt double %r, 32.0
  br i1 %c31, label %b32, label %done
b32:
  %c32 = fcmp olt double %r, 33.0
  br i1 %c32, label %b33, label %done
b33:
  %c33 = fcmp olt double %r, 34.0
  br i1 %c33, label %b34, label %done
b34:
  %c34 = fcmp olt double %r, 35.0
  br i1 %c34, label %b35, label %done
b35:
  %c35 = fcmp olt double %r, 36.0
  br i1 %c35, label %b36, label %done
b36:
  %c36 = fcmp olt double %r, 37.0
  br i1 %c36, label %b37, label %done
b37:
  %c37 = fcmp olt double %r, 38.0
  br i1 %c37, label %b38, label %done
b38:
  %c38 = fcmp olt double %r, 39.0
  br i1 %c38, label %b39, label %done
b39:
  %c39 = fcmp olt double %r, 40.0
  br i1 %c39, label %done, label %done
done:
  ret double %r
}

define void @test(ptr %arr, double %m, i1 %which) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_const", ptr %arr, double %m, metadata !"enzyme_const", i1 %which)
  ret void
}

attributes #0 = { inaccessiblememonly "enzyme_allocator"="0" "enzyme_deallocator"="-1" "enzyme_fresh_pointer"="0" "enzyme_inactive" }

!0 = !{ptr @free}

; CHECK: define internal double @augmented_sqdist(ptr nocapture readonly %arr, double %m)
; CHECK-NOT: malloc
; CHECK: }
; CHECK: define internal { double } @diffesqdist(ptr nocapture readonly %arr, double %m, double %differeturn)
; CHECK: %y_unwrap = load double
