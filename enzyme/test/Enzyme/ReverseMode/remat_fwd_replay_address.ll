; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -enzyme-julia-addr-load -S | FileCheck %s; fi

; @typetest is differentiated in split mode, as it is called in a loop. Its
; reverse function @diffetypetest first replays the control flow of the forward
; pass, which branches on the type of %box, a garbage collected allocation made
; within %loop. That depends on the address of %box only, and on nothing loaded
; from it. The reverse pass allocates %box anew and rematerializes it for each
; iteration of %loop, but reads its type from the address that the replay
; caches. The replay must have an initialized allocation of its own, instead of
; testing and caching an undefined pointer.

declare void @__enzyme_autodiff(...)

@type_a = external addrspace(10) global i8
@type_b = external addrspace(10) global i8
@which = global [2 x i64] zeroinitializer, align 8

define internal double @typetest(ptr %x) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %join ]
  %J = phi double [ 0.000000e+00, %entry ], [ %J.next, %join ]
  %wp = getelementptr inbounds i64, ptr @which, i64 %i
  %w = load i64, ptr %wp, align 8
  %xp = getelementptr inbounds double, ptr %x, i64 %i
  %v = load double, ptr %xp, align 8
  %c = icmp eq i64 %w, 0
  br i1 %c, label %a, label %b

a:
  %boxa = call noalias nonnull ptr addrspace(10) @julia.gc_alloc_obj(ptr null, i64 8, ptr addrspace(10) @type_a)
  %square = fmul double %v, %v
  store double %square, ptr addrspace(10) %boxa, align 8
  br label %merge

b:
  %boxb = call noalias nonnull ptr addrspace(10) @julia.gc_alloc_obj(ptr null, i64 8, ptr addrspace(10) @type_b)
  %triple = fmul double %v, 3.000000e+00
  store double %triple, ptr addrspace(10) %boxb, align 8
  br label %merge

merge:
  %box = phi ptr addrspace(10) [ %boxa, %a ], [ %boxb, %b ]
  %tag = call ptr addrspace(10) @julia.typeof(ptr addrspace(10) nocapture %box)
  %isa = icmp eq ptr addrspace(10) %tag, @type_a
  br i1 %isa, label %reada, label %readb

reada:
  %ra = load double, ptr addrspace(10) %box, align 8
  %ra2 = fmul double %ra, %ra
  br label %join

readb:
  %rb = load double, ptr addrspace(10) %box, align 8
  br label %join

join:
  %r = phi double [ %ra2, %reada ], [ %rb, %readb ]
  %J.next = fadd double %J, %r
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, 2
  br i1 %done, label %exit, label %loop

exit:
  ret double %J.next
}

define double @cost(ptr %x, i64 %n) {
entry:
  br label %loop

loop:
  %s = phi i64 [ 0, %entry ], [ %s.next, %loop ]
  %J = phi double [ 0.000000e+00, %entry ], [ %J.next, %loop ]
  %r = call double @typetest(ptr %x)
  %J.next = fadd double %J, %r
  %s.next = add nuw nsw i64 %s, 1
  %done = icmp eq i64 %s.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret double %J.next
}

define void @dcost(ptr %x, ptr %dx, i64 %n) {
entry:
  call void (...) @__enzyme_autodiff(ptr @cost, ptr %x, ptr %dx, i64 %n)
  ret void
}

declare noalias nonnull ptr addrspace(10) @julia.gc_alloc_obj(ptr, i64, ptr addrspace(10))

declare nonnull ptr addrspace(10) @julia.typeof(ptr addrspace(10) nocapture) #0

attributes #0 = { nofree norecurse nounwind memory(none) "enzyme_inactive" "enzyme_no_escaping_allocation" "enzyme_nocache" "enzyme_shouldrecompute" }

; CHECK-LABEL: define internal void @diffetypetest(
; CHECK: a:
; CHECK:   [[BOXA:%.+]] = call noalias nonnull ptr addrspace(10) @julia.gc_alloc_obj(ptr null, i64 8, ptr addrspace(10) @type_a)
; CHECK:   store double %square, ptr addrspace(10) [[BOXA]], align 8
; CHECK: b:
; CHECK:   [[BOXB:%.+]] = call noalias nonnull ptr addrspace(10) @julia.gc_alloc_obj(ptr null, i64 8, ptr addrspace(10) @type_b)
; CHECK:   store double %triple, ptr addrspace(10) [[BOXB]], align 8
; CHECK: merge:
; CHECK:   [[BOX:%.+]] = phi ptr addrspace(10) [ [[BOXA]], %a ], [ [[BOXB]], %b ]
; CHECK:   store ptr addrspace(10) [[BOX]], ptr %{{.+}}, align 8
; CHECK-LABEL: invertentry:
