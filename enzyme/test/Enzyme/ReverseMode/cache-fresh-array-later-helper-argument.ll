; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s; fi

; As cache-fresh-array-later-helper-result.ll, but one of the two arrays that
; @scaled writes through a phi is the array @same returns, which is its argument
; p, and body passes its argument x as p. As far as body can tell, x may point
; into the matrix A: the later call may overwrite the matrix, so the augmented
; matvec keeps a copy of it.

%view = type { ptr, i64, i64 }

@.free = private unnamed_addr constant [5 x i8] c"free\00"
@.dealloc = private unnamed_addr constant [5 x i8] c"-1,0\00"
@__enzyme_function_like_give = internal global [2 x ptr] [ptr @give, ptr @.free]
@__enzyme_allocation_like_take = internal global [4 x ptr] [ptr @take, ptr inttoptr (i64 1 to ptr), ptr @.dealloc, ptr @give]
@llvm.compiler.used = appending global [2 x ptr] [ptr @__enzyme_function_like_give, ptr @__enzyme_allocation_like_take], section "llvm.metadata"

declare void @__enzyme_autodiff(...)
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)

; A block of at least n bytes from the workspace ws, and its return.
declare ptr @take(ptr, i64)
declare void @give(ptr, ptr)

; r = m * x in a block {data, next, elements...} linked into the context
; {error, first, workspace} before m.data is loaded.
define linkonce_odr { ptr, i64 } @matvec(ptr %ctx, ptr %m, ptr %x) {
entry:
  %rowsp = getelementptr inbounds i8, ptr %m, i64 8
  %rows = load i64, ptr %rowsp, !tbaa !13
  %err = load i32, ptr %ctx, !tbaa !14
  %ok = icmp eq i32 %err, 0
  br i1 %ok, label %alloc, label %exit
alloc:
  %bytes = shl i64 %rows, 3
  %size = add i64 %bytes, 16
  %wsp = getelementptr inbounds i8, ptr %ctx, i64 16
  %ws = load ptr, ptr %wsp, !tbaa !15
  %block = call ptr @take(ptr %ws, i64 %size)
  %none = icmp eq ptr %block, null
  br i1 %none, label %fail, label %start
fail:
  store i32 5, ptr %ctx, !tbaa !14
  br label %exit
start:
  %r = getelementptr inbounds i8, ptr %block, i64 16
  store ptr %r, ptr %block, !tbaa !16
  %firstp = getelementptr inbounds i8, ptr %ctx, i64 8
  %first = load ptr, ptr %firstp, !tbaa !10
  %nextp = getelementptr inbounds i8, ptr %block, i64 8
  store ptr %first, ptr %nextp, !tbaa !17
  store ptr %block, ptr %firstp, !tbaa !10
  call void @llvm.memset.p0.i64(ptr %r, i8 0, i64 %bytes, i1 false)
  %colsp = getelementptr inbounds i8, ptr %m, i64 16
  %cols = load i64, ptr %colsp, !tbaa !18
  %a = load ptr, ptr %m, !tbaa !11
  %xd = load ptr, ptr %x, !tbaa !19
  br label %outer
outer:
  %j = phi i64 [ 0, %start ], [ %j.next, %latch ]
  %xjp = getelementptr inbounds double, ptr %xd, i64 %j
  %xj = load double, ptr %xjp, !tbaa !20
  %off = mul i64 %j, %rows
  %col = getelementptr inbounds double, ptr %a, i64 %off
  br label %inner
inner:
  %i = phi i64 [ 0, %outer ], [ %i.next, %inner ]
  %cp = getelementptr inbounds double, ptr %col, i64 %i
  %c = load double, ptr %cp, !tbaa !20
  %rp = getelementptr inbounds double, ptr %r, i64 %i
  %rv = load double, ptr %rp, !tbaa !20
  %prod = fmul double %c, %xj
  %sum = fadd double %rv, %prod
  store double %sum, ptr %rp, !tbaa !20
  %i.next = add nuw nsw i64 %i, 1
  %idone = icmp eq i64 %i.next, %rows
  br i1 %idone, label %latch, label %inner
latch:
  %j.next = add nuw nsw i64 %j, 1
  %jdone = icmp eq i64 %j.next, %cols
  br i1 %jdone, label %exit, label %outer
exit:
  %res = phi ptr [ null, %entry ], [ null, %fail ], [ %r, %latch ]
  %agg = insertvalue { ptr, i64 } poison, ptr %res, 0
  %agg2 = insertvalue { ptr, i64 } %agg, i64 %rows, 1
  ret { ptr, i64 } %agg2
}

; A new array of n copies of v, as ReactiveKernels' runtime makes one: a block
; is taken from the workspace and linked into the context only when n is not
; 0, so the elements are written through a phi of null and the block's
; elements.
define linkonce_odr { ptr, i64 } @filled(ptr %ctx, i64 %n, double %v, ptr %fallback) {
entry:
  %nonempty = icmp ne i64 %n, 0
  br i1 %nonempty, label %alloc, label %fill
alloc:
  %bytes = shl i64 %n, 3
  %size = add i64 %bytes, 16
  %wsp = getelementptr inbounds i8, ptr %ctx, i64 16
  %ws = load ptr, ptr %wsp, !tbaa !15
  %block = call ptr @take(ptr %ws, i64 %size)
  %none = icmp eq ptr %block, null
  br i1 %none, label %fail, label %link
fail:
  store i32 5, ptr %ctx, !tbaa !14
  br label %exit
link:
  %r = getelementptr inbounds i8, ptr %block, i64 16
  store ptr %r, ptr %block, !tbaa !16
  %firstp = getelementptr inbounds i8, ptr %ctx, i64 8
  %first = load ptr, ptr %firstp, !tbaa !10
  %nextp = getelementptr inbounds i8, ptr %block, i64 8
  store ptr %first, ptr %nextp, !tbaa !17
  store ptr %block, ptr %firstp, !tbaa !10
  br label %fill
fill:
  %data = phi ptr [ null, %entry ], [ %r, %link ]
  %elems = getelementptr i8, ptr %data, i64 -8
  br i1 %nonempty, label %loop, label %exit
loop:
  %i = phi i64 [ 1, %fill ], [ %i.next, %loop ]
  %dp = getelementptr double, ptr %elems, i64 %i
  store double %v, ptr %dp, !tbaa !20
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp sgt i64 %i.next, %n
  br i1 %done, label %exit, label %loop
exit:
  %res = phi ptr [ null, %fail ], [ null, %fill ], [ %data, %loop ]
  %agg = insertvalue { ptr, i64 } poison, ptr %res, 0
  %agg2 = insertvalue { ptr, i64 } %agg, i64 %n, 1
  ret { ptr, i64 } %agg2
}

; The array p as it is, with length n.
define linkonce_odr { ptr, i64 } @same(ptr %p, i64 %n) {
entry:
  %agg = insertvalue { ptr, i64 } poison, ptr %p, 0
  %agg2 = insertvalue { ptr, i64 } %agg, i64 %n, 1
  ret { ptr, i64 } %agg2
}

; Writes into an array @filled returns and, through a phi, into either a
; second one or the array p as it is.
define linkonce_odr { ptr, i64 } @scaled(ptr %ctx, i64 %n, double %v, i1 %twice, ptr %p) {
entry:
  %t = call { ptr, i64 } @filled(ptr %ctx, i64 %n, double 0.0, ptr null)
  br i1 %twice, label %again, label %join
again:
  %u = call { ptr, i64 } @same(ptr %p, i64 %n)
  br label %join
join:
  %res = phi { ptr, i64 } [ %t, %entry ], [ %u, %again ]
  %td = extractvalue { ptr, i64 } %t, 0
  %rd = extractvalue { ptr, i64 } %res, 0
  %nonempty = icmp ne i64 %n, 0
  br i1 %nonempty, label %write, label %exit
write:
  store double %v, ptr %td, !tbaa !20
  store double %v, ptr %rd, !tbaa !20
  br label %exit
exit:
  ret { ptr, i64 } %res
}

define double @body(ptr %A, i64 %rows, i64 %cols, ptr %x, ptr %ws) {
entry:
  %xa = alloca { ptr, i64 }
  %ctx = alloca { i32, ptr, ptr }
  %m = alloca %view
  store ptr %x, ptr %xa
  %xnp = getelementptr inbounds i8, ptr %xa, i64 8
  store i64 %cols, ptr %xnp
  store i32 0, ptr %ctx
  %firstp = getelementptr inbounds i8, ptr %ctx, i64 8
  store ptr null, ptr %firstp
  %wsp = getelementptr inbounds i8, ptr %ctx, i64 16
  store ptr %ws, ptr %wsp
  store ptr %A, ptr %m
  %mrows = getelementptr inbounds i8, ptr %m, i64 8
  store i64 %rows, ptr %mrows
  %mcols = getelementptr inbounds i8, ptr %m, i64 16
  store i64 %cols, ptr %mcols
  %y = call { ptr, i64 } @matvec(ptr %ctx, ptr %m, ptr %xa)
  %yd = extractvalue { ptr, i64 } %y, 0
  %twice = icmp sgt i64 %cols, 1
  %ones = call { ptr, i64 } @scaled(ptr %ctx, i64 %rows, double 1.0, i1 %twice, ptr %x)
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %s = phi double [ 0.0, %entry ], [ %s.next, %loop ]
  %yp = getelementptr inbounds double, ptr %yd, i64 %i
  %yv = load double, ptr %yp
  %sq = fmul double %yv, %yv
  %s.next = fadd double %s, %sq
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, %rows
  br i1 %done, label %release, label %loop
release:
  %first = load ptr, ptr %firstp
  %empty = icmp eq ptr %first, null
  br i1 %empty, label %exit, label %free
free:
  %node = phi ptr [ %first, %release ], [ %next, %free ]
  %nextp = getelementptr inbounds i8, ptr %node, i64 8
  %next = load ptr, ptr %nextp
  call void @give(ptr %node, ptr %ws)
  %last = icmp eq ptr %next, null
  br i1 %last, label %exit, label %free
exit:
  ret double %s.next
}

define void @test(ptr %A, i64 %rows, i64 %cols, ptr %x, ptr %dx, ptr %ws) {
entry:
  call void (...) @__enzyme_autodiff(ptr @body, metadata !"enzyme_const", ptr %A, i64 %rows, i64 %cols, ptr %x, ptr %dx, metadata !"enzyme_const", ptr %ws)
  ret void
}

!0 = !{!"Simple C++ TBAA"}
!1 = !{!"omnipotent char", !0, i64 0}
!2 = !{!"any pointer", !1, i64 0}
!3 = !{!"p1 owner", !2, i64 0}
!4 = !{!"p1 double", !2, i64 0}
!5 = !{!"int", !1, i64 0}
!6 = !{!"p1 workspace", !2, i64 0}
!7 = !{!"context", !5, i64 0, !3, i64 8, !6, i64 16}
!8 = !{!"long", !1, i64 0}
!9 = !{!"matrix_view", !4, i64 0, !8, i64 8, !8, i64 16}
!10 = !{!7, !3, i64 8}
!11 = !{!9, !4, i64 0}
!12 = !{!2, !2, i64 0}
!13 = !{!9, !8, i64 8}
!14 = !{!7, !5, i64 0}
!15 = !{!7, !6, i64 16}
!21 = !{!"owner", !4, i64 0, !3, i64 8}
!16 = !{!21, !4, i64 0}
!17 = !{!21, !3, i64 8}
!18 = !{!9, !8, i64 16}
!22 = !{!"array", !4, i64 0, !8, i64 8}
!19 = !{!22, !4, i64 0}
!23 = !{!"double", !1, i64 0}
!20 = !{!23, !23, i64 0}

; CHECK: define internal {{.*}} @augmented_matvec{{.*}}(
; CHECK-NOT: {{^}}}{{$}}
; CHECK: call {{.*}}@malloc
