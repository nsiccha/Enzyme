; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s; fi

; As cache-fresh-array-later-helper-sret.ll, but @scaled's slot %u is also
; written by @dataof, which returns through it as its sret result the data
; pointer of an array it receives, and body passes the array of its argument x
; (as cache-fresh-array-later-helper-argument.ll passes x by value): @scaled
; then writes through what it loads from %u into x's data. As far as body can
; tell, x may point into the matrix A. That slot does not hold only memory new
; to body, so the later call may overwrite the matrix, and the augmented matvec
; keeps a copy of it.

target datalayout = "e-m:e-p:32:32-p10:8:8-p20:8:8-i64:64-i128:128-n32:64-S128-ni:1:10:20"
target triple = "wasm32-unknown-wasip1"

%view = type { ptr, i64, i64 }
%array = type { ptr, i64 }

@.free = private unnamed_addr constant [5 x i8] c"free\00"
@.dealloc = private unnamed_addr constant [5 x i8] c"-1,0\00"
@__enzyme_function_like_give = internal global [2 x ptr] [ptr @give, ptr @.free]
@__enzyme_allocation_like_take = internal global [4 x ptr] [ptr @take, ptr inttoptr (i32 1 to ptr), ptr @.dealloc, ptr @give]
@llvm.compiler.used = appending global [2 x ptr] [ptr @__enzyme_function_like_give, ptr @__enzyme_allocation_like_take], section "llvm.metadata"

declare void @__enzyme_autodiff(...)
declare void @llvm.memset.p0.i32(ptr, i8, i32, i1)
declare void @llvm.memcpy.p0.p0.i32(ptr, ptr, i32, i1)
declare void @llvm.lifetime.start.p0(i64, ptr)
declare void @llvm.lifetime.end.p0(i64, ptr)

; A block of at least n bytes from the workspace ws, and its return.
declare ptr @take(ptr, i32)
declare void @give(ptr, ptr)

; r = m * x in a block {data, next, pad, elements...} linked into the context
; {error, first, workspace} before m.data is loaded, returned through out.
define linkonce_odr void @matvec(ptr noalias sret(%array) align 8 %out, ptr %ctx, ptr %m, ptr %x) {
entry:
  %rowsp = getelementptr inbounds i8, ptr %m, i32 8
  %rows = load i64, ptr %rowsp, !tbaa !13
  %err = load i32, ptr %ctx, !tbaa !14
  %ok = icmp eq i32 %err, 0
  br i1 %ok, label %alloc, label %exit
alloc:
  %rows32 = trunc i64 %rows to i32
  %bytes = shl i32 %rows32, 3
  %size = add i32 %bytes, 16
  %wsp = getelementptr inbounds i8, ptr %ctx, i32 8
  %ws = load ptr, ptr %wsp, !tbaa !15
  %block = call ptr @take(ptr %ws, i32 %size)
  %none = icmp eq ptr %block, null
  br i1 %none, label %fail, label %start
fail:
  store i32 5, ptr %ctx, !tbaa !14
  br label %exit
start:
  %r = getelementptr inbounds i8, ptr %block, i32 16
  store ptr %r, ptr %block, !tbaa !16
  %firstp = getelementptr inbounds i8, ptr %ctx, i32 4
  %first = load ptr, ptr %firstp, !tbaa !10
  %nextp = getelementptr inbounds i8, ptr %block, i32 4
  store ptr %first, ptr %nextp, !tbaa !17
  store ptr %block, ptr %firstp, !tbaa !10
  call void @llvm.memset.p0.i32(ptr %r, i8 0, i32 %bytes, i1 false)
  %colsp = getelementptr inbounds i8, ptr %m, i32 16
  %cols = load i64, ptr %colsp, !tbaa !18
  %a = load ptr, ptr %m, !tbaa !11
  %xd = load ptr, ptr %x, !tbaa !19
  br label %outer
outer:
  %j = phi i64 [ 0, %start ], [ %j.next, %latch ]
  %j32 = trunc i64 %j to i32
  %xjp = getelementptr inbounds double, ptr %xd, i32 %j32
  %xj = load double, ptr %xjp, !tbaa !20
  %off = mul i64 %j, %rows
  %off32 = trunc i64 %off to i32
  %col = getelementptr inbounds double, ptr %a, i32 %off32
  br label %inner
inner:
  %i = phi i64 [ 0, %outer ], [ %i.next, %inner ]
  %i32 = trunc i64 %i to i32
  %cp = getelementptr inbounds double, ptr %col, i32 %i32
  %c = load double, ptr %cp, !tbaa !20
  %rp = getelementptr inbounds double, ptr %r, i32 %i32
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
  %len = phi i64 [ 0, %entry ], [ 0, %fail ], [ %rows, %latch ]
  store ptr %res, ptr %out, !tbaa !19
  %lenp = getelementptr inbounds i8, ptr %out, i32 8
  store i64 %len, ptr %lenp, !tbaa !24
  ret void
}

; A new array of n copies of v, as ReactiveKernels' runtime makes one,
; returned through out: a block is taken from the workspace and linked into
; the context only when n is not 0, so the elements are written through a phi
; of null and the block's elements.
define linkonce_odr void @filled(ptr noalias sret(%array) align 8 %out, ptr %ctx, i64 %n, double %v) {
entry:
  %nonempty = icmp ne i64 %n, 0
  br i1 %nonempty, label %alloc, label %fill
alloc:
  %n32 = trunc i64 %n to i32
  %bytes = shl i32 %n32, 3
  %size = add i32 %bytes, 16
  %wsp = getelementptr inbounds i8, ptr %ctx, i32 8
  %ws = load ptr, ptr %wsp, !tbaa !15
  %block = call ptr @take(ptr %ws, i32 %size)
  %none = icmp eq ptr %block, null
  br i1 %none, label %fail, label %link
fail:
  store i32 5, ptr %ctx, !tbaa !14
  br label %exit
link:
  %r = getelementptr inbounds i8, ptr %block, i32 16
  store ptr %r, ptr %block, !tbaa !16
  %firstp = getelementptr inbounds i8, ptr %ctx, i32 4
  %first = load ptr, ptr %firstp, !tbaa !10
  %nextp = getelementptr inbounds i8, ptr %block, i32 4
  store ptr %first, ptr %nextp, !tbaa !17
  store ptr %block, ptr %firstp, !tbaa !10
  br label %fill
fill:
  %data = phi ptr [ null, %entry ], [ %r, %link ]
  %elems = getelementptr i8, ptr %data, i32 -8
  br i1 %nonempty, label %loop, label %exit
loop:
  %i = phi i64 [ 1, %fill ], [ %i.next, %loop ]
  %i32 = trunc i64 %i to i32
  %dp = getelementptr double, ptr %elems, i32 %i32
  store double %v, ptr %dp, !tbaa !20
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp sgt i64 %i.next, %n
  br i1 %done, label %exit, label %loop
exit:
  %res = phi ptr [ null, %fail ], [ null, %fill ], [ %data, %loop ]
  %len = phi i64 [ 0, %fail ], [ 0, %fill ], [ %n, %loop ]
  store ptr %res, ptr %out, !tbaa !19
  %lenp = getelementptr inbounds i8, ptr %out, i32 8
  store i64 %len, ptr %lenp, !tbaa !24
  ret void
}

; The array p, returned through out.
define linkonce_odr void @dataof(ptr noalias sret(%array) align 8 %out, ptr %p) {
entry:
  %a = load ptr, ptr %p, !tbaa !19
  store ptr %a, ptr %out, !tbaa !19
  %lenpp = getelementptr inbounds i8, ptr %p, i32 8
  %len = load i64, ptr %lenpp, !tbaa !24
  %lenp = getelementptr inbounds i8, ptr %out, i32 8
  store i64 %len, ptr %lenp, !tbaa !24
  ret void
}

; Writes into an array @filled returns through the stack slot %t and into the
; array in %u, which one of two calls wrote: @filled, or @dataof with p.
define linkonce_odr void @scaled(ptr noalias sret(%array) align 8 %out, ptr %ctx, i64 %n, double %v, i1 %twice, ptr %p) {
entry:
  %t = alloca %array, align 8
  %u = alloca %array, align 8
  call void @llvm.lifetime.start.p0(i64 16, ptr %t)
  call void @llvm.lifetime.start.p0(i64 16, ptr %u)
  call void @filled(ptr sret(%array) align 8 %t, ptr %ctx, i64 %n, double 0.0)
  br i1 %twice, label %again, label %once
again:
  call void @filled(ptr sret(%array) align 8 %u, ptr %ctx, i64 %n, double 0.0)
  br label %join
once:
  call void @dataof(ptr sret(%array) align 8 %u, ptr %p)
  br label %join
join:
  %td = load ptr, ptr %t, !tbaa !19
  %ud = load ptr, ptr %u, !tbaa !19
  %nonempty = icmp ne i64 %n, 0
  br i1 %nonempty, label %write, label %exit
write:
  store double %v, ptr %td, !tbaa !20
  store double %v, ptr %ud, !tbaa !20
  br label %exit
exit:
  call void @llvm.memcpy.p0.p0.i32(ptr align 8 %out, ptr align 8 %u, i32 16, i1 false)
  call void @llvm.lifetime.end.p0(i64 16, ptr %u)
  call void @llvm.lifetime.end.p0(i64 16, ptr %t)
  ret void
}

define double @body(ptr %A, i64 %rows, i64 %cols, ptr %x, ptr %ws) {
entry:
  %xa = alloca %array, align 8
  %ctx = alloca { i32, ptr, ptr }, align 4
  %m = alloca %view, align 8
  %y = alloca %array, align 8
  %ones = alloca %array, align 8
  store ptr %x, ptr %xa
  %xnp = getelementptr inbounds i8, ptr %xa, i32 8
  store i64 %cols, ptr %xnp
  store i32 0, ptr %ctx
  %firstp = getelementptr inbounds i8, ptr %ctx, i32 4
  store ptr null, ptr %firstp
  %wsp = getelementptr inbounds i8, ptr %ctx, i32 8
  store ptr %ws, ptr %wsp
  store ptr %A, ptr %m
  %mrows = getelementptr inbounds i8, ptr %m, i32 8
  store i64 %rows, ptr %mrows
  %mcols = getelementptr inbounds i8, ptr %m, i32 16
  store i64 %cols, ptr %mcols
  call void @matvec(ptr sret(%array) align 8 %y, ptr %ctx, ptr %m, ptr %xa)
  %yd = load ptr, ptr %y
  %twice = icmp sgt i64 %cols, 1
  call void @scaled(ptr sret(%array) align 8 %ones, ptr %ctx, i64 %rows, double 1.0, i1 %twice, ptr %xa)
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %s = phi double [ 0.0, %entry ], [ %s.next, %loop ]
  %i32 = trunc i64 %i to i32
  %yp = getelementptr inbounds double, ptr %yd, i32 %i32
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
  %nextp = getelementptr inbounds i8, ptr %node, i32 4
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
!7 = !{!"context", !5, i64 0, !3, i64 4, !6, i64 8}
!8 = !{!"long long", !1, i64 0}
!9 = !{!"matrix_view", !4, i64 0, !8, i64 8, !8, i64 16}
!10 = !{!7, !3, i64 4}
!11 = !{!9, !4, i64 0}
!12 = !{!2, !2, i64 0}
!13 = !{!9, !8, i64 8}
!14 = !{!7, !5, i64 0}
!15 = !{!7, !6, i64 8}
!21 = !{!"owner", !4, i64 0, !3, i64 4}
!16 = !{!21, !4, i64 0}
!17 = !{!21, !3, i64 4}
!18 = !{!9, !8, i64 16}
!22 = !{!"array", !4, i64 0, !8, i64 8}
!19 = !{!22, !4, i64 0}
!23 = !{!"double", !1, i64 0}
!20 = !{!23, !23, i64 0}
!24 = !{!22, !8, i64 8}

; CHECK: define internal {{.*}} @augmented_matvec{{.*}}(
; CHECK-NOT: {{^}}}{{$}}
; CHECK: call {{.*}}@malloc
