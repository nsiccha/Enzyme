; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s; fi

; As cache-argmem-writer-after-call.ll, but matvec allocates its result itself,
; as when clang inlines filled: it callocs the array, stores its address only
; into a new owner node and links that node into the context, and only then
; loads the matrix's data pointer from the view m. No pointer into the new array
; can have reached the view, so the stores into it cannot overwrite the matrix:
; the augmented matvec keeps no copy of it, and the reverse pass loads its
; elements again. This needs no assumption about which memory the arguments
; share.

%view = type { ptr, i64, i64 }

declare void @__enzyme_autodiff(...)
declare noalias ptr @malloc(i64)
declare void @free(ptr)
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)

declare noalias ptr @calloc(i64, i64)
; Returns a new zeroed array of n doubles, linked through a new owner node
; {data, next} into the context {error, first} it receives.
define linkonce_odr ptr @filled(ptr %ctx, i64 %n) {
entry:
  %err = load i32, ptr %ctx
  %ok = icmp eq i32 %err, 0
  br i1 %ok, label %alloc, label %exit
alloc:
  %slot = call ptr @malloc(i64 16)
  %bytes = shl i64 %n, 3
  %data = call ptr @malloc(i64 %bytes)
  %none = icmp eq ptr %slot, null
  br i1 %none, label %fail, label %link
fail:
  store i32 5, ptr %ctx
  br label %exit
link:
  store ptr %data, ptr %slot
  %firstp = getelementptr inbounds i8, ptr %ctx, i64 8
  %first = load ptr, ptr %firstp
  %nextp = getelementptr inbounds i8, ptr %slot, i64 8
  store ptr %first, ptr %nextp
  store ptr %slot, ptr %firstp
  call void @llvm.memset.p0.i64(ptr %data, i8 0, i64 %bytes, i1 false)
  br label %exit
exit:
  %res = phi ptr [ null, %entry ], [ null, %fail ], [ %data, %link ]
  ret ptr %res
}

; r = m * x, with filled inlined: the new array's address goes only into a new
; owner node, which is linked into the context before m.data is loaded.
define linkonce_odr { ptr, i64 } @matvec(ptr %ctx, ptr %m, ptr %x) {
entry:
  %rowsp = getelementptr inbounds i8, ptr %m, i64 8
  %rows = load i64, ptr %rowsp
  %err = load i32, ptr %ctx
  %ok = icmp eq i32 %err, 0
  br i1 %ok, label %alloc, label %exit
alloc:
  %slot = call ptr @malloc(i64 16)
  %bytes = shl i64 %rows, 3
  %r = call ptr @calloc(i64 1, i64 %bytes)
  %none = icmp eq ptr %slot, null
  br i1 %none, label %fail, label %start
fail:
  store i32 5, ptr %ctx
  br label %exit
start:
  store ptr %r, ptr %slot
  %firstp = getelementptr inbounds i8, ptr %ctx, i64 8
  %first = load ptr, ptr %firstp
  %nextp = getelementptr inbounds i8, ptr %slot, i64 8
  store ptr %first, ptr %nextp
  store ptr %slot, ptr %firstp
  %colsp = getelementptr inbounds i8, ptr %m, i64 16
  %cols = load i64, ptr %colsp
  %a = load ptr, ptr %m
  %xd = load ptr, ptr %x
  br label %outer
outer:
  %j = phi i64 [ 0, %start ], [ %j.next, %latch ]
  %xjp = getelementptr inbounds double, ptr %xd, i64 %j
  %xj = load double, ptr %xjp
  %off = mul i64 %j, %rows
  %col = getelementptr inbounds double, ptr %a, i64 %off
  br label %inner
inner:
  %i = phi i64 [ 0, %outer ], [ %i.next, %inner ]
  %cp = getelementptr inbounds double, ptr %col, i64 %i
  %c = load double, ptr %cp
  %rp = getelementptr inbounds double, ptr %r, i64 %i
  %rv = load double, ptr %rp
  %prod = fmul double %c, %xj
  %sum = fadd double %rv, %prod
  store double %sum, ptr %rp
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
define double @body(ptr %A, i64 %rows, i64 %cols, ptr %x) {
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
  store ptr %A, ptr %m
  %mrows = getelementptr inbounds i8, ptr %m, i64 8
  store i64 %rows, ptr %mrows
  %mcols = getelementptr inbounds i8, ptr %m, i64 16
  store i64 %cols, ptr %mcols
  %y = call { ptr, i64 } @matvec(ptr %ctx, ptr %m, ptr %xa)
  %yd = extractvalue { ptr, i64 } %y, 0
  %z = call ptr @filled(ptr %ctx, i64 %rows)
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %s = phi double [ 0.0, %entry ], [ %s.next, %loop ]
  %yp = getelementptr inbounds double, ptr %yd, i64 %i
  %yv = load double, ptr %yp
  %sq = fmul double %yv, %yv
  %zp = getelementptr inbounds double, ptr %z, i64 %i
  store double %sq, ptr %zp
  %zv = load double, ptr %zp
  %s.next = fadd double %s, %zv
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
  %data = load ptr, ptr %node
  call void @free(ptr %data)
  call void @free(ptr %node)
  %last = icmp eq ptr %next, null
  br i1 %last, label %exit, label %free
exit:
  ret double %s.next
}

define void @test(ptr %A, i64 %rows, i64 %cols, ptr %x, ptr %dx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @body, metadata !"enzyme_const", ptr %A, i64 %rows, i64 %cols, ptr %x, ptr %dx)
  ret void
}

; CHECK: define internal {{.*}} @diffematvec(
; CHECK: %c_unwrap = load double, ptr %cp_unwrap
