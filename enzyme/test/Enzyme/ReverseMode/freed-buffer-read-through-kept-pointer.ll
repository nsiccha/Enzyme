; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | sed "/ call /s/@malloc(/@obtain(/; / call /s/@free(/@release(/" | %lli - | FileCheck %s; fi

; A loop reads one of two buffers through a pointer that changes, and the
; function frees both. The reverse pass keeps the pointer and reads the buffer
; again, so it has to run before the buffer is freed. The buffer was freed first,
; because the kept pointer left no use of the allocation itself.
;  - @swapped chooses the two pointers with a condition.
;  - @stored has the addresses in memory, where a function swaps them.
;  - @loaded has them there too, and a function loads the address and reads the
;    buffer. Only the derivative of that function keeps the pointer.
;  - @branched frees one of the buffers on one branch only.
;  - @called frees the buffers in a function. It was right before.
;  - @rounds makes and frees two buffers in each round of an outer loop. The
;    reverse pass does not read them, and may not keep them for all rounds.
; The calls to malloc and free are counted, and free overwrites the memory. Each
; line has the derivative, the blocks that are left, the blocks that were freed
; twice, and the most blocks at one time, for one direction and then for two.

; CHECK: swapped: 120, 0 left, 0 twice, {{[0-9]+}} at most | 120 120, 0 left, 0 twice, {{[0-9]+}} at most
; CHECK-NEXT: stored: 120, 0 left, 0 twice, {{[0-9]+}} at most | 120 120, 0 left, 0 twice, {{[0-9]+}} at most
; CHECK-NEXT: loaded: 120, 0 left, 0 twice, {{[0-9]+}} at most | 120 120, 0 left, 0 twice, {{[0-9]+}} at most
; CHECK-NEXT: branched: 120, 0 left, 0 twice, {{[0-9]+}} at most | 120 120, 0 left, 0 twice, {{[0-9]+}} at most
; CHECK-NEXT: called: 120, 0 left, 0 twice, {{[0-9]+}} at most | 120 120, 0 left, 0 twice, {{[0-9]+}} at most
; CHECK-NEXT: rounds: 64, 0 left, 0 twice, 14 at most | 64 64, 0 left, 0 twice, 23 at most

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

@count = internal global i64 4
@blocks = global i64 0
@most = global i64 0
@twice = global i64 0
@swapped.text = private constant [89 x i8] c"swapped: %g, %ld left, %ld twice, %ld at most | %g %g, %ld left, %ld twice, %ld at most\0A\00"
@stored.text = private constant [88 x i8] c"stored: %g, %ld left, %ld twice, %ld at most | %g %g, %ld left, %ld twice, %ld at most\0A\00"
@loaded.text = private constant [88 x i8] c"loaded: %g, %ld left, %ld twice, %ld at most | %g %g, %ld left, %ld twice, %ld at most\0A\00"
@branched.text = private constant [90 x i8] c"branched: %g, %ld left, %ld twice, %ld at most | %g %g, %ld left, %ld twice, %ld at most\0A\00"
@called.text = private constant [88 x i8] c"called: %g, %ld left, %ld twice, %ld at most | %g %g, %ld left, %ld twice, %ld at most\0A\00"
@rounds.text = private constant [88 x i8] c"rounds: %g, %ld left, %ld twice, %ld at most | %g %g, %ld left, %ld twice, %ld at most\0A\00"

declare i32 @printf(ptr, ...)
declare double @__enzyme_autodiff(...)
declare [2 x double] @__enzyme_autodiff2(...)
declare noalias ptr @malloc(i64) nofree nounwind willreturn inaccessiblememonly allocsize(0)
declare void @free(ptr nocapture) nounwind willreturn
declare noalias ptr @calloc(i64, i64)

; A block starts with a mark that says whether it is in use.
define ptr @obtain(i64 %size) {
  %all = add i64 %size, 32
  %block = call ptr @calloc(i64 1, i64 %all)
  store i64 1, ptr %block, align 16
  %old = load i64, ptr @blocks, align 8
  %new = add i64 %old, 1
  store i64 %new, ptr @blocks, align 8
  %most = load i64, ptr @most, align 8
  %more = icmp sgt i64 %new, %most
  %max = select i1 %more, i64 %new, i64 %most
  store i64 %max, ptr @most, align 8
  %data = getelementptr inbounds i8, ptr %block, i64 16
  ret ptr %data
}

define void @release(ptr %data) {
  %block = getelementptr inbounds i8, ptr %data, i64 -16
  %used = load i64, ptr %block, align 16
  %again = sub i64 1, %used
  %twice = load i64, ptr @twice, align 8
  %twice.new = add i64 %twice, %again
  store i64 %twice.new, ptr @twice, align 8
  store i64 0, ptr %block, align 16
  store double 1.0e+100, ptr %data, align 16
  %old = load i64, ptr @blocks, align 8
  %new = sub i64 %old, %used
  store i64 %new, ptr @blocks, align 8
  ret void
}

define internal void @turn(ptr nocapture %slots) noinline nofree nosync nounwind willreturn argmemonly {
  %second = getelementptr inbounds ptr, ptr %slots, i64 1
  %p = load ptr, ptr %slots, align 8
  %q = load ptr, ptr %second, align 8
  store ptr %q, ptr %slots, align 8
  store ptr %p, ptr %second, align 8
  ret void
}

define internal void @done(ptr nocapture %p, ptr nocapture %q) noinline nounwind {
  call void @free(ptr %p)
  call void @free(ptr %q)
  ret void
}

define internal double @sum(ptr nocapture readonly %p) noinline nofree nosync nounwind willreturn argmemonly readonly {
  %v = load double, ptr %p, align 8
  %p1 = getelementptr inbounds double, ptr %p, i64 1
  %w = load double, ptr %p1, align 8
  %r = fadd double %v, %w
  ret double %r
}

define internal double @squares(ptr nocapture readonly %slot) noinline nofree nosync nounwind willreturn readonly {
  %p = load ptr, ptr %slot, align 8
  %v = load double, ptr %p, align 8
  %p1 = getelementptr inbounds double, ptr %p, i64 1
  %w = load double, ptr %p1, align 8
  %vv = fmul double %v, %v
  %ww = fmul double %w, %w
  %r = fadd double %vv, %ww
  ret double %r
}

define internal double @swapped(double %x) noinline {
entry:
  %n = load i64, ptr @count, align 8
  %a = call noalias ptr @malloc(i64 16)
  %b = call noalias ptr @malloc(i64 16)
  store double %x, ptr %a, align 8
  %x3 = fmul double %x, 3.0
  store double %x3, ptr %b, align 8
  %a1 = getelementptr inbounds double, ptr %a, i64 1
  store double %x, ptr %a1, align 8
  %b1 = getelementptr inbounds double, ptr %b, i64 1
  store double %x3, ptr %b1, align 8
  br label %round

round:
  %t = phi i64 [ 0, %entry ], [ %t.next, %round ]
  %r = phi double [ 0.0, %entry ], [ %r.next, %round ]
  %p = phi ptr [ %a, %entry ], [ %p.next, %round ]
  %q = phi ptr [ %b, %entry ], [ %q.next, %round ]
  %v = load double, ptr %p, align 8
  %p1 = getelementptr inbounds double, ptr %p, i64 1
  %w = load double, ptr %p1, align 8
  %vv = fmul double %v, %v
  %ww = fmul double %w, %w
  %vw = fadd double %vv, %ww
  %r.next = fadd double %r, %vw
  %odd = trunc i64 %t to i1
  %p.next = select i1 %odd, ptr %q, ptr %p
  %q.next = select i1 %odd, ptr %p, ptr %q
  %t.next = add nuw nsw i64 %t, 1
  %done = icmp eq i64 %t.next, %n
  br i1 %done, label %exit, label %round

exit:
  call void @free(ptr %a)
  call void @free(ptr %b)
  ret double %r.next
}

define internal double @stored(double %x) noinline {
entry:
  %slots = alloca [2 x ptr], align 16
  %n = load i64, ptr @count, align 8
  %a = call noalias ptr @malloc(i64 16)
  %b = call noalias ptr @malloc(i64 16)
  store double %x, ptr %a, align 8
  %x3 = fmul double %x, 3.0
  store double %x3, ptr %b, align 8
  %a1 = getelementptr inbounds double, ptr %a, i64 1
  store double %x, ptr %a1, align 8
  %b1 = getelementptr inbounds double, ptr %b, i64 1
  store double %x3, ptr %b1, align 8
  store ptr %a, ptr %slots, align 8
  %second = getelementptr inbounds ptr, ptr %slots, i64 1
  store ptr %b, ptr %second, align 8
  br label %round

round:
  %t = phi i64 [ 0, %entry ], [ %t.next, %next ]
  %r = phi double [ 0.0, %entry ], [ %r.next, %next ]
  %p = load ptr, ptr %slots, align 8
  %v = load double, ptr %p, align 8
  %p1 = getelementptr inbounds double, ptr %p, i64 1
  %w = load double, ptr %p1, align 8
  %vv = fmul double %v, %v
  %ww = fmul double %w, %w
  %vw = fadd double %vv, %ww
  %r.next = fadd double %r, %vw
  %odd = trunc i64 %t to i1
  br i1 %odd, label %swap, label %next

swap:
  call void @turn(ptr %slots)
  br label %next

next:
  %t.next = add nuw nsw i64 %t, 1
  %done = icmp eq i64 %t.next, %n
  br i1 %done, label %exit, label %round

exit:
  call void @free(ptr %a)
  call void @free(ptr %b)
  ret double %r.next
}

define internal double @loaded(double %x) noinline {
entry:
  %slots = alloca [2 x ptr], align 16
  %n = load i64, ptr @count, align 8
  %a = call noalias ptr @malloc(i64 16)
  %b = call noalias ptr @malloc(i64 16)
  store double %x, ptr %a, align 8
  %x3 = fmul double %x, 3.0
  store double %x3, ptr %b, align 8
  %a1 = getelementptr inbounds double, ptr %a, i64 1
  store double %x, ptr %a1, align 8
  %b1 = getelementptr inbounds double, ptr %b, i64 1
  store double %x3, ptr %b1, align 8
  store ptr %a, ptr %slots, align 8
  %second = getelementptr inbounds ptr, ptr %slots, i64 1
  store ptr %b, ptr %second, align 8
  br label %round

round:
  %t = phi i64 [ 0, %entry ], [ %t.next, %next ]
  %r = phi double [ 0.0, %entry ], [ %r.next, %next ]
  %v = call double @squares(ptr %slots)
  %r.next = fadd double %r, %v
  %odd = trunc i64 %t to i1
  br i1 %odd, label %swap, label %next

swap:
  call void @turn(ptr %slots)
  br label %next

next:
  %t.next = add nuw nsw i64 %t, 1
  %done = icmp eq i64 %t.next, %n
  br i1 %done, label %exit, label %round

exit:
  call void @free(ptr %a)
  call void @free(ptr %b)
  ret double %r.next
}

define internal double @branched(double %x) noinline {
entry:
  %n = load i64, ptr @count, align 8
  %a = call noalias ptr @malloc(i64 16)
  %b = call noalias ptr @malloc(i64 16)
  store double %x, ptr %a, align 8
  %x3 = fmul double %x, 3.0
  store double %x3, ptr %b, align 8
  %a1 = getelementptr inbounds double, ptr %a, i64 1
  store double %x, ptr %a1, align 8
  %b1 = getelementptr inbounds double, ptr %b, i64 1
  store double %x3, ptr %b1, align 8
  br label %round

round:
  %t = phi i64 [ 0, %entry ], [ %t.next, %round ]
  %r = phi double [ 0.0, %entry ], [ %r.next, %round ]
  %p = phi ptr [ %a, %entry ], [ %p.next, %round ]
  %q = phi ptr [ %b, %entry ], [ %q.next, %round ]
  %v = load double, ptr %p, align 8
  %p1 = getelementptr inbounds double, ptr %p, i64 1
  %w = load double, ptr %p1, align 8
  %vv = fmul double %v, %v
  %ww = fmul double %w, %w
  %vw = fadd double %vv, %ww
  %r.next = fadd double %r, %vw
  %odd = trunc i64 %t to i1
  %p.next = select i1 %odd, ptr %q, ptr %p
  %q.next = select i1 %odd, ptr %p, ptr %q
  %t.next = add nuw nsw i64 %t, 1
  %done = icmp eq i64 %t.next, %n
  br i1 %done, label %exit, label %round

exit:
  call void @free(ptr %b)
  %many = icmp sgt i64 %n, 2
  br i1 %many, label %first, label %end

first:
  call void @free(ptr %a)
  br label %end

end:
  ret double %r.next
}

define internal double @called(double %x) noinline {
entry:
  %n = load i64, ptr @count, align 8
  %a = call noalias ptr @malloc(i64 16)
  %b = call noalias ptr @malloc(i64 16)
  store double %x, ptr %a, align 8
  %x3 = fmul double %x, 3.0
  store double %x3, ptr %b, align 8
  %a1 = getelementptr inbounds double, ptr %a, i64 1
  store double %x, ptr %a1, align 8
  %b1 = getelementptr inbounds double, ptr %b, i64 1
  store double %x3, ptr %b1, align 8
  br label %round

round:
  %t = phi i64 [ 0, %entry ], [ %t.next, %round ]
  %r = phi double [ 0.0, %entry ], [ %r.next, %round ]
  %p = phi ptr [ %a, %entry ], [ %p.next, %round ]
  %q = phi ptr [ %b, %entry ], [ %q.next, %round ]
  %v = load double, ptr %p, align 8
  %p1 = getelementptr inbounds double, ptr %p, i64 1
  %w = load double, ptr %p1, align 8
  %vv = fmul double %v, %v
  %ww = fmul double %w, %w
  %vw = fadd double %vv, %ww
  %r.next = fadd double %r, %vw
  %odd = trunc i64 %t to i1
  %p.next = select i1 %odd, ptr %q, ptr %p
  %q.next = select i1 %odd, ptr %p, ptr %q
  %t.next = add nuw nsw i64 %t, 1
  %done = icmp eq i64 %t.next, %n
  br i1 %done, label %exit, label %round

exit:
  call void @done(ptr %a, ptr %b)
  ret double %r.next
}

define internal double @rounds(double %x) noinline {
entry:
  %n = load i64, ptr @count, align 8
  br label %outer

outer:
  %o = phi i64 [ 0, %entry ], [ %o.next, %last ]
  %total = phi double [ 0.0, %entry ], [ %r.next, %last ]
  %a = call noalias ptr @malloc(i64 16)
  %b = call noalias ptr @malloc(i64 16)
  store double %x, ptr %a, align 8
  %x3 = fmul double %x, 3.0
  store double %x3, ptr %b, align 8
  %a1 = getelementptr inbounds double, ptr %a, i64 1
  store double %x, ptr %a1, align 8
  %b1 = getelementptr inbounds double, ptr %b, i64 1
  store double %x3, ptr %b1, align 8
  br label %round

round:
  %t = phi i64 [ 0, %outer ], [ %t.next, %round ]
  %r = phi double [ %total, %outer ], [ %r.next, %round ]
  %p = phi ptr [ %a, %outer ], [ %p.next, %round ]
  %q = phi ptr [ %b, %outer ], [ %q.next, %round ]
  %v = call double @sum(ptr %p)
  %r.next = fadd double %r, %v
  %odd = trunc i64 %t to i1
  %p.next = select i1 %odd, ptr %q, ptr %p
  %q.next = select i1 %odd, ptr %p, ptr %q
  %t.next = add nuw nsw i64 %t, 1
  %done = icmp eq i64 %t.next, %n
  br i1 %done, label %last, label %round

last:
  call void @free(ptr %a)
  call void @free(ptr %b)
  %o.next = add nuw nsw i64 %o, 1
  %all = icmp eq i64 %o.next, %n
  br i1 %all, label %exit, label %outer

exit:
  ret double %r.next
}

define i32 @main() {
  store i64 0, ptr @blocks, align 8
  store i64 0, ptr @most, align 8
  store i64 0, ptr @twice, align 8
  %swapped.d = call double (...) @__enzyme_autodiff(ptr @swapped, metadata !"enzyme_out", double 1.5)
  %swapped.blocks1 = load i64, ptr @blocks, align 8
  %swapped.twice1 = load i64, ptr @twice, align 8
  %swapped.most1 = load i64, ptr @most, align 8
  store i64 0, ptr @blocks, align 8
  store i64 0, ptr @most, align 8
  store i64 0, ptr @twice, align 8
  %swapped.both = call [2 x double] (...) @__enzyme_autodiff2(ptr @swapped, metadata !"enzyme_width", i64 2, metadata !"enzyme_out", double 1.5)
  %swapped.d0 = extractvalue [2 x double] %swapped.both, 0
  %swapped.d1 = extractvalue [2 x double] %swapped.both, 1
  %swapped.blocks2 = load i64, ptr @blocks, align 8
  %swapped.twice2 = load i64, ptr @twice, align 8
  %swapped.most2 = load i64, ptr @most, align 8
  call i32 (ptr, ...) @printf(ptr @swapped.text, double %swapped.d, i64 %swapped.blocks1, i64 %swapped.twice1, i64 %swapped.most1, double %swapped.d0, double %swapped.d1, i64 %swapped.blocks2, i64 %swapped.twice2, i64 %swapped.most2)
  store i64 0, ptr @blocks, align 8
  store i64 0, ptr @most, align 8
  store i64 0, ptr @twice, align 8
  %stored.d = call double (...) @__enzyme_autodiff(ptr @stored, metadata !"enzyme_out", double 1.5)
  %stored.blocks1 = load i64, ptr @blocks, align 8
  %stored.twice1 = load i64, ptr @twice, align 8
  %stored.most1 = load i64, ptr @most, align 8
  store i64 0, ptr @blocks, align 8
  store i64 0, ptr @most, align 8
  store i64 0, ptr @twice, align 8
  %stored.both = call [2 x double] (...) @__enzyme_autodiff2(ptr @stored, metadata !"enzyme_width", i64 2, metadata !"enzyme_out", double 1.5)
  %stored.d0 = extractvalue [2 x double] %stored.both, 0
  %stored.d1 = extractvalue [2 x double] %stored.both, 1
  %stored.blocks2 = load i64, ptr @blocks, align 8
  %stored.twice2 = load i64, ptr @twice, align 8
  %stored.most2 = load i64, ptr @most, align 8
  call i32 (ptr, ...) @printf(ptr @stored.text, double %stored.d, i64 %stored.blocks1, i64 %stored.twice1, i64 %stored.most1, double %stored.d0, double %stored.d1, i64 %stored.blocks2, i64 %stored.twice2, i64 %stored.most2)
  store i64 0, ptr @blocks, align 8
  store i64 0, ptr @most, align 8
  store i64 0, ptr @twice, align 8
  %loaded.d = call double (...) @__enzyme_autodiff(ptr @loaded, metadata !"enzyme_out", double 1.5)
  %loaded.blocks1 = load i64, ptr @blocks, align 8
  %loaded.twice1 = load i64, ptr @twice, align 8
  %loaded.most1 = load i64, ptr @most, align 8
  store i64 0, ptr @blocks, align 8
  store i64 0, ptr @most, align 8
  store i64 0, ptr @twice, align 8
  %loaded.both = call [2 x double] (...) @__enzyme_autodiff2(ptr @loaded, metadata !"enzyme_width", i64 2, metadata !"enzyme_out", double 1.5)
  %loaded.d0 = extractvalue [2 x double] %loaded.both, 0
  %loaded.d1 = extractvalue [2 x double] %loaded.both, 1
  %loaded.blocks2 = load i64, ptr @blocks, align 8
  %loaded.twice2 = load i64, ptr @twice, align 8
  %loaded.most2 = load i64, ptr @most, align 8
  call i32 (ptr, ...) @printf(ptr @loaded.text, double %loaded.d, i64 %loaded.blocks1, i64 %loaded.twice1, i64 %loaded.most1, double %loaded.d0, double %loaded.d1, i64 %loaded.blocks2, i64 %loaded.twice2, i64 %loaded.most2)
  store i64 0, ptr @blocks, align 8
  store i64 0, ptr @most, align 8
  store i64 0, ptr @twice, align 8
  %branched.d = call double (...) @__enzyme_autodiff(ptr @branched, metadata !"enzyme_out", double 1.5)
  %branched.blocks1 = load i64, ptr @blocks, align 8
  %branched.twice1 = load i64, ptr @twice, align 8
  %branched.most1 = load i64, ptr @most, align 8
  store i64 0, ptr @blocks, align 8
  store i64 0, ptr @most, align 8
  store i64 0, ptr @twice, align 8
  %branched.both = call [2 x double] (...) @__enzyme_autodiff2(ptr @branched, metadata !"enzyme_width", i64 2, metadata !"enzyme_out", double 1.5)
  %branched.d0 = extractvalue [2 x double] %branched.both, 0
  %branched.d1 = extractvalue [2 x double] %branched.both, 1
  %branched.blocks2 = load i64, ptr @blocks, align 8
  %branched.twice2 = load i64, ptr @twice, align 8
  %branched.most2 = load i64, ptr @most, align 8
  call i32 (ptr, ...) @printf(ptr @branched.text, double %branched.d, i64 %branched.blocks1, i64 %branched.twice1, i64 %branched.most1, double %branched.d0, double %branched.d1, i64 %branched.blocks2, i64 %branched.twice2, i64 %branched.most2)
  store i64 0, ptr @blocks, align 8
  store i64 0, ptr @most, align 8
  store i64 0, ptr @twice, align 8
  %called.d = call double (...) @__enzyme_autodiff(ptr @called, metadata !"enzyme_out", double 1.5)
  %called.blocks1 = load i64, ptr @blocks, align 8
  %called.twice1 = load i64, ptr @twice, align 8
  %called.most1 = load i64, ptr @most, align 8
  store i64 0, ptr @blocks, align 8
  store i64 0, ptr @most, align 8
  store i64 0, ptr @twice, align 8
  %called.both = call [2 x double] (...) @__enzyme_autodiff2(ptr @called, metadata !"enzyme_width", i64 2, metadata !"enzyme_out", double 1.5)
  %called.d0 = extractvalue [2 x double] %called.both, 0
  %called.d1 = extractvalue [2 x double] %called.both, 1
  %called.blocks2 = load i64, ptr @blocks, align 8
  %called.twice2 = load i64, ptr @twice, align 8
  %called.most2 = load i64, ptr @most, align 8
  call i32 (ptr, ...) @printf(ptr @called.text, double %called.d, i64 %called.blocks1, i64 %called.twice1, i64 %called.most1, double %called.d0, double %called.d1, i64 %called.blocks2, i64 %called.twice2, i64 %called.most2)
  store i64 0, ptr @blocks, align 8
  store i64 0, ptr @most, align 8
  store i64 0, ptr @twice, align 8
  %rounds.d = call double (...) @__enzyme_autodiff(ptr @rounds, metadata !"enzyme_out", double 1.5)
  %rounds.blocks1 = load i64, ptr @blocks, align 8
  %rounds.twice1 = load i64, ptr @twice, align 8
  %rounds.most1 = load i64, ptr @most, align 8
  store i64 0, ptr @blocks, align 8
  store i64 0, ptr @most, align 8
  store i64 0, ptr @twice, align 8
  %rounds.both = call [2 x double] (...) @__enzyme_autodiff2(ptr @rounds, metadata !"enzyme_width", i64 2, metadata !"enzyme_out", double 1.5)
  %rounds.d0 = extractvalue [2 x double] %rounds.both, 0
  %rounds.d1 = extractvalue [2 x double] %rounds.both, 1
  %rounds.blocks2 = load i64, ptr @blocks, align 8
  %rounds.twice2 = load i64, ptr @twice, align 8
  %rounds.most2 = load i64, ptr @most, align 8
  call i32 (ptr, ...) @printf(ptr @rounds.text, double %rounds.d, i64 %rounds.blocks1, i64 %rounds.twice1, i64 %rounds.most1, double %rounds.d0, double %rounds.d1, i64 %rounds.blocks2, i64 %rounds.twice2, i64 %rounds.most2)
  ret i32 0
}
