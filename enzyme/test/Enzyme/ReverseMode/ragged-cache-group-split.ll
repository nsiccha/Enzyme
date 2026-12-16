; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | %lli -
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-group-split-caches=false -passes="enzyme,verify" -S | %lli -
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-packed-cache-size-hints=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-packed-cache-size-hints=false -enzyme-group-split-caches=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s --check-prefix=APART

; The nests of ragged-cache-group.ll through split derivatives. The augmented
; pass groups the packed caches of one element type and loop nest as a
; combined derivative does, and puts the group's table on the tape once for
; each cache in it. It tells the reverse pass and the split forward pass which
; tape slots are which field of which group: they read each cache as its field,
; and the reverse pass frees each group once. The gradients must equal those of
; the combined derivative, and the split forward tangent that of forward mode.

declare void @__enzyme_autodiff(...)
declare { ptr, double } @__enzyme_augmentfwd(ptr, ...)
declare void @__enzyme_reverse(ptr, ...)
declare double @__enzyme_fwddiff(ptr, ...)
declare double @__enzyme_fwdsplit(ptr, ...)

; Two values per row are cached in a nest whose row count depends on the
; event, as in ragged-cache-group.ll.
define double @ragged2(ptr noalias %x, ptr noalias %y, ptr noalias readonly %lengths, i64 %n) {
entry:
  %has.events = icmp sgt i64 %n, 0
  br i1 %has.events, label %event, label %exit
event:
  %i = phi i64 [0, %entry], [%inext, %event.end]
  %s0 = phi double [0.0, %entry], [%s2, %event.end]
  %lenptr = getelementptr i64, ptr %lengths, i64 %i
  %len = load i64, ptr %lenptr
  %has.rows = icmp sgt i64 %len, 0
  br i1 %has.rows, label %row, label %event.end
row:
  %j = phi i64 [0, %event], [%jnext, %row]
  %s = phi double [%s0, %event], [%snext, %row]
  %p = getelementptr double, ptr %x, i64 %j
  %q = getelementptr double, ptr %y, i64 %j
  %v = load double, ptr %p
  %w = load double, ptr %q
  %vw = fmul double %v, %w
  store double %vw, ptr %p
  store double %vw, ptr %q
  %snext = fadd double %s, %vw
  %jnext = add nuw nsw i64 %j, 1
  %row.done = icmp eq i64 %jnext, %len
  br i1 %row.done, label %event.end, label %row
event.end:
  %s2 = phi double [%s0, %event], [%snext, %row]
  %inext = add nuw nsw i64 %i, 1
  %event.done = icmp eq i64 %inext, %n
  br i1 %event.done, label %exit, label %event
exit:
  %result = phi double [0.0, %entry], [%s2, %event.end]
  ret double %result
}

; Doubles and floats cached in one nest: two groups, so two tables, on one
; tape, whose fields the reverse reads in another order than the augmented
; pass wrote them.
define double @mixed(ptr noalias %x, ptr noalias %y, ptr noalias %z, ptr noalias readonly %lengths, i64 %n) {
entry:
  %has.events = icmp sgt i64 %n, 0
  br i1 %has.events, label %event, label %exit
event:
  %i = phi i64 [0, %entry], [%inext, %event.end]
  %s0 = phi double [0.0, %entry], [%s2, %event.end]
  %lenptr = getelementptr i64, ptr %lengths, i64 %i
  %len = load i64, ptr %lenptr
  %has.rows = icmp sgt i64 %len, 0
  br i1 %has.rows, label %row, label %event.end
row:
  %j = phi i64 [0, %event], [%jnext, %row]
  %s = phi double [%s0, %event], [%snext, %row]
  %p = getelementptr double, ptr %x, i64 %j
  %q = getelementptr double, ptr %y, i64 %j
  %r = getelementptr float, ptr %z, i64 %j
  %v = load double, ptr %p
  %w = load double, ptr %q
  %u = load float, ptr %r
  %u2 = fmul float %u, %u
  %ud = fpext float %u2 to double
  %vw = fmul double %v, %w
  %vwu = fmul double %vw, %ud
  %sin = call double @llvm.sin.f64(double %v)
  %t = fadd double %vwu, %sin
  store double %t, ptr %p
  store double %vw, ptr %q
  %tf = fptrunc double %vwu to float
  %uz = fmul float %tf, %u
  store float %uz, ptr %r
  %snext = fadd double %s, %t
  %jnext = add nuw nsw i64 %j, 1
  %row.done = icmp eq i64 %jnext, %len
  br i1 %row.done, label %event.end, label %row
event.end:
  %s2 = phi double [%s0, %event], [%snext, %row]
  %inext = add nuw nsw i64 %i, 1
  %event.done = icmp eq i64 %inext, %n
  br i1 %event.done, label %exit, label %event
exit:
  %result = phi double [0.0, %entry], [%s2, %event.end]
  ret double %result
}

declare double @llvm.sin.f64(double)

define void @split2(ptr %x, ptr %dx, ptr %y, ptr %dy, ptr %lengths, i64 %n) {
  %aug = call { ptr, double } (ptr, ...) @__enzyme_augmentfwd(ptr @ragged2, metadata !"enzyme_allocated", i64 -1, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_const", ptr %lengths, i64 %n)
  %tape = extractvalue { ptr, double } %aug, 0
  call void (ptr, ...) @__enzyme_reverse(ptr @ragged2, metadata !"enzyme_allocated", i64 -1, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_const", ptr %lengths, i64 %n, double 1.0, ptr %tape)
  ret void
}

define void @combined2(ptr %x, ptr %dx, ptr %y, ptr %dy, ptr %lengths, i64 %n) {
  call void (...) @__enzyme_autodiff(ptr @ragged2, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_const", ptr %lengths, i64 %n)
  ret void
}

define void @splitmixed(ptr %x, ptr %dx, ptr %y, ptr %dy, ptr %z, ptr %dz, ptr %lengths, i64 %n) {
  %aug = call { ptr, double } (ptr, ...) @__enzyme_augmentfwd(ptr @mixed, metadata !"enzyme_allocated", i64 -1, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_dup", ptr %z, ptr %dz, metadata !"enzyme_const", ptr %lengths, i64 %n)
  %tape = extractvalue { ptr, double } %aug, 0
  call void (ptr, ...) @__enzyme_reverse(ptr @mixed, metadata !"enzyme_allocated", i64 -1, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_dup", ptr %z, ptr %dz, metadata !"enzyme_const", ptr %lengths, i64 %n, double 1.0, ptr %tape)
  ret void
}

define void @combinedmixed(ptr %x, ptr %dx, ptr %y, ptr %dy, ptr %z, ptr %dz, ptr %lengths, i64 %n) {
  call void (...) @__enzyme_autodiff(ptr @mixed, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_dup", ptr %z, ptr %dz, metadata !"enzyme_const", ptr %lengths, i64 %n)
  ret void
}

; The tangent of @mixed by split forward mode, which reads the caches from the
; tape in the order the primal runs, and by forward mode.
define double @fwdsplitmixed(ptr %x, ptr %dx, ptr %y, ptr %dy, ptr %z, ptr %dz, ptr %lengths, i64 %n) {
  %aug = call { ptr, double } (ptr, ...) @__enzyme_augmentfwd(ptr @mixed, metadata !"enzyme_allocated", i64 -1, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_dup", ptr %z, ptr %dz, metadata !"enzyme_const", ptr %lengths, i64 %n)
  %tape = extractvalue { ptr, double } %aug, 0
  %d = call double (ptr, ...) @__enzyme_fwdsplit(ptr @mixed, metadata !"enzyme_nofree", metadata !"enzyme_allocated", i64 -1, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_dup", ptr %z, ptr %dz, metadata !"enzyme_const", ptr %lengths, i64 %n, ptr %tape)
  ret double %d
}

define double @fwdmixed(ptr %x, ptr %dx, ptr %y, ptr %dy, ptr %z, ptr %dz, ptr %lengths, i64 %n) {
  %d = call double (ptr, ...) @__enzyme_fwddiff(ptr @mixed, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_dup", ptr %z, ptr %dz, metadata !"enzyme_const", ptr %lengths, i64 %n)
  ret double %d
}

@lengths = constant [6 x i64] [i64 3, i64 0, i64 1, i64 4, i64 2, i64 5]
@x0 = constant [5 x double] [double 1.1, double 0.9, double 1.2, double 0.8, double 1.05]
@y0 = constant [5 x double] [double 0.95, double 1.15, double 0.85, double 1.1, double 1.0]
@z0 = constant [5 x float] [float 1.0, float 0.875, float 1.125, float 0.9375, float 1.0625]
@x = global [5 x double] zeroinitializer
@y = global [5 x double] zeroinitializer
@z = global [5 x float] zeroinitializer
@dx = global [5 x double] zeroinitializer
@dy = global [5 x double] zeroinitializer
@dz = global [5 x float] zeroinitializer
@gx = global [5 x double] zeroinitializer
@gy = global [5 x double] zeroinitializer
@gz = global [5 x float] zeroinitializer

declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)

; Fresh inputs, and zero shadows (or the given tangent seeds).
define void @reset(double %seed) {
entry:
  call void @llvm.memcpy.p0.p0.i64(ptr @x, ptr @x0, i64 40, i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr @y, ptr @y0, i64 40, i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr @z, ptr @z0, i64 20, i1 false)
  call void @llvm.memset.p0.i64(ptr @dx, i8 0, i64 40, i1 false)
  call void @llvm.memset.p0.i64(ptr @dy, i8 0, i64 40, i1 false)
  call void @llvm.memset.p0.i64(ptr @dz, i8 0, i64 20, i1 false)
  %seeded = fcmp one double %seed, 0.0
  br i1 %seeded, label %seed.loop, label %done
seed.loop:
  %k = phi i64 [0, %entry], [%knext, %seed.loop]
  %kf = uitofp i64 %k to double
  %sx = fadd double %seed, %kf
  %px = getelementptr double, ptr @dx, i64 %k
  store double %sx, ptr %px
  %sy = fsub double %seed, %kf
  %py = getelementptr double, ptr @dy, i64 %k
  store double %sy, ptr %py
  %sz = fptrunc double %kf to float
  %pz = getelementptr float, ptr @dz, i64 %k
  store float %sz, ptr %pz
  %knext = add nuw nsw i64 %k, 1
  %kdone = icmp eq i64 %knext, 5
  br i1 %kdone, label %done, label %seed.loop
done:
  ret void
}

; Keep the shadows of the combined run to compare.
define void @keep() {
  call void @llvm.memcpy.p0.p0.i64(ptr @gx, ptr @dx, i64 40, i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr @gy, ptr @dy, i64 40, i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr @gz, ptr @dz, i64 20, i1 false)
  ret void
}

; Whether the shadows equal the kept ones exactly, and are not all zero.
define i1 @same() {
entry:
  br label %loop
loop:
  %k = phi i64 [0, %entry], [%knext, %loop]
  %ok = phi i1 [true, %entry], [%ok3, %loop]
  %any = phi i1 [false, %entry], [%any2, %loop]
  %px = getelementptr double, ptr @dx, i64 %k
  %qx = getelementptr double, ptr @gx, i64 %k
  %py = getelementptr double, ptr @dy, i64 %k
  %qy = getelementptr double, ptr @gy, i64 %k
  %pz = getelementptr float, ptr @dz, i64 %k
  %qz = getelementptr float, ptr @gz, i64 %k
  %ax = load double, ptr %px
  %bx = load double, ptr %qx
  %ay = load double, ptr %py
  %by = load double, ptr %qy
  %az = load float, ptr %pz
  %bz = load float, ptr %qz
  %ex = fcmp oeq double %ax, %bx
  %ey = fcmp oeq double %ay, %by
  %ez = fcmp oeq float %az, %bz
  %ok1 = and i1 %ok, %ex
  %ok2 = and i1 %ok1, %ey
  %ok3 = and i1 %ok2, %ez
  %nz = fcmp one double %ax, 0.0
  %any2 = or i1 %any, %nz
  %knext = add nuw nsw i64 %k, 1
  %kdone = icmp eq i64 %knext, 5
  br i1 %kdone, label %exit, label %loop
exit:
  %all = and i1 %ok3, %any2
  ret i1 %all
}

define i32 @main() {
  call void @reset(double 0.0)
  call void @combined2(ptr @x, ptr @dx, ptr @y, ptr @dy, ptr @lengths, i64 6)
  call void @keep()
  call void @reset(double 0.0)
  call void @split2(ptr @x, ptr @dx, ptr @y, ptr @dy, ptr @lengths, i64 6)
  %ok2 = call i1 @same()
  call void @reset(double 0.0)
  call void @combinedmixed(ptr @x, ptr @dx, ptr @y, ptr @dy, ptr @z, ptr @dz, ptr @lengths, i64 6)
  call void @keep()
  call void @reset(double 0.0)
  call void @splitmixed(ptr @x, ptr @dx, ptr @y, ptr @dy, ptr @z, ptr @dz, ptr @lengths, i64 6)
  %okm = call i1 @same()
  call void @reset(double 0.5)
  %fwd = call double @fwdmixed(ptr @x, ptr @dx, ptr @y, ptr @dy, ptr @z, ptr @dz, ptr @lengths, i64 6)
  call void @reset(double 0.5)
  %fwdsplit = call double @fwdsplitmixed(ptr @x, ptr @dx, ptr @y, ptr @dy, ptr @z, ptr @dz, ptr @lengths, i64 6)
  %okf = fcmp oeq double %fwd, %fwdsplit
  %nzf = fcmp one double %fwd, 0.0
  %okt = and i1 %okf, %nzf
  %a = and i1 %ok2, %okm
  %all = and i1 %a, %okt
  %wrong = xor i1 %all, true
  %status = zext i1 %wrong to i32
  ret i32 %status
}

; The augmented pass allocates one table for v and t2, puts it in both their
; tape slots, and grows one buffer of two-value records for them.
; CHECK-LABEL: define internal { ptr, double } @augmented_ragged2(
; CHECK: event.preheader:
; CHECK-NEXT:   %mallocsize = mul nuw nsw i64 %n, 8
; CHECK-NEXT:   %[[LEN:.+]] = tail call noalias nonnull ptr @malloc(i64 %mallocsize)
; CHECK-NEXT:   store ptr %[[LEN]], ptr %[[TAPE:.+]], align 8
; CHECK-NEXT:   %[[ROWS:.+]] = add i64 %n, 1
; CHECK-NEXT:   %[[SIZE:.+]] = mul nuw nsw i64 %[[ROWS]], 8
; CHECK-NEXT:   %[[TABLE:.+]] = tail call noalias nonnull ptr @malloc(i64 %[[SIZE]])
; CHECK-NEXT:   %[[SLOT2:.+]] = getelementptr inbounds { ptr, ptr, ptr }, ptr %[[TAPE]], i32 0, i32 2
; CHECK-NEXT:   store ptr %[[TABLE]], ptr %[[SLOT2]], align 8
; CHECK-NEXT:   %[[SLOT1:.+]] = getelementptr inbounds { ptr, ptr, ptr }, ptr %[[TAPE]], i32 0, i32 1
; CHECK-NEXT:   store ptr %[[TABLE]], ptr %[[SLOT1]], align 8
; CHECK-NEXT:   store ptr null, ptr %[[TABLE]], align 8
; CHECK-NEXT:   br label %event
; CHECK: grow.i:
; CHECK-NEXT:   mul nuw nsw i64 %{{.+}}, 16
; CHECK-NEXT:   %[[BYTES:.+]] = mul nuw nsw i64 %{{.+}}, 16
; CHECK-NEXT:   call noalias ptr @malloc(i64 %[[BYTES]])
; CHECK-NOT: @malloc
; CHECK: row:
; CHECK-NOT: @malloc
; CHECK:   %[[W1:.+]] = add nuw i64 %v_groupused.0, %iv1
; CHECK-NEXT:   %[[W2:.+]] = mul nuw i64 %[[W1]], 2
; CHECK-NEXT:   %[[W3:.+]] = add nuw i64 %[[W2]], 1
; CHECK-NEXT:   %[[WP:.+]] = getelementptr inbounds double, ptr %[[VALUES:.+]], i64 %[[W3]]
; CHECK-NEXT:   store double %w, ptr %[[WP]], align 8
; CHECK-NEXT:   %[[V1:.+]] = add nuw i64 %v_groupused.0, %iv1
; CHECK-NEXT:   %[[V2:.+]] = mul nuw i64 %[[V1]], 2
; CHECK-NEXT:   %[[VP:.+]] = getelementptr inbounds double, ptr %[[VALUES]], i64 %[[V2]]
; CHECK-NEXT:   store double %v, ptr %[[VP]], align 8
; CHECK-NOT: @malloc
; CHECK: ret { ptr, double }

; The reverse pass reads v and t2 as fields 0 and 1 of the records and frees
; the group's buffer and table once.
; CHECK-LABEL: define internal void @differagged2(
; CHECK: invertevent.preheader:
; CHECK-NEXT:   tail call void @free(ptr nonnull %0)
; CHECK-NEXT:   %[[RVALUES:.+]] = load ptr, ptr %[[RTABLE:.+]], align 8
; CHECK-NEXT:   tail call void @free(ptr %[[RVALUES]])
; CHECK-NEXT:   tail call void @free(ptr nonnull %[[RTABLE]])
; CHECK-NEXT:   br label %invertentry
; CHECK: invertrow:
; CHECK:   %[[T1:.+]] = add nuw i64 %{{.+}}, %"iv1'ac.0"
; CHECK-NEXT:   %[[T2:.+]] = mul nuw i64 %[[T1]], 2
; CHECK-NEXT:   %[[T3:.+]] = add nuw i64 %[[T2]], 1
; CHECK-NEXT:   getelementptr inbounds double, ptr %{{.+}}, i64 %[[T3]]
; CHECK:   %[[R1:.+]] = add nuw i64 %{{.+}}, %"iv1'ac.0"
; CHECK-NEXT:   %[[R2:.+]] = mul nuw i64 %[[R1]], 2
; CHECK-NEXT:   getelementptr inbounds double, ptr %{{.+}}, i64 %[[R2]]
; CHECK-NOT: @free
; CHECK: {{^}}}{{$}}

; In @mixed the doubles form a group of two, whose table fills two tape slots,
; and the float is a group of one, whose table the tape holds as that of an
; ungrouped cache.
; CHECK-LABEL: define internal { ptr, double } @augmented_mixed(
; CHECK: event.preheader:
; CHECK-NEXT:   %mallocsize = mul nuw nsw i64 %n, 8
; CHECK-NEXT:   %[[MLEN:.+]] = tail call noalias nonnull ptr @malloc(i64 %mallocsize)
; CHECK-NEXT:   store ptr %[[MLEN]], ptr %[[MTAPE:.+]], align 8
; CHECK-NEXT:   add i64 %n, 1
; CHECK-NEXT:   %[[MSIZE:.+]] = mul nuw nsw i64 %{{.+}}, 8
; CHECK-NEXT:   %[[MTABLE:.+]] = tail call noalias nonnull ptr @malloc(i64 %[[MSIZE]])
; CHECK-NEXT:   %[[MSLOT2:.+]] = getelementptr inbounds { ptr, ptr, ptr, ptr }, ptr %[[MTAPE]], i32 0, i32 2
; CHECK-NEXT:   store ptr %[[MTABLE]], ptr %[[MSLOT2]], align 8
; CHECK-NEXT:   %[[MSLOT1:.+]] = getelementptr inbounds { ptr, ptr, ptr, ptr }, ptr %[[MTAPE]], i32 0, i32 1
; CHECK-NEXT:   store ptr %[[MTABLE]], ptr %[[MSLOT1]], align 8
; CHECK-NEXT:   store ptr null, ptr %[[MTABLE]], align 8
; CHECK-NEXT:   add i64 %n, 1
; CHECK-NEXT:   %[[FSIZE:.+]] = mul nuw nsw i64 %{{.+}}, 8
; CHECK-NEXT:   %[[FTABLE:.+]] = tail call noalias nonnull ptr @malloc(i64 %[[FSIZE]])
; CHECK-NEXT:   %[[FSLOT:.+]] = getelementptr inbounds { ptr, ptr, ptr, ptr }, ptr %[[MTAPE]], i32 0, i32 3
; CHECK-NEXT:   store ptr %[[FTABLE]], ptr %[[FSLOT]], align 8
; CHECK-NEXT:   store ptr null, ptr %[[FTABLE]], align 8
; CHECK-NEXT:   br label %event

; With split grouping off each cache has its own table and buffer.
; APART-LABEL: define internal { ptr, double } @augmented_ragged2(
; APART: event.preheader:
; APART-NEXT:   %mallocsize = mul nuw nsw i64 %n, 8
; APART-NEXT:   %[[ALEN:.+]] = tail call noalias nonnull ptr @malloc(i64 %mallocsize)
; APART-NEXT:   store ptr %[[ALEN]], ptr %[[ATAPE:.+]], align 8
; APART-NEXT:   add i64 %n, 1
; APART-NEXT:   %[[VSIZE:.+]] = mul nuw nsw i64 %{{.+}}, 8
; APART-NEXT:   %[[VTABLE:.+]] = tail call noalias nonnull ptr @malloc(i64 %[[VSIZE]])
; APART-NEXT:   %[[VSLOT:.+]] = getelementptr inbounds { ptr, ptr, ptr }, ptr %[[ATAPE]], i32 0, i32 1
; APART-NEXT:   store ptr %[[VTABLE]], ptr %[[VSLOT]], align 8
; APART-NEXT:   store ptr null, ptr %[[VTABLE]], align 8
; APART-NEXT:   add i64 %n, 1
; APART-NEXT:   %[[TSIZE:.+]] = mul nuw nsw i64 %{{.+}}, 8
; APART-NEXT:   %[[TTABLE:.+]] = tail call noalias nonnull ptr @malloc(i64 %[[TSIZE]])
; APART-NEXT:   %[[TSLOT:.+]] = getelementptr inbounds { ptr, ptr, ptr }, ptr %[[ATAPE]], i32 0, i32 2
; APART-NEXT:   store ptr %[[TTABLE]], ptr %[[TSLOT]], align 8
; APART-NEXT:   store ptr null, ptr %[[TTABLE]], align 8
; APART: grow.i:
; APART: grow.i{{[0-9]+}}:
; APART: ret { ptr, double }
