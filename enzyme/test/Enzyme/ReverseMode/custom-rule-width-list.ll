; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;EMPTY;//" %s | %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify" -S | FileCheck %s --check-prefix=EMPTY; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;LENGTH;//; s/ptr null, i64 %bytes/ptr null, i64 %n/" %s | %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify" -S | FileCheck %s --check-prefix=EMPTY; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;FILLED;//" %s | %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify" -S | FileCheck %s --check-prefix=EMPTY; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/ptr null, i64 %bytes$/ptr null, i64 0\n  %nint = inttoptr i64 %bytes to ptr/; s/store ptr %nend/store ptr %nint/; s/ptr @copy(ptr %c) ;ORIGINAL/ptr @plain()/; s/^;FILLED;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=REFUSED; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;OTHER;//" %s | %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify" -S | FileCheck %s --check-prefix=EMPTY; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/ptr null, i64 %bytes$/ptr null, i64 0\n  %nint = inttoptr i64 %bytes to ptr/; s/store ptr %nend/store ptr %nint/; s/ptr @copy(ptr %c) ;ORIGINAL/ptr @plain()/; s/^;OTHER;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=REFUSED; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;ROOM;//" %s | %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify" -S | FileCheck %s --check-prefix=EMPTY; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;GROWS;//; s/label %none,/label %fill,/; s/;NULL/, [ null, %entry ]/" %s | %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify" -S | FileCheck %s --check-prefix=EMPTY; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;EMPTY;//; s/label %none,/label %fill,/; s/;NULL/, [ null, %entry ]/; s/ptr %d, i64 %bytes$/ptr %d, i64 %bytes\n  %row = getelementptr inbounds double, ptr %d, i64 %k\n  store ptr %row, ptr %oend/" %s | %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify" -S | FileCheck %s --check-prefix=EMPTY; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;ORDER;//" %s | %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify" -S | FileCheck %s --check-prefix=EMPTY; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;EMPTY;//; s/^;TESTED;//" %s | %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify" -S | FileCheck %s --check-prefix=EMPTY; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;OTHER;//; s/icmp eq ptr %end, %c/icmp eq i64 %k, 0/; s/label %none,/label %fill,/; s/;NULL/, [ null, %entry ]/" %s | %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify" -S | FileCheck %s --check-prefix=EMPTY; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;EMPTY;//; s/label %none,/label %fill,/; s/;NULL/, [ null, %entry ]/; s/ptr %d, i64 %bytes$/ptr %d, i64 %k/" %s | %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify" -S | FileCheck %s --check-prefix=EMPTY; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;EMPTY;//; s/^;USED;//" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=USED; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;EMPTY;//; s/^;USED;//; s/^  %added = .*/  %mark = or i64 %by, 8\n  %added = add i64 %int, %mark/" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=USED; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;EMPTY;//; s/^;USED;//; s/^  %added = .*/  %eighth = lshr i64 %by, 3\n  %whole = shl i64 %eighth, 3\n  %added = add i64 %int, %whole/" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=USED; fi

; A rule that returns an object with a copy of a list, whose begin and end the
; program has, as std::vector does. LLVM computes the end of each copy in bytes,
; and for an empty list from null. Adding something else to null is undefined,
; so that this is no number, whatever tells that the list is empty (EMPTY,
; LENGTH, ROOM, GROWS), and also where something else is tested (FILLED, OTHER).
;
; It is one if it is added as an integer, which can say where the program has
; memory for the shadow, unless the original gets the same. It does not where
; that is made by @plain (REFUSED).
;
; An integer of the program that is added can also be an address of the program,
; so that the rule must not store there (USED). The same holds if the integer is
; divided and multiplied again, or some of its bits are set. What a pointer in a
; table is does not depend on the order of the blocks (ORDER). A rule can test a
; shadow for null that it has accessed (TESTED).

@__enzyme_register_gradient_mk = global [3 x ptr] [ptr @mk, ptr @mk_aug, ptr @mk_rev]
@__enzyme_register_gradient_get = global [3 x ptr] [ptr @get, ptr @get_aug, ptr @get_rev]

%list = type { ptr, ptr, ptr }

declare noalias ptr @malloc(i64)
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)

define internal ptr @mk(ptr noalias %c, ptr noalias %x) {
entry:
  %o = call ptr @copy(ptr %c)
  %vp = getelementptr inbounds %list, ptr %o, i64 0, i32 2
  %v = load ptr, ptr %vp
  %xv = load double, ptr %x
  store double %xv, ptr %v
  ret ptr %o
}

define internal ptr @copy(ptr %c) {
entry:
  %o = call ptr @malloc(i64 32)
  %cend = getelementptr inbounds i8, ptr %c, i64 8
  %end = load ptr, ptr %cend
  %begin = load ptr, ptr %c
  %e = ptrtoint ptr %end to i64
  %b = ptrtoint ptr %begin to i64
  %bytes = sub i64 %e, %b
  %oend = getelementptr inbounds i8, ptr %o, i64 8
  %kp = getelementptr inbounds i8, ptr %c, i64 16
  %k = load i64, ptr %kp
;EMPTY;  %empty = icmp eq ptr %end, %begin
;LENGTH;  %n = ashr exact i64 %bytes, 2
;LENGTH;  %empty = icmp eq i64 %n, 0
;ROOM;  %n = ashr exact i64 %bytes, 2
;ROOM;  %empty = icmp uge i64 0, %n
;GROWS;  %len = add i64 %bytes, %bytes
;GROWS;  %empty = icmp eq i64 %len, 0
;ORDER;  %empty = icmp eq ptr %end, %begin
;FILLED;  %empty = icmp ne ptr %end, %begin
;OTHER;  %empty = icmp eq ptr %end, %c
  br i1 %empty, label %none, label %some

none:
;ROOM;  %copies = icmp sgt i64 %bytes, 0
;ROOM;  br i1 %copies, label %copies.yes, label %copies.no
;ROOM;copies.yes:
;ROOM;  call void @llvm.memset.p0.i64(ptr %o, i8 1, i64 16, i1 false)
;ROOM;  br label %copies.no
;ROOM;copies.no:
  %nend = getelementptr inbounds i8, ptr null, i64 %bytes
  store ptr null, ptr %o
  store ptr %nend, ptr %oend
  br label %done

some:
  %m = call ptr @malloc(i64 %bytes)
  br label %fill

fill:
  %d = phi ptr [ %m, %some ] ;NULL
  store ptr %d, ptr %o
  %dend = getelementptr inbounds i8, ptr %d, i64 %bytes
  store ptr %dend, ptr %oend
  call void @llvm.memcpy.p0.p0.i64(ptr %d, ptr %begin, i64 %bytes, i1 false)
  br label %done

done:
  %v = call ptr @malloc(i64 8)
  store double 0.0, ptr %v
  %ov = getelementptr inbounds i8, ptr %o, i64 16
  store ptr %v, ptr %ov
;USED;  %no = icmp eq i64 %k, 0
;USED;  br i1 %no, label %used, label %own
;USED;own:
;USED;  %mine = call ptr @malloc(i64 24)
;USED;  br label %used
;USED;used:
;USED;  %base = phi ptr [ %mine, %own ], [ null, %done ]
;USED;  %byp = getelementptr inbounds i8, ptr %c, i64 24
;USED;  %by = load i64, ptr %byp
;USED;  %int = ptrtoint ptr %base to i64
;USED;  %added = add i64 %int, %by
;USED;  %at = inttoptr i64 %added to ptr
;USED;  %oat = getelementptr inbounds i8, ptr %o, i64 24
;USED;  store ptr %at, ptr %oat
;USED;  store double 0.0, ptr %at
;ORDER;  %tab = call ptr @malloc(i64 32)
;ORDER;  call void @llvm.memset.p0.i64(ptr %tab, i8 0, i64 32, i1 false)
;ORDER;  %two = call ptr @malloc(i64 16)
;ORDER;  call void @llvm.memset.p0.i64(ptr %two, i8 0, i64 16, i1 false)
;ORDER;  %more = icmp sgt i64 %k, 2
;ORDER;  br i1 %more, label %more.yes, label %more.no
;ORDER;more.yes:
;ORDER;  store double 1.0, ptr %v
;ORDER;  br label %more.no
;ORDER;more.no:
;ORDER;  %from = getelementptr inbounds ptr, ptr %tab, i64 %k
;ORDER;  %moved = load ptr, ptr %from
;ORDER;  %most = icmp sgt i64 %k, 4
;ORDER;  br i1 %most, label %most.yes, label %most.no
;ORDER;most.yes:
;ORDER;  store double 2.0, ptr %v
;ORDER;  br label %most.no
;ORDER;most.no:
;ORDER;  %to = getelementptr inbounds ptr, ptr %two, i64 %k
;ORDER;  store ptr %moved, ptr %to
;ORDER;  %back = load ptr, ptr %two
;ORDER;  %oq = getelementptr inbounds i8, ptr %o, i64 24
;ORDER;  store ptr %back, ptr %oq
  ret ptr %o
}

define internal ptr @plain() {
entry:
  %o = call ptr @malloc(i64 32)
  call void @llvm.memset.p0.i64(ptr %o, i8 0, i64 32, i1 false)
  %v = call ptr @malloc(i64 8)
  %ov = getelementptr inbounds i8, ptr %o, i64 16
  store ptr %v, ptr %ov
  ret ptr %o
}

define internal { ptr, ptr, ptr } @mk_aug(ptr noalias %c, ptr %dc, ptr noalias %x, ptr %dx) {
entry:
  %o = call ptr @copy(ptr %c) ;ORIGINAL
  %vp = getelementptr inbounds %list, ptr %o, i64 0, i32 2
  %v = load ptr, ptr %vp
  %xv = load double, ptr %x
  store double %xv, ptr %v
  %d = call ptr @copy(ptr %c)
;TESTED;  %np = getelementptr inbounds i8, ptr %c, i64 24
;TESTED;  %num = load i64, ptr %np
;TESTED;  %on = getelementptr inbounds i8, ptr %o, i64 24
;TESTED;  store i64 %num, ptr %on
;TESTED;  %null = icmp eq ptr %d, null
;TESTED;  br i1 %null, label %skip, label %set
;TESTED;set:
;TESTED;  %dn = getelementptr inbounds i8, ptr %d, i64 24
;TESTED;  store i64 %num, ptr %dn
;TESTED;  br label %skip
;TESTED;skip:
  %r0 = insertvalue { ptr, ptr, ptr } undef, ptr %d, 0
  %r1 = insertvalue { ptr, ptr, ptr } %r0, ptr %o, 1
  %r2 = insertvalue { ptr, ptr, ptr } %r1, ptr %d, 2
  ret { ptr, ptr, ptr } %r2
}

define internal void @mk_rev(ptr %c, ptr %dc, ptr %x, ptr %dx, ptr %d) {
entry:
  %vp = getelementptr inbounds %list, ptr %d, i64 0, i32 2
  %v = load ptr, ptr %vp
  %dv = load double, ptr %v
  %old = load double, ptr %dx
  %new = fadd double %old, %dv
  store double %new, ptr %dx
  ret void
}

define internal void @get(ptr noalias %o, ptr noalias %y) {
entry:
  %vp = getelementptr inbounds %list, ptr %o, i64 0, i32 2
  %v = load ptr, ptr %vp
  %r = load double, ptr %v
  store double %r, ptr %y
  ret void
}

define internal void @get_aug(ptr noalias %o, ptr %do, ptr noalias %y, ptr %dy) {
entry:
  call void @get(ptr %o, ptr %y)
  ret void
}

define internal void @get_rev(ptr %o, ptr %do, ptr %y, ptr %dy) {
entry:
  %vp = getelementptr inbounds %list, ptr %do, i64 0, i32 2
  %v = load ptr, ptr %vp
  %old = load double, ptr %v
  %s = load double, ptr %dy
  %new = fadd double %old, %s
  store double %new, ptr %v
  store double 0.0, ptr %dy
  ret void
}

define void @f(ptr %c, ptr %x, ptr %y) {
entry:
  %o = call ptr @mk(ptr %c, ptr %x)
  call void @get(ptr %o, ptr %y)
  ret void
}

define void @caller(ptr %c, ptr %x, ptr %dx, ptr %dx2, ptr %y, ptr %dy, ptr %dy2) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_width", i64 2, metadata !"enzyme_const", ptr %c, metadata !"enzyme_dup", ptr %x, ptr %dx, ptr %dx2, metadata !"enzyme_dup", ptr %y, ptr %dy, ptr %dy2)
  ret void
}

declare void @__enzyme_autodiff(...)

; EMPTY: define internal {{.*}} @batchaugment_mk(

; USED: Enzyme: Cannot use the custom rule of mk for several shadows at once (enzyme_width).
; USED: The augmented forward pass mk_aug reads and writes memory behind a pointer stored in parameter 1 (c).

; REFUSED: Enzyme: Cannot use the custom rule of mk for several shadows at once (enzyme_width).
; REFUSED: The augmented forward pass mk_aug copies into a shadow a number that the original does not get at the same place.
