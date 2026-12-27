; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-julia-addr-load -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s; fi

; Reduced from Enzyme.jl on Julia 1.13:
;   @noinline function grow!(v, x) push!(v, x); v[1] * v[2] end
;   @noinline literal(x) = grow!([2.0], x)
;   top(x) = literal(x)^2
; @literal is differentiated in split mode, because @top uses its result again.
;
; The one call of @grow both reads the data pointer in the header %v and
; replaces it, by one of larger storage. Its reverse reads the pointer from the
; shadow header, after its augmented primal replaced it there too. A shadow
; header made anew in the reverse of @literal pointed to the storage from before
; the call. The reverse of @grow then added to and cleared the number past its
; end, the header of the next object on Julia's heap. So the tape must hold the
; shadow header.
;
; @fill is the control. It reads the data pointer from a header it leaves alone,
; and writes only numbers through it. A shadow header made anew holds the same
; pointer, so the tape does not need it.

declare noalias ptr @malloc(i64)

declare double @__enzyme_autodiff(...)

define double @dtop(double %x) {
  %r = call double (...) @__enzyme_autodiff(ptr @top, double %x)
  ret double %r
}

define double @dtop_fill(double %x) {
  %r = call double (...) @__enzyme_autodiff(ptr @top_fill, double %x)
  ret double %r
}

define double @top(double %x) {
  %r = call double @literal(double %x)
  %r2 = fmul double %r, %r
  ret double %r2
}

define double @top_fill(double %x) {
  %r = call double @literal_fill(double %x)
  %r2 = fmul double %r, %r
  ret double %r2
}

define internal double @literal(double %x) noinline {
entry:
  %v = alloca ptr, align 8
  %data = call noalias ptr @malloc(i64 8)
  store double 2.000000e+00, ptr %data, align 8
  store ptr %data, ptr %v, align 8
  %r = call double @grow(ptr %v, double %x)
  ret double %r
}

define internal double @grow(ptr nocapture %v, double %x) noinline {
entry:
  %old = load ptr, ptr %v, align 8
  %first = load double, ptr %old, align 8
  %new = call noalias ptr @malloc(i64 16)
  store double %first, ptr %new, align 8
  store ptr %new, ptr %v, align 8
  %data = load ptr, ptr %v, align 8
  %last = getelementptr inbounds double, ptr %data, i64 1
  store double %x, ptr %last, align 8
  %a = load double, ptr %data, align 8
  %b = load double, ptr %last, align 8
  %m = fmul double %a, %b
  ret double %m
}

define internal double @literal_fill(double %x) noinline {
entry:
  %v = alloca ptr, align 8
  %data = call noalias ptr @malloc(i64 8)
  store double 2.000000e+00, ptr %data, align 8
  store ptr %data, ptr %v, align 8
  %r = call double @fill(ptr %v, double %x)
  ret double %r
}

define internal double @fill(ptr nocapture readonly %v, double %x) noinline {
entry:
  %data = load ptr, ptr %v, align 8
  store double %x, ptr %data, align 8
  %a = load double, ptr %data, align 8
  %m = fmul double %a, %a
  ret double %m
}

; CHECK: define internal { double } @diffeliteral(double %x, double %differeturn, { { ptr, ptr, ptr }, ptr, ptr, ptr, ptr } %tapeArg)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[header:.+]] = extractvalue { { ptr, ptr, ptr }, ptr, ptr, ptr, ptr } %tapeArg, 3
; CHECK-NOT: alloca
; CHECK: call { double } @diffegrow(ptr %{{.+}}, ptr %[[header]], double undef, double %differeturn,
; CHECK: ret { double }

; CHECK: define internal { double } @diffeliteral_fill(double %x, double %differeturn, { ptr, ptr, ptr } %tapeArg)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[made:.+]] = alloca ptr, i64 1, align 8
; CHECK: store ptr %{{.+}}, ptr %[[made]], align 8
; CHECK-NEXT: call { double } @diffefill(ptr %{{.+}}, ptr %[[made]], double undef, double %differeturn)
; CHECK: ret { double }
