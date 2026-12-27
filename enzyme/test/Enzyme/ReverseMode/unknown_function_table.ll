; RUN: if [ %llvmver -ge 15 ]; then sed -e '/(ptr @through_structs,/d' %s | not %opt %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S -o /dev/null 2>&1 | FileCheck %s --check-prefix=TABLE; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e '/(ptr @through,/d' %s | not %opt %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S -o /dev/null 2>&1 | FileCheck %s --check-prefix=STRUCTS; fi

; Another file defines the functions that this one calls, so Enzyme does not
; know their derivatives. The program crashed when it ran the derivative.

@calls = external constant [2 x ptr]
@first = external constant { double, ptr }
@second = external constant { double, ptr }
@structs = private constant [2 x ptr] [ptr @first, ptr @second]

define void @through(ptr %x, i64 %i) {
entry:
  %slot = getelementptr inbounds [2 x ptr], ptr @calls, i64 0, i64 %i
  %f = load ptr, ptr %slot, align 8
  call void %f(ptr %x)
  ret void
}

; The structs in the table are defined in another file.
define void @through_structs(ptr %x, i64 %i) {
entry:
  %slot = getelementptr inbounds [2 x ptr], ptr @structs, i64 0, i64 %i
  %s = load ptr, ptr %slot, align 8
  %fp = getelementptr inbounds { double, ptr }, ptr %s, i64 0, i32 1
  %f = load ptr, ptr %fp, align 8
  call void %f(ptr %x)
  ret void
}

define void @derivatives(ptr %x, ptr %dx, i64 %i) {
entry:
  call void (...) @__enzyme_autodiff(ptr @through, metadata !"enzyme_dup", ptr %x, ptr %dx, i64 %i)
  call void (...) @__enzyme_autodiff(ptr @through_structs, metadata !"enzyme_dup", ptr %x, ptr %dx, i64 %i)
  ret void
}

declare void @__enzyme_autodiff(...)

; TABLE: No derivative available for a call through "calls", because another file defines that constant. Define it where this function is differentiated:   call void %f(ptr %x)
; STRUCTS: No derivative available for a call through "{{first|second}}", because another file defines that constant.
