// RUN: %eopt %s --split-input-file --lower-enzyme-custom-rules-to-func --verify-each | FileCheck %s --enable-var-scope --implicit-check-not="enzyme."

// A hoisted enclosing constant does not belong to the live cache ABI.
module {
  func.func @constant(%x: f64) -> f64 attributes {enzyme.custom_rule = @constant_rule} {
    return %x : f64
  }
  enzyme.custom_reverse_rule @constant_rule {
    %c = arith.constant 2.0 : f64
    %cache = "enzyme.init"() : () -> !enzyme.Cache<f64>
    enzyme.custom_reverse_rule.augmented_primal (%x: f64) -> f64 {
      "enzyme.push"(%cache, %c) : (!enzyme.Cache<f64>, f64) -> ()
      enzyme.yield %x : f64
    }
    enzyme.custom_reverse_rule.reverse (%dy: f64) -> f64 {
      %saved = "enzyme.pop"(%cache) : (!enzyme.Cache<f64>) -> f64
      %scaled = arith.mulf %saved, %dy : f64
      enzyme.yield %scaled : f64
    }
    enzyme.yield
  } <{activity = [#enzyme.activity<enzyme_active>], ret_activity = [#enzyme.activity<enzyme_active>], function_type = (f64) -> f64}>

}

// CHECK-LABEL: func.func @constant(%arg0: f64) -> f64 {
// CHECK-LABEL: func.func private @constant_rule_primal(%arg0: f64) -> f64 {
// CHECK: return %arg0 : f64
// CHECK-LABEL: func.func private @constant_rule_reverse(%arg0: f64) -> f64 {
// CHECK: %[[C:.*]] = arith.constant 2.000000e+00 : f64
// CHECK: arith.mulf %[[C]], %arg0 : f64

// -----

// A primal argument must still travel through the cache.
module {
  func.func @argument(%x: f64) -> f64 attributes {enzyme.custom_rule = @argument_rule} {
    return %x : f64
  }
  enzyme.custom_reverse_rule @argument_rule {
    %c = arith.constant 2.0 : f64
    %cache = "enzyme.init"() : () -> !enzyme.Cache<f64>
    enzyme.custom_reverse_rule.augmented_primal (%x: f64) -> f64 {
      "enzyme.push"(%cache, %x) : (!enzyme.Cache<f64>, f64) -> ()
      enzyme.yield %x : f64
    }
    enzyme.custom_reverse_rule.reverse (%dy: f64) -> f64 {
      %saved = "enzyme.pop"(%cache) : (!enzyme.Cache<f64>) -> f64
      %scaled = arith.mulf %saved, %dy : f64
      enzyme.yield %scaled : f64
    }
    enzyme.yield
  } <{activity = [#enzyme.activity<enzyme_active>], ret_activity = [#enzyme.activity<enzyme_active>], function_type = (f64) -> f64}>

}

// CHECK-LABEL: func.func @argument(%arg0: f64) -> f64 {
// CHECK-LABEL: func.func private @argument_rule_primal(%arg0: f64) -> (f64, f64) {
// CHECK: return %arg0, %arg0 : f64, f64
// CHECK-LABEL: func.func private @argument_rule_reverse(%arg0: f64, %arg1: f64) -> f64 {
// CHECK: arith.mulf %arg1, %arg0 : f64

// -----

// A previously finalized rule has already exposed its ABI to calls. Keep
// those cache operands even if the cached value is available in both halves.
module {
  func.func @frozen(%x: f64) -> f64 attributes {enzyme.custom_rule = @frozen_rule} {
    return %x : f64
  }
  enzyme.custom_reverse_rule @frozen_rule {
    %c = arith.constant 2.0 : f64
    %cache = "enzyme.init"() : () -> !enzyme.Cache<f64>
    "enzyme.push"(%cache, %c) : (!enzyme.Cache<f64>, f64) -> ()
    %saved = "enzyme.pop"(%cache) : (!enzyme.Cache<f64>) -> f64
    enzyme.custom_reverse_rule.augmented_primal (%x: f64) -> f64 {
      enzyme.yield %x : f64
    }
    enzyme.custom_reverse_rule.reverse (%dy: f64) -> f64 {
      %scaled = arith.mulf %saved, %dy : f64
      enzyme.yield %scaled : f64
    }
    enzyme.yield
  } <{activity = [#enzyme.activity<enzyme_active>], ret_activity = [#enzyme.activity<enzyme_active>], function_type = (f64) -> f64}> attributes {enzyme.caches_final}

  func.func @frozen_calls(%x: f64, %dy: f64) -> f64 {
    %y, %cache = enzyme.call_augmented_primal @frozen_rule(%x) : (f64) -> f64 caches f64
    %dx = enzyme.call_custom_reverse @frozen_rule(%dy) caches(%cache : f64) : (f64) -> f64
    return %dx : f64
  }
}

// CHECK-LABEL: func.func @frozen_calls(%arg0: f64, %arg1: f64) -> f64 {
// CHECK: %[[CALL:.*]]:2 = call @frozen_rule_primal(%arg0) : (f64) -> (f64, f64)
// CHECK: call @frozen_rule_reverse(%arg1, %[[CALL]]#1) : (f64, f64) -> f64
// CHECK-LABEL: func.func private @frozen_rule_primal(%arg0: f64) -> (f64, f64) {
// CHECK: %[[C:.*]] = arith.constant 2.000000e+00 : f64
// CHECK: return %arg0, %[[C]] : f64, f64
// CHECK-LABEL: func.func private @frozen_rule_reverse(%arg0: f64, %arg1: f64) -> f64 {
// CHECK: arith.mulf %arg1, %arg0 : f64

// -----

// A known-empty symbol-use range still permits lowering.
module {
  enzyme.custom_reverse_rule @unused_rule {

    enzyme.custom_reverse_rule.augmented_primal (%x: f64) -> f64 {

      enzyme.yield %x : f64
    }
    enzyme.custom_reverse_rule.reverse (%dy: f64) -> f64 {

      enzyme.yield %dy : f64
    }
    enzyme.yield
  } <{activity = [#enzyme.activity<enzyme_active>], ret_activity = [#enzyme.activity<enzyme_active>], function_type = (f64) -> f64}>

}

// CHECK-LABEL: func.func private @unused_rule_primal(%arg0: f64) -> f64 {
// CHECK: return %arg0 : f64
// CHECK-LABEL: func.func private @unused_rule_reverse(%arg0: f64) -> f64 {
// CHECK: return %arg0 : f64
