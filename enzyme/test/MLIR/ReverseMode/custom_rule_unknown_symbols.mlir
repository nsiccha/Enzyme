// RUN: not %eopt %s --allow-unregistered-dialect --lower-enzyme-custom-rules-to-func --mlir-print-ir-after-failure 2>&1 | FileCheck %s

// An unrelated unregistered region prevents complete symbol-use enumeration.
// Diagnose it before mutating the rule, retaining both definition and use.
// CHECK: error: cannot lower a custom reverse rule with unknown symbol uses
// CHECK: IR Dump After
// CHECK: func.func @identity(%arg0: f64) -> f64 attributes {enzyme.custom_rule = @identity_rule}
// CHECK: enzyme.custom_reverse_rule @identity_rule
// CHECK: enzyme.custom_reverse_rule.augmented_primal
// CHECK: enzyme.custom_reverse_rule.reverse
// CHECK: "audit.unknown"
// CHECK-NOT: @identity_rule_primal
// CHECK-NOT: @identity_rule_reverse

module {
  func.func @identity(%x: f64) -> f64 attributes {enzyme.custom_rule = @identity_rule} {
    return %x : f64
  }
  enzyme.custom_reverse_rule @identity_rule {

    enzyme.custom_reverse_rule.augmented_primal (%x: f64) -> f64 {

      enzyme.yield %x : f64
    }
    enzyme.custom_reverse_rule.reverse (%dy: f64) -> f64 {

      enzyme.yield %dy : f64
    }
    enzyme.yield
  } <{activity = [#enzyme.activity<enzyme_active>], ret_activity = [#enzyme.activity<enzyme_active>], function_type = (f64) -> f64}>
  "audit.unknown"() ({ "audit.end"() : () -> () }) : () -> ()
}
