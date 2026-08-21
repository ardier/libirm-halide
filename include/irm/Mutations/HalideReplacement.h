//
//  Copyright 2019 Mull Project
//
//  Licensed under the Apache License, Version 2.0 (the "License");
//  you may not use this file except in compliance with the License.
//  You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
//  Unless required by applicable law or agreed to in writing, software
//  distributed under the License is distributed on an "AS IS" BASIS,
//  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
//  See the License for the specific language governing permissions and
//  limitations under the License.
//

#pragma once

#include "irm/ConstValues/ConstValueConstructor.h"
#include "irm/IRMutation.h"
#include <llvm/IR/Type.h>
#include <memory>
#include <vector>
#include <string>
#include <utility>

namespace irm {

class HalideReplacement : public IRMutation {
public:
  using ReplacementMapping = std::vector<std::pair<std::string, std::string>>;
  explicit HalideReplacement(ReplacementMapping mappings);
  
  bool canMutate(llvm::Instruction *instruction) override;
  void mutate(llvm::Instruction *instruction) override;

private:
  ReplacementMapping mappings;
};

// TODO add mutators

class Halide_AddToMul : public HalideReplacement {
public:
  explicit Halide_AddToMul() : HalideReplacement(ReplacementMapping{{"Halidepl", "Halideml"}}) {}
};

class Halide_AddToSub : public HalideReplacement {
public:
  explicit Halide_AddToSub() : HalideReplacement(ReplacementMapping{{"Halidepl", "Halidemi"}}) {}
};

class Halide_AddToDiv : public HalideReplacement {
public:
  explicit Halide_AddToDiv() : HalideReplacement(ReplacementMapping{{"Halidepl", "Halidedv"}}) {}
};

class Halide_SubToMul : public HalideReplacement {
public:
  explicit Halide_SubToMul() : HalideReplacement(ReplacementMapping{{"Halidemi", "Halideml"}}) {}
};

class Halide_SubToAdd : public HalideReplacement {
public:
  explicit Halide_SubToAdd() : HalideReplacement(ReplacementMapping{{"Halidemi", "Halidepl"}}) {}
};

class Halide_SubToDiv : public HalideReplacement {
public:
  explicit Halide_SubToDiv() : HalideReplacement(ReplacementMapping{{"Halidemi", "Halidedv"}}) {}
};

class Halide_MulToAdd : public HalideReplacement {
public:
  explicit Halide_MulToAdd() : HalideReplacement(ReplacementMapping{{"Halideml", "Halidepl"}}) {}
};

class Halide_MulToSub : public HalideReplacement {
public:
  explicit Halide_MulToSub() : HalideReplacement(ReplacementMapping{{"Halideml", "Halidemi"}}) {}
};

class Halide_MulToDiv : public HalideReplacement {
public:
  explicit Halide_MulToDiv() : HalideReplacement(ReplacementMapping{{"Halideml", "Halidedv"}}) {}
};

class Halide_DivToMul : public HalideReplacement {
public:
  explicit Halide_DivToMul() : HalideReplacement(ReplacementMapping{{"Halidedv", "Halideml"}}) {}
};

class Halide_DivToAdd : public HalideReplacement {
public:
  explicit Halide_DivToAdd() : HalideReplacement(ReplacementMapping{{"Halidedv", "Halidepl"}}) {}
};

class Halide_DivToSub : public HalideReplacement {
public:
  explicit Halide_DivToSub() : HalideReplacement(ReplacementMapping{{"Halidedv", "Halidemi"}}) {}
};

/// Schedule-directive swaps.
///
/// vectorize/unroll/parallel share one signature per arity, and Halide defines
/// the full 2x2 of {Func, Stage} x {1-arg, 3-arg} for all three. Matching the
/// mangled method token together with its first parameter
/// ("9vectorizeERKNS_9VarOrRVarE") therefore covers all four overloads of a
/// directive in a single mapping: the 3-arg name merely continues past the
/// matched prefix with RKNS_4ExprENS_12TailStrategyE, which the rewrite leaves
/// untouched. The class token (4Func / 5Stage) is likewise left alone, so the
/// substituted callee always has the same FunctionType as the original.
///
/// Unlike the arithmetic operators these tokens carry an Itanium length prefix
/// and differ in length (9vectorize / 6unroll / 8parallel), so the rewrite is
/// not length-preserving. Verified names: mull-ps/docs/halide-mangled-names.md.
class Halide_vectorize_to_unroll : public HalideReplacement {
public:
  explicit Halide_vectorize_to_unroll()
      : HalideReplacement(ReplacementMapping{ { "9vectorizeERKNS_9VarOrRVarE", "6unrollERKNS_9VarOrRVarE" } }) {}
};

class Halide_vectorize_to_parallel : public HalideReplacement {
public:
  explicit Halide_vectorize_to_parallel()
      : HalideReplacement(ReplacementMapping{ { "9vectorizeERKNS_9VarOrRVarE", "8parallelERKNS_9VarOrRVarE" } }) {}
};

class Halide_unroll_to_vectorize : public HalideReplacement {
public:
  explicit Halide_unroll_to_vectorize()
      : HalideReplacement(ReplacementMapping{ { "6unrollERKNS_9VarOrRVarE", "9vectorizeERKNS_9VarOrRVarE" } }) {}
};

class Halide_unroll_to_parallel : public HalideReplacement {
public:
  explicit Halide_unroll_to_parallel()
      : HalideReplacement(ReplacementMapping{ { "6unrollERKNS_9VarOrRVarE", "8parallelERKNS_9VarOrRVarE" } }) {}
};

class Halide_parallel_to_vectorize : public HalideReplacement {
public:
  explicit Halide_parallel_to_vectorize()
      : HalideReplacement(ReplacementMapping{ { "8parallelERKNS_9VarOrRVarE", "9vectorizeERKNS_9VarOrRVarE" } }) {}
};

class Halide_parallel_to_unroll : public HalideReplacement {
public:
  explicit Halide_parallel_to_unroll()
      : HalideReplacement(ReplacementMapping{ { "8parallelERKNS_9VarOrRVarE", "6unrollERKNS_9VarOrRVarE" } }) {}
};

/// compute_at/store_at granularity swaps.
///
/// Halide defines both for the same three parameter lists -- (LoopLevel),
/// (Func const &, Var const &) and (Func const &, RVar const &) -- so matching
/// the class and method tokens alone covers all three without synthesising a
/// name that does not exist.
class Halide_compute_at_to_store_at : public HalideReplacement {
public:
  explicit Halide_compute_at_to_store_at()
      : HalideReplacement(ReplacementMapping{ { "4Func10compute_at", "4Func8store_at" } }) {}
};

class Halide_store_at_to_compute_at : public HalideReplacement {
public:
  explicit Halide_store_at_to_compute_at()
      : HalideReplacement(ReplacementMapping{ { "4Func8store_at", "4Func10compute_at" } }) {}
};

/// Operators generated from libHalide's symbol table -- relational, logical,
/// bitwise, remainder, compound-assignment, unary and min/max swaps.
///
/// Unlike the hand-written classes above, which match a bare token such as
/// "Halidepl" and so cover a whole overload set at once, these carry fully
/// qualified mangled names on both sides of every mapping. That is deliberate:
/// several of these operator families are not uniformly overloaded. Halide
/// declares operator>= over (Expr const &, int) while operator< takes
/// (Expr, int), and operator<< has eleven std::ostream overloads that
/// operator>> does not. A token-level swap would silently produce names for
/// overloads that do not exist.
///
/// See HalideOperators.def for how the mappings are derived and why the
/// parameter encoding must match on both sides.
#define HALIDE_IR_OPERATOR_BEGIN(Name)                                                             \
  class Name : public HalideReplacement {                                                          \
  public:                                                                                          \
    explicit Name() : HalideReplacement(ReplacementMapping{
#define HALIDE_IR_MAPPING(From, To) { From, To },
#define HALIDE_IR_OPERATOR_END(Name)                                                               \
    }) {}                                                                                          \
  };
#include "irm/Mutations/HalideOperators.def"

} // namespace irm
