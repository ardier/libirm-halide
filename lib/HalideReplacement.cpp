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

#include "irm/Mutations/HalideReplacement.h"
#include <cassert>
#include <llvm/IR/DebugInfoMetadata.h>
#include <llvm/IR/DebugLoc.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Instruction.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>
#include <llvm/Support/raw_ostream.h>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cxxabi.h>
#include <memory>
#include <string>

using namespace irm;

/// Diagnostics for HalideReplacement::mutate()'s four bail-out paths.
///
/// canMutate() only checks that the callee's mangled name matches a mapping;
/// mutate() additionally requires the sibling to be resolvable and
/// link-safe, and silently does nothing when it is not. That asymmetry means
/// Mull can embed and report a mutation point that mutate() then never
/// applies, and the pipeline's own "equivalent" classification (emitted
/// .stmt byte-identical to baseline) cannot tell that case apart from a
/// mutation that really was applied and really had no observable effect.
///
/// This block only counts and (optionally) logs which of the four paths
/// fired; it changes no control flow anywhere in canMutate() or mutate().
/// Enabled by setting IRM_HALIDE_MUTATE_STATS in the environment -- with it
/// unset, the only added cost is one getenv() per process and a few
/// relaxed-atomic increments per mutate() call.
namespace {

enum class MutateOutcome {
  Applied,
  SkipNoCallee,        // path 1: not a direct call, or an indirect/bitcast callee
  SkipNoModule,         // defensive: callee has no parent module
  SkipSiblingAbsentLocal, // path 2: sibling missing and callee is a local definition
  SkipTypeMismatch,      // path 3: sibling exists under an unrelated signature
  SkipSiblingBodyless,   // path 4: sibling is a bodyless declaration, callee is defined here
  kCount,
};

constexpr std::array<const char *, static_cast<size_t>(MutateOutcome::kCount)> kOutcomeNames = {
    "applied",
    "skip_no_callee",
    "skip_no_module",
    "skip_sibling_absent_local",
    "skip_type_mismatch",
    "skip_sibling_bodyless",
};

bool statsEnabled() {
  static const bool enabled = std::getenv("IRM_HALIDE_MUTATE_STATS") != nullptr;
  return enabled;
}

bool perEventLogEnabled() {
  static const bool enabled = std::getenv("IRM_HALIDE_MUTATE_LOG") != nullptr;
  return enabled;
}

/// RTTI class name of the concrete HalideReplacement subclass (e.g.
/// "irm::Halide_AddToMul", or already-underscored names like
/// "irm::Halide_vectorize_to_unroll" for the schedule/.def-generated
/// operators) -- every mutator is its own subclass, so this identifies which
/// one fired without threading an extra name parameter through ~40 trivial
/// constructors.
std::string mutatorLabel(const HalideReplacement &self) {
  int status = 0;
  std::unique_ptr<char, void (*)(void *)> demangled(
      abi::__cxa_demangle(typeid(self).name(), nullptr, nullptr, &status), std::free);
  if (status == 0 && demangled) {
    return demangled.get();
  }
  return typeid(self).name();
}

std::string locationOf(llvm::Instruction *instruction) {
  const llvm::DebugLoc &loc = instruction->getDebugLoc();
  if (!loc) {
    return "<no debug loc>";
  }
  std::string result;
  llvm::raw_string_ostream os(result);
  os << loc->getFilename() << ":" << loc.getLine() << ":" << loc.getCol();
  return os.str();
}

struct HalideReplacementStats {
  std::array<std::atomic<unsigned>, static_cast<size_t>(MutateOutcome::kCount)> counts{};

  ~HalideReplacementStats() {
    if (!statsEnabled()) {
      return;
    }
    unsigned total = 0;
    for (auto &c : counts) {
      total += c.load(std::memory_order_relaxed);
    }
    fprintf(stderr, "[HalideReplacement] mutate() calls: total=%u\n", total);
    for (size_t i = 0; i < kOutcomeNames.size(); ++i) {
      fprintf(stderr, "[HalideReplacement]   %-28s %u\n", kOutcomeNames[i],
              counts[i].load(std::memory_order_relaxed));
    }
  }
};

HalideReplacementStats &stats() {
  static HalideReplacementStats s;
  return s;
}

/// Records the outcome of one mutate() call: bumps the matching counter and,
/// if IRM_HALIDE_MUTATE_LOG is set, prints one line naming the mutator, the
/// mutation point's source location, and which of the four paths (or none)
/// fired. Called exactly once per mutate() invocation, right before every
/// return, so it cannot itself change which path is taken.
void record(const HalideReplacement &self, llvm::Instruction *instruction, MutateOutcome outcome) {
  if (!statsEnabled() && !perEventLogEnabled()) {
    return;
  }
  stats().counts[static_cast<size_t>(outcome)].fetch_add(1, std::memory_order_relaxed);
  if (perEventLogEnabled()) {
    fprintf(stderr, "[HalideReplacement] %s at %s: %s\n", mutatorLabel(self).c_str(),
            locationOf(instruction).c_str(), kOutcomeNames[static_cast<size_t>(outcome)]);
  }
}

} // namespace

/// Halide's operator overloads are matched by their Itanium-mangled names: the
/// mangling of an operator is a fixed two-letter token (pl/mi/ml/dv) embedded
/// in an otherwise identical name, so swapping that token yields the mangled
/// name of the sibling operator with the same signature.
///
/// Both the match and the rewrite must run against the mangled name itself.
/// An earlier revision searched the *printed* IR instruction and then applied
/// the resulting offset to the mangled name; the two coordinate spaces are
/// unrelated, so the rewrite either produced a name no module contains (the
/// mutation was then silently dropped) or ran past the end of the mangled name
/// and threw std::out_of_range.
static bool findMapping(llvm::StringRef functionName,
                        const std::vector<std::pair<std::string, std::string>> &mappings,
                        std::string &newFunctionName) {
  for (const auto &mapping : mappings) {
    const size_t pos = functionName.find(mapping.first);
    if (pos == llvm::StringRef::npos) {
      continue;
    }
    newFunctionName = functionName.str();
    newFunctionName.replace(pos, mapping.first.length(), mapping.second);
    return newFunctionName != functionName;
  }
  return false;
}

/// Returns the direct callee of any call-like instruction, or nullptr.
///
/// llvm::CallBase covers both CallInst and InvokeInst. Whether a Halide API
/// call is emitted as `call` or `invoke` depends on whether a destructible
/// temporary happens to be live at the call site under the Itanium ABI, not on
/// any try/catch in the generator source, so matching only InvokeInst (as an
/// earlier revision did) silently skips a signature-dependent fraction of call
/// sites -- and all of them when the subject is built -fno-exceptions.
static llvm::Function *directCallee(llvm::Instruction *instruction) {
  auto *call = llvm::dyn_cast<llvm::CallBase>(instruction);
  if (call == nullptr) {
    return nullptr;
  }
  /// Null for indirect calls and for calls through a bitcast constant expr.
  return call->getCalledFunction();
}

HalideReplacement::HalideReplacement(std::vector<std::pair<std::string, std::string>> mappings)
    : mappings(std::move(mappings)) {}

bool HalideReplacement::canMutate(llvm::Instruction *instruction) {
  assert(instruction);

  llvm::Function *callee = directCallee(instruction);
  if (callee == nullptr) {
    return false;
  }

  std::string newFunctionName;
  if (!findMapping(callee->getName(), mappings, newFunctionName)) {
    return false;
  }

  /// EXPERIMENTAL (wip-q-canmutate-fix, validation spike, not the shipped
  /// behaviour): mirror mutate()'s three link-safety checks here, read-only,
  /// so an inapplicable point is never reported as a mutation point in the
  /// first place. See mutate() for what each check protects against; this is
  /// intentionally a query only -- it must never call getOrInsertFunction,
  /// which would mutate the module during the search phase.
  llvm::Module *module = callee->getParent();
  if (module == nullptr) {
    return false;
  }
  llvm::FunctionType *calleeType = callee->getFunctionType();
  llvm::Function *newFunction = module->getFunction(newFunctionName);
  if (newFunction == nullptr) {
    return callee->isDeclaration();
  }
  if (newFunction->getFunctionType() != calleeType) {
    return false;
  }
  if (newFunction->isDeclaration() && !callee->isDeclaration()) {
    return false;
  }
  return true;
}

void HalideReplacement::mutate(llvm::Instruction *instruction) {
  assert(instruction);

  auto *call = llvm::dyn_cast<llvm::CallBase>(instruction);
  if (call == nullptr) {
    record(*this, instruction, MutateOutcome::SkipNoCallee);
    return;
  }
  llvm::Function *callee = call->getCalledFunction();
  if (callee == nullptr) {
    record(*this, instruction, MutateOutcome::SkipNoCallee);
    return;
  }

  std::string newFunctionName;
  if (!findMapping(callee->getName(), mappings, newFunctionName)) {
    /// canMutate() said no for the same reason; not one of the four bail-out
    /// paths this instrumentation is measuring, and not reachable when
    /// mutate() is only ever called on a point canMutate() approved.
    return;
  }

  llvm::Module *module = callee->getParent();
  if (module == nullptr) {
    record(*this, instruction, MutateOutcome::SkipNoModule);
    return;
  }

  llvm::FunctionType *calleeType = callee->getFunctionType();

  /// The sibling operator is frequently absent: a translation unit that only
  /// ever writes `a + b` never references Halide's operator-, so there is
  /// nothing in the module to redirect to.
  ///
  /// Declaring it is only sound when the original callee is itself an external
  /// declaration. Then both names resolve out of the same library at link
  /// time, and the two overloads share a signature by construction.
  ///
  /// When the callee is *defined* in this module it is a template
  /// instantiation the compiler emitted linkonce_odr -- Halide's operator
  /// overloads are templated over their operand types, so `x * s_sigma` with a
  /// Var and a GeneratorParam<int> instantiates
  /// operator*<Var, GeneratorParam<int>> right here. The sibling would have to
  /// be instantiated too, and nothing in the program does that, so emitting a
  /// bare declaration for it yields an undefined reference that fails the
  /// link of the whole instrumented binary -- taking every other mutant in it
  /// down as well. Skip instead.
  llvm::Function *newFunction = module->getFunction(newFunctionName);
  if (newFunction == nullptr) {
    if (!callee->isDeclaration()) {
      record(*this, instruction, MutateOutcome::SkipSiblingAbsentLocal);
      return;
    }
    llvm::FunctionCallee inserted = module->getOrInsertFunction(newFunctionName, calleeType);
    newFunction = llvm::dyn_cast<llvm::Function>(inserted.getCallee());
  }
  if (newFunction == nullptr) {
    record(*this, instruction, MutateOutcome::SkipSiblingAbsentLocal);
    return;
  }

  /// CallBase::setCalledFunction asserts that the return type is unchanged, so
  /// a name collision against an unrelated symbol must not be substituted.
  if (newFunction->getFunctionType() != calleeType) {
    record(*this, instruction, MutateOutcome::SkipTypeMismatch);
    return;
  }

  /// Same hazard from the other direction: the sibling is present but only as
  /// a declaration, while the original is defined here. Nothing provides a
  /// body for the sibling either, so redirecting to it would not link.
  if (newFunction->isDeclaration() && !callee->isDeclaration()) {
    record(*this, instruction, MutateOutcome::SkipSiblingBodyless);
    return;
  }

  call->setCalledFunction(newFunction);
  record(*this, instruction, MutateOutcome::Applied);
}
