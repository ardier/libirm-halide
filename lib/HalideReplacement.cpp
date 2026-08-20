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
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Instruction.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>
#include <string>

using namespace irm;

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
  return findMapping(callee->getName(), mappings, newFunctionName);
}

void HalideReplacement::mutate(llvm::Instruction *instruction) {
  assert(instruction);

  auto *call = llvm::dyn_cast<llvm::CallBase>(instruction);
  if (call == nullptr) {
    return;
  }
  llvm::Function *callee = call->getCalledFunction();
  if (callee == nullptr) {
    return;
  }

  std::string newFunctionName;
  if (!findMapping(callee->getName(), mappings, newFunctionName)) {
    return;
  }

  llvm::Module *module = callee->getParent();
  if (module == nullptr) {
    return;
  }

  llvm::FunctionType *calleeType = callee->getFunctionType();

  /// The sibling operator is frequently absent: a translation unit that only
  /// ever writes `a + b` never references Halide's operator-, so there is
  /// nothing in the module to redirect to. Declaring it is sound -- the two
  /// overloads share a signature by construction, and the definition is
  /// resolved from libHalide at link time.
  llvm::Function *newFunction = module->getFunction(newFunctionName);
  if (newFunction == nullptr) {
    llvm::FunctionCallee inserted = module->getOrInsertFunction(newFunctionName, calleeType);
    newFunction = llvm::dyn_cast<llvm::Function>(inserted.getCallee());
  }
  if (newFunction == nullptr) {
    return;
  }

  /// CallBase::setCalledFunction asserts that the return type is unchanged, so
  /// a name collision against an unrelated symbol must not be substituted.
  if (newFunction->getFunctionType() != calleeType) {
    return;
  }

  call->setCalledFunction(newFunction);
}
