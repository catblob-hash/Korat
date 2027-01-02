#pragma once
#include <string>
#include <vector>
#include "llm/model.h"

namespace korat::llm {
// korat-llm <model> stages <ids.json> <dir>: passes of every kind a server makes (prompts of many lengths, in chunks, decode steps
// of one and of many sequences, both in one pass, a sequence that goes on from a saved prefix), each with the residual

// official class
int stages(Model& m, const std::vector<int>& ids, const std::string& dir);
// korat-llm <model> long <ids.json> <dir> <rows,rows..>: a prompt in one pass of each of these numbers of rows, alone, behind some tokens, and beside steps and a second prompt: every row behind every

int long_passes(Model& m, const std::vector<int>& ids, const std::vector<int>& lens, const std::string& dir);
// (chonk_test.cpp)
int chonk_names(const std::string& params, const std::string& adapters);  // chonk_test.cpp
int chonk_drafts(Model& m, const std::vector<int>& ids, const std::string& out, const std::vector<int>& places);
}  // namespace korat::llm
