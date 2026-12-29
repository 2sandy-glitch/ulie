// SPDX-License-Identifier: Apache-2.0
// exit_code_test.cpp: the exit code of a start-up step that failed (docs/user-guide/running.md
// section 4): 5 when memory ran out, whichever step it was, else the step's own code.

#include <gtest/gtest.h>

#include "commands.h"
#include "ulie/status.h"

namespace {

using ulie::Status;
using ulie::app::start_exit_code;

TEST(ExitCode, OutOfMemoryAtStartIsFive) {
    const Status too_large = Status::resource_exhausted("cuda:0: the model does not fit");
    EXPECT_EQ(start_exit_code(too_large, ulie::app::kExitModelLoad), 5);
    EXPECT_EQ(start_exit_code(too_large, ulie::app::kExitRuntimeError), 5);
    EXPECT_EQ(start_exit_code(Status::not_found("config.json"), ulie::app::kExitModelLoad), 4);
    EXPECT_EQ(start_exit_code(Status::internal("engine"), ulie::app::kExitRuntimeError), 1);
}

}  // namespace
