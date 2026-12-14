// SPDX-License-Identifier: Apache-2.0
// gpu_blas_loader_test.cpp: the run-time loader of cuBLAS / hipBLAS (RFC-0003). A missing or
// wrong library gives nullptr and a one-line note, never a crash; the real library loads on a
// machine that has it.

#include <iostream>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "blas/blas_loader.h"

namespace {

TEST(BlasLoader, MissingLibraryGivesNullAndANote) {
    const std::vector<std::string> candidates = {"libulie_no_such_blas.so.1",
                                                 "libulie_no_such_blas.so"};
    std::string note;
    EXPECT_EQ(ulie::gpu::load_blas(candidates, note), nullptr);
    EXPECT_NE(note.find("not found"), std::string::npos) << note;
    EXPECT_NE(note.find("libulie_no_such_blas.so.1, libulie_no_such_blas.so"), std::string::npos)
        << note;
    EXPECT_EQ(note.find('\n'), std::string::npos);
}

#if defined(__linux__)
TEST(BlasLoader, ALibraryWithoutTheFunctionsIsRejected) {
    const std::vector<std::string> candidates = {"libm.so.6"};  // loads, has no BLAS symbols
    std::string note;
    EXPECT_EQ(ulie::gpu::load_blas(candidates, note), nullptr);
    EXPECT_NE(note.find("libm.so.6: no symbol"), std::string::npos) << note;
}
#endif

TEST(BlasLoader, CandidatesTryTheBundledFolderFirst) {
    const std::vector<std::string> c = ulie::gpu::default_blas_candidates();
    ASSERT_GE(c.size(), 2U);
    EXPECT_NE(c.front().find("/lib/"), std::string::npos) << c.front();
    EXPECT_EQ(c.back().find('/'), std::string::npos) << c.back();  // plain name: system path
}

TEST(BlasLoader, LoadsTheVendorLibraryWhenInstalled) {
    const ulie::gpu::BlasApi* api = ulie::gpu::blas_api();
    std::cout << "blas: " << ulie::gpu::blas_note() << "\n";
    if (api == nullptr) {
        GTEST_SKIP() << ulie::gpu::blas_note();
    }
    EXPECT_TRUE(api->name == "cublas" || api->name == "hipblas");
    EXPECT_NE(api->create, nullptr);
    EXPECT_NE(api->sgemm, nullptr);
    EXPECT_EQ(ulie::gpu::blas_note().rfind("loaded ", 0), 0U);
    EXPECT_EQ(api, ulie::gpu::blas_api());  // loaded once
}

}  // namespace
