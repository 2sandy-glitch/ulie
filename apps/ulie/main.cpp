// SPDX-License-Identifier: Apache-2.0
// main.cpp: the ulie program. T01 skeleton: --version and --help; sub-commands come later.

#include <cstddef>
#include <iostream>
#include <ostream>
#include <span>
#include <string_view>

#include "ulie/version.h"

#if defined(ULIE_WITH_CUDA) || defined(ULIE_WITH_HIP)
#include "gpu_stub.h"
#endif

namespace {

constexpr int kExitOk = 0;
constexpr int kExitUsage = 2;

void print_usage(std::ostream& out) {
    out << "Usage: ulie [--version] [--help]\n"
           "\n"
           "ULIE, a small LLM inference engine.\n"
           "\n"
           "Options:\n"
           "  --version  print the version and exit\n"
           "  --help     print this help and exit\n"
           "\n"
           "Built backends: cpu";
#if defined(ULIE_WITH_CUDA) || defined(ULIE_WITH_HIP)
    out << ' ' << ulie::gpu::backend_name();
#endif
    out << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    const std::span<char*> args(argv, static_cast<std::size_t>(argc));
    if (args.size() <= 1) {
        print_usage(std::cout);
        return kExitOk;
    }
    for (const std::string_view arg : args.subspan(1)) {
        if (arg == "--version" || arg == "-V") {
            std::cout << "ulie " << ulie::version() << '\n';
            return kExitOk;
        }
        if (arg == "--help" || arg == "-h") {
            print_usage(std::cout);
            return kExitOk;
        }
        std::cerr << "ulie: unknown argument '" << arg << "'\n\n";
        print_usage(std::cerr);
        return kExitUsage;
    }
    return kExitOk;
}
