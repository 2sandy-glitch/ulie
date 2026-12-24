// SPDX-License-Identifier: Apache-2.0
// blas_loader.cu: opens cuBLAS or hipBLAS at run time (RFC-0003). A .cu file only so that it sees
// the runtime version through vendor.h; it has no device code.

#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "blas/blas_loader.h"
#include "vendor.h"

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#include <unistd.h>
#endif

namespace ulie::gpu {

namespace {

#if defined(ULIE_HIP)
constexpr const char* kName = "hipblas";
constexpr const char* kCreate = "hipblasCreate";
constexpr const char* kDestroy = "hipblasDestroy";
constexpr const char* kSetStream = "hipblasSetStream";
constexpr const char* kSgemm = "hipblasSgemm";
constexpr int kOpN = 111;                         // HIPBLAS_OP_N
constexpr int kOpT = 112;                         // HIPBLAS_OP_T
constexpr const char* kGemmEx = "hipblasGemmEx";  // hipBLAS 3: hipDataType, hipblasComputeType_t
constexpr int kComputeF32 = 2;                    // HIPBLAS_COMPUTE_32F
constexpr int kAlgoDefault = 160;                 // HIPBLAS_GEMM_DEFAULT
#else
constexpr const char* kName = "cublas";
constexpr const char* kCreate = "cublasCreate_v2";
constexpr const char* kDestroy = "cublasDestroy_v2";
constexpr const char* kSetStream = "cublasSetStream_v2";
constexpr const char* kSgemm = "cublasSgemm_v2";
constexpr int kOpN = 0;  // CUBLAS_OP_N
constexpr int kOpT = 1;  // CUBLAS_OP_T
constexpr const char* kGemmEx = "cublasGemmEx";
constexpr int kComputeF32 = 68;   // CUBLAS_COMPUTE_32F
constexpr int kAlgoDefault = -1;  // CUBLAS_GEMM_DEFAULT
#endif

void* open_library(const std::string& file, std::string& error) {
#if defined(_WIN32)
    HMODULE h = LoadLibraryA(file.c_str());
    if (h == nullptr) {
        error = "LoadLibrary error " + std::to_string(GetLastError());
    }
    return reinterpret_cast<void*>(h);
#else
    void* h = dlopen(file.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (h == nullptr) {
        const char* e = dlerror();
        error = e != nullptr ? e : "dlopen failed";
    }
    return h;
#endif
}

void close_library(void* library) {
#if defined(_WIN32)
    FreeLibrary(reinterpret_cast<HMODULE>(library));
#else
    dlclose(library);
#endif
}

void* find_symbol(void* library, const char* symbol) {
#if defined(_WIN32)
    return reinterpret_cast<void*>(GetProcAddress(reinterpret_cast<HMODULE>(library), symbol));
#else
    return dlsym(library, symbol);
#endif
}

// The directory of the running executable, with a trailing separator; "" when unknown.
std::string exe_dir() {
    std::string path(4096, '\0');
#if defined(_WIN32)
    const DWORD n = GetModuleFileNameA(nullptr, path.data(), static_cast<DWORD>(path.size()));
    path.resize(n);
    const size_t cut = path.find_last_of("\\/");
#else
    const ssize_t n = readlink("/proc/self/exe", path.data(), path.size() - 1);
    path.resize(n > 0 ? static_cast<size_t>(n) : 0);
    const size_t cut = path.rfind('/');
#endif
    return cut == std::string::npos ? std::string() : path.substr(0, cut + 1);
}

template <typename Fn>
bool bind(void* library, const char* symbol, Fn& out, std::string& error) {
    out = reinterpret_cast<Fn>(find_symbol(library, symbol));
    if (out == nullptr) {
        error = std::string("no symbol ") + symbol;
        return false;
    }
    return true;
}

struct Global {
    std::once_flag once;
    std::unique_ptr<BlasApi> api;
    std::string note;
};

Global& global() {
    // Never destroyed: BLAS handles may outlive static destructors.
    static Global* g = new Global();  // NOLINT(cppcoreguidelines-owning-memory)
    return *g;
}

}  // namespace

BlasApi::~BlasApi() {
    if (library != nullptr) {
        close_library(library);
    }
}

std::vector<std::string> default_blas_candidates() {
    std::vector<std::string> names;
#if defined(ULIE_HIP)
    names = {"libhipblas.so.3", "libhipblas.so"};
#elif defined(_WIN32)
    names = {"cublas64_" + std::to_string(CUDART_VERSION / 1000) + ".dll"};
#else
    names = {"libcublas.so." + std::to_string(CUDART_VERSION / 1000), "libcublas.so"};
#endif
    std::vector<std::string> out;
    const std::string dir = exe_dir();
    if (!dir.empty()) {
        for (const std::string& n : names) {
            out.push_back(dir + "lib/" + n);
        }
    }
    out.insert(out.end(), names.begin(), names.end());
    return out;
}

std::unique_ptr<BlasApi> load_blas(std::span<const std::string> candidates, std::string& note) {
    std::string tried;
    std::string last_error;
    for (const std::string& file : candidates) {
        tried += (tried.empty() ? "" : ", ") + file;
        void* library = open_library(file, last_error);
        if (library == nullptr) {
            continue;
        }
        auto api = std::make_unique<BlasApi>();
        api->library = library;
        if (bind(library, kCreate, api->create, last_error) &&
            bind(library, kDestroy, api->destroy, last_error) &&
            bind(library, kSetStream, api->set_stream, last_error) &&
            bind(library, kSgemm, api->sgemm, last_error)) {
            api->name = kName;
            api->path = file;
            api->op_n = kOpN;
            api->op_t = kOpT;
            // Optional: a library without GemmEx still serves FP32; 16-bit weights then use
            // the generic kernel.
            api->gemm_ex = reinterpret_cast<decltype(api->gemm_ex)>(find_symbol(library, kGemmEx));
            api->compute_f32 = kComputeF32;
            api->algo_default = kAlgoDefault;
            note = "loaded " + file;
            return api;
        }
        last_error = file + ": " + last_error;
    }
    note = std::string(kName) + " not found (tried " + tried + "; last error: " + last_error + ")";
    for (char& ch : note) {
        if (ch == '\n') {
            ch = ' ';
        }
    }
    return nullptr;
}

const BlasApi* blas_api() {
    Global& g = global();
    std::call_once(g.once, [&g] {
        const std::vector<std::string> candidates = default_blas_candidates();
        g.api = load_blas(candidates, g.note);
    });
    return g.api.get();
}

std::string_view blas_note() {
    static_cast<void>(blas_api());
    return global().note;
}

}  // namespace ulie::gpu
