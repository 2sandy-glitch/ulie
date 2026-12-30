// SPDX-License-Identifier: Apache-2.0
// usable_memory_test.cpp: the memory limit of a control group, read from made-up files in the
// layouts of version 2, version 1 and a container.

#include "backends/cpu/usable_memory.h"

#include <cstdint>
#include <filesystem>
#include <string>

#include <gtest/gtest.h>

#include "backends/cpu/cpu_device.h"
#include "loader_test_util.h"

namespace {

using ulie::cpu::CgroupMemory;
using ulie::cpu::read_cgroup_memory;
using ulie::cpu::usable_memory;
using ulie::cpu::UsableMemory;
using ulie::loader::testing::write_text;

class CgroupFiles : public ::testing::Test {
protected:
    // The files of one group of version 2.
    void group(const std::string& path, const std::string& max, uint64_t current, uint64_t cache) {
        const std::filesystem::path g = dir / "fs" / path;
        std::filesystem::create_directories(g);
        write_text(g / "memory.max", max + "\n");
        write_text(g / "memory.current", std::to_string(current) + "\n");
        write_text(g / "memory.stat", "anon 77\nfile 5000\ninactive_file " + std::to_string(cache) +
                                          "\nactive_file 100\nslab 9\n");
    }

    std::optional<CgroupMemory> read(const std::string& self) {
        write_text(dir / "self", self);
        return read_cgroup_memory(dir / "self", dir / "fs");
    }

    ulie::loader::testing::TempDir dir;  // NOLINT(*-non-private-member-*): test fixture
};

// The page cache (inactive_file + active_file) is given back when the group runs short.
TEST_F(CgroupFiles, FreeIsTheLimitWithoutWhatIsUsedForGood) {
    group("a", "3000", 2500, 300);
    const auto m = read("0::/a\n");
    ASSERT_TRUE(m.has_value());
    EXPECT_EQ(m->limit, 3000U);
    EXPECT_EQ(m->free, 3000U - 2500U + 400U);
}

TEST_F(CgroupFiles, TheGroupWithTheLeastFreeMemoryCounts) {
    group("a", "9000", 8900, 0);
    group("a/b", "4000", 1000, 0);
    group("a/b/c", "max", 1000, 0);
    const auto m = read("0::/a/b/c\n");
    ASSERT_TRUE(m.has_value());
    EXPECT_EQ(m->limit, 9000U);
    EXPECT_EQ(m->free, 200U);
}

// Without a namespace of its own, a container sees its path on the host but only its own files.
TEST_F(CgroupFiles, AContainerFindsItsLimitAtTheTop) {
    group(".", "5000", 1000, 0);
    const auto m = read("0::/system.slice/some-container.scope\n");
    ASSERT_TRUE(m.has_value());
    EXPECT_EQ(m->limit, 5000U);
    EXPECT_EQ(m->free, 4100U);
}

TEST_F(CgroupFiles, Version1) {
    const std::filesystem::path g = dir / "fs" / "memory" / "docker" / "x";
    std::filesystem::create_directories(g);
    write_text(g / "memory.limit_in_bytes", "3000\n");
    write_text(g / "memory.usage_in_bytes", "2000\n");
    write_text(g / "memory.stat",
               "inactive_file 1\nactive_file 1\ntotal_inactive_file 30\n"
               "total_active_file 20\n");
    const auto m = read("12:cpu,cpuacct:/docker/x\n5:memory:/docker/x\n1:name=systemd:/docker/x\n");
    ASSERT_TRUE(m.has_value());
    EXPECT_EQ(m->limit, 3000U);
    EXPECT_EQ(m->free, 1050U);
}

TEST_F(CgroupFiles, NoLimitAndUnreadableFilesGiveNothing) {
    EXPECT_FALSE(read("0::/gone (deleted)\n").has_value());
    EXPECT_FALSE(read("").has_value());
    EXPECT_FALSE(read("nonsense").has_value());
    EXPECT_FALSE(read_cgroup_memory(dir / "no-such-file", dir / "fs").has_value());
    group("a", "max", 1000, 0);
    EXPECT_FALSE(read("0::/a\n").has_value());
    group("a", "-5", 1000, 0);
    EXPECT_FALSE(read("0::/a\n").has_value());
    group("a", "3000", 1000, 0);
    std::filesystem::remove(dir / "fs" / "a" / "memory.current");
    EXPECT_FALSE(read("0::/a\n").has_value());
}

TEST_F(CgroupFiles, OverTheLimitNothingIsFree) {
    group("a", "3000", 3500, 0);
    const auto m = read("0::/../../a\n");  // the kernel writes ".." for a group outside the view
    ASSERT_TRUE(m.has_value());
    EXPECT_EQ(m->free, 0U);
}

TEST(UsableMemory, IsTheSmallerOfTheMachineAndItsGroup) {
    const ulie::cpu::HostMemory machine{.total = 8000, .available = 5000};
    const UsableMemory alone = usable_memory(machine, std::nullopt);
    EXPECT_EQ(alone.total, 8000U);
    EXPECT_EQ(alone.available, 5000U);
    EXPECT_FALSE(alone.in_cgroup);

    const UsableMemory tight = usable_memory(machine, CgroupMemory{.limit = 4000, .free = 1000});
    EXPECT_EQ(tight.total, 4000U);
    EXPECT_EQ(tight.available, 1000U);
    EXPECT_TRUE(tight.in_cgroup);

    // A limit above what the machine has left does not matter now.
    const UsableMemory wide = usable_memory(machine, CgroupMemory{.limit = 7000, .free = 6500});
    EXPECT_EQ(wide.total, 8000U);
    EXPECT_EQ(wide.available, 5000U);
    EXPECT_FALSE(wide.in_cgroup);
}

// 0 means that the OS does not tell. A full group is known to be full.
TEST(UsableMemory, UnknownIsNotTheSameAsNothing) {
    EXPECT_EQ(usable_memory({.total = 8000, .available = 0}, std::nullopt).available, 0U);
    const UsableMemory full =
        usable_memory({.total = 8000, .available = 5000}, CgroupMemory{.limit = 4000, .free = 0});
    EXPECT_EQ(full.available, 1U);
    EXPECT_TRUE(full.in_cgroup);
}

TEST(UsableMemory, OfThisProcess) {
    const UsableMemory m = ulie::cpu::read_usable_memory();
#if defined(__linux__) || defined(_WIN32)
    EXPECT_GT(m.available, 0U);
#endif
    EXPECT_LE(m.available, m.total);
}

}  // namespace
