// SPDX-License-Identifier: Apache-2.0
// printable_test.cpp: text from a model file cannot reach a terminal or a log raw (RFC-0009).

#include "ulie/printable.h"

#include <string>

#include <gtest/gtest.h>

namespace {

using ulie::printable;

TEST(Printable, PlainAsciiStaysAsItIs) {
    EXPECT_EQ(printable("blk.0.attn_q.weight"), "blk.0.attn_q.weight");
    EXPECT_EQ(printable("a \"quoted\" ~ name"), "a \"quoted\" ~ name");
    EXPECT_EQ(printable(""), "");
}

TEST(Printable, ControlBytesAndNonAsciiAreEscaped) {
    EXPECT_EQ(printable("\x1b[2J"), "\\x1b[2J");  // clears a terminal when printed raw
    EXPECT_EQ(printable("a\nb\r\t"), "a\\x0ab\\x0d\\x09");
    EXPECT_EQ(printable(std::string("a\0b", 3)), "a\\x00b");
    EXPECT_EQ(printable("\x7f"), "\\x7f");
    EXPECT_EQ(printable("\u202e"), "\\xe2\\x80\\xae");  // right-to-left override
    EXPECT_EQ(printable("\xff"), "\\xff");              // not UTF-8
}

// Else "\x41" in the file and an escaped "A" would look the same.
TEST(Printable, ABackslashIsEscaped) {
    EXPECT_EQ(printable("\\x1b"), "\\\\x1b");
}

TEST(Printable, LongTextIsCut) {
    EXPECT_EQ(printable(std::string(100, 'a')), std::string(100, 'a'));
    EXPECT_EQ(printable(std::string(101, 'a')), std::string(100, 'a') + "...");
    EXPECT_EQ(printable("abcdef", 3), "abc...");
    // The cut counts bytes of the file, not characters of the output.
    EXPECT_EQ(printable(std::string(200, '\n'), 2), "\\x0a\\x0a...");
}

}  // namespace
