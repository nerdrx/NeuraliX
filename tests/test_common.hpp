#pragma once

// Test assertion macro that is NOT disabled by NDEBUG (unlike cassert).
// Unit tests must actually assert even in Release builds.
#include <cstdlib>
#include <iostream>

#define CHECK(cond) \
    do { \
        if (!(cond)) { \
            std::cerr << "CHECK failed: " #cond \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
            std::abort(); \
        } \
    } while (0)
