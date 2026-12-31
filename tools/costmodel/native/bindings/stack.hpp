#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__APPLE__) || defined(__linux__)
#include <pthread.h>
#elif defined(_WIN32)
#include <windows.h>
#endif

namespace costmodel::binding {

// The supported native targets grow their stacks towards lower addresses.
// Python applies an additional guard and deducts this call's nested work.
inline std::uintptr_t stack_available() {
    std::uintptr_t marker = 0;
    auto current = reinterpret_cast<std::uintptr_t>(&marker);
    std::uintptr_t lower = 0;
#if defined(__APPLE__)
    auto thread = pthread_self();
    lower = reinterpret_cast<std::uintptr_t>(pthread_get_stackaddr_np(thread)) -
            pthread_get_stacksize_np(thread);
#elif defined(__linux__)
    pthread_attr_t attr;
    if (pthread_getattr_np(pthread_self(), &attr)) return 0;
    void* address = nullptr;
    std::size_t size = 0;
    std::size_t guard = 0;
    if (!pthread_attr_getstack(&attr, &address, &size) && !pthread_attr_getguardsize(&attr, &guard))
        lower = reinterpret_cast<std::uintptr_t>(address) + guard;
    pthread_attr_destroy(&attr);
#elif defined(_WIN32)
    ULONG_PTR upper;
    GetCurrentThreadStackLimits(&lower, &upper);
#endif
    return lower && current > lower ? current - lower : 0;
}

} // namespace costmodel::binding
