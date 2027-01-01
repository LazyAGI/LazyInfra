#pragma once

#include "common/budget.hpp"

#include <cerrno>
#include <cstdio>
#include <exception>
#include <functional>
#include <pthread.h>

namespace costmodel {

// Formatting a system_error may itself need the last few bytes of the budget.
// Keep a system failure distinct from a retryable stack reservation failure.
class ThreadError : public std::exception {
    char message[96];

  public:
    ThreadError(const char* operation, int error) noexcept {
        std::snprintf(message, sizeof(message), "%s failed with error %d", operation, error);
    }
    const char* what() const noexcept override { return message; }
};

// On macOS std::thread allocates its TLS record in the extension, but libc++
// deletes it outside the extension's allocation hooks. Keep the task, exception
// and stack charge under one owner until pthread_join completes.
class WorkerThread {
    struct State {
        pthread_t thread;
        std::function<void()> task;
        std::exception_ptr failure;
        Lease stack;
        HostProgress progress = host_progress;
    };
    std::unique_ptr<State> state;

    static void* run(void* opaque) noexcept {
        auto& job = *static_cast<State*>(opaque);
        host_progress = job.progress;
        try {
            job.task();
        } catch (...) {
            job.failure = std::current_exception();
        }
        return nullptr;
    }

    void join() noexcept {
        if (pthread_join(state->thread, nullptr)) std::terminate();
    }

    struct Attributes {
        pthread_attr_t attr;
        Attributes() {
            if (int error = pthread_attr_init(&attr)) throw ThreadError("pthread_attr_init", error);
        }
        ~Attributes() { pthread_attr_destroy(&attr); }
        Bytes bytes() const {
            size_t stack, guard;
            if (int error = pthread_attr_getstacksize(&attr, &stack))
                throw ThreadError("pthread_attr_getstacksize", error);
            if (int error = pthread_attr_getguardsize(&attr, &guard))
                throw ThreadError("pthread_attr_getguardsize", error);
            if (!stack || stack > std::numeric_limits<Bytes>::max() - guard)
                throw ThreadError("pthread stack size", EINVAL);
            return stack + guard;
        }
    };

  public:
    static Bytes stack_bytes() { return Attributes().bytes(); }

    // The task enters its own BudgetScope with the caller's ledger and account.
    explicit WorkerThread(std::function<void()> task) : state(std::make_unique<State>()) {
        state->task = std::move(task);
        Attributes attributes;
        auto bytes = attributes.bytes();
        state->stack = commit(reserve(bytes), bytes);
        if (int error = pthread_create(&state->thread, &attributes.attr, run, state.get()))
            throw ThreadError("pthread_create", error);
    }
    WorkerThread(WorkerThread&&) noexcept = default;
    ~WorkerThread() {
        if (state) join();
    }

    void get() {
        join();
        auto job = std::move(state);
        if (job->failure) std::rethrow_exception(job->failure);
    }
};

} // namespace costmodel
