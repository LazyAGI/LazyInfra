#pragma once

#include "common/budget.hpp"

#include <exception>
#include <functional>
#include <pthread.h>

namespace costmodel {

// On macOS std::thread allocates its TLS record in the extension, but libc++
// deletes it outside the extension's allocation hooks. Keep the task, exception
// and stack charge under one owner until pthread_join completes.
class WorkerThread {
    struct State {
        pthread_t thread;
        std::function<void()> task;
        std::exception_ptr failure;
        Lease stack;
    };
    std::unique_ptr<State> state;

    static void* run(void* opaque) noexcept {
        auto& job = *static_cast<State*>(opaque);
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

  public:
    // The task enters its own BudgetScope with the caller's ledger and account.
    explicit WorkerThread(std::function<void()> task) : state(std::make_unique<State>()) {
        state->task = std::move(task);
        pthread_attr_t attr;
        if (pthread_attr_init(&attr)) throw HostLimit();
        std::unique_ptr<pthread_attr_t, decltype(&pthread_attr_destroy)> cleanup(&attr, pthread_attr_destroy);
        size_t stack, guard;
        if (pthread_attr_getstacksize(&attr, &stack) || !stack || pthread_attr_getguardsize(&attr, &guard))
            throw HostLimit();
        auto bytes = host_bytes(1, stack, guard);
        state->stack = commit(reserve(bytes), bytes);
        if (pthread_create(&state->thread, &attr, run, state.get())) throw HostLimit();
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
