#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace autodub::util {

class ThreadPool {
public:
    explicit ThreadPool(std::size_t num_threads = 0);
    ~ThreadPool();

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    template <typename F, typename... Args>
    auto submit(F&& f, Args&&... args)
        -> std::future<std::invoke_result_t<F, Args...>> {
        using return_type = std::invoke_result_t<F, Args...>;
        auto task = std::make_shared<std::packaged_task<return_type()>>(
            std::bind(std::forward<F>(f), std::forward<Args>(args)...));
        std::future<return_type> res = task->get_future();
        enqueue([task]() { (*task)(); });
        return res;
    }

    void parallel_for(std::size_t count, const std::function<void(std::size_t)>& fn);

    std::size_t size() const noexcept { return workers_.size(); }
    std::size_t stolen_tasks() const noexcept { return stolen_count_.load(); }

private:
    struct WorkQueue {
        std::mutex mtx;
        std::deque<std::function<void()>> tasks;
    };

    void enqueue(std::function<void()> task);
    void worker_loop(std::size_t worker_idx);
    bool try_pop_local(std::size_t worker_idx, std::function<void()>& task);
    bool try_steal(std::size_t worker_idx, std::function<void()>& task);

    std::vector<std::unique_ptr<WorkQueue>> queues_;
    std::vector<std::thread> workers_;
    std::mutex cv_mtx_;
    std::condition_variable cv_;
    std::atomic<bool> stop_{false};
    std::atomic<std::size_t> next_queue_{0};
    std::atomic<std::size_t> active_tasks_{0};
    std::atomic<std::size_t> stolen_count_{0};
};

}  // namespace autodub::util
