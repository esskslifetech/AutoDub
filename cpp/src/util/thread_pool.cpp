#include "autodub/util/thread_pool.hpp"

#include <algorithm>

namespace autodub::util {

ThreadPool::ThreadPool(std::size_t num_threads) {
    if (num_threads == 0) {
        num_threads = std::max<std::size_t>(2, std::thread::hardware_concurrency());
    }
    queues_.reserve(num_threads);
    for (std::size_t i = 0; i < num_threads; ++i) {
        queues_.push_back(std::make_unique<WorkQueue>());
    }
    workers_.reserve(num_threads);
    for (std::size_t i = 0; i < num_threads; ++i) {
        workers_.emplace_back([this, i]() { worker_loop(i); });
    }
}

ThreadPool::~ThreadPool() {
    stop_.store(true);
    cv_.notify_all();
    for (auto& w : workers_) {
        if (w.joinable()) {
            w.join();
        }
    }
}

void ThreadPool::enqueue(std::function<void()> task) {
    const std::size_t idx = next_queue_.fetch_add(1) % queues_.size();
    {
        std::lock_guard<std::mutex> lock(queues_[idx]->mtx);
        queues_[idx]->tasks.push_back(std::move(task));
    }
    active_tasks_.fetch_add(1);
    cv_.notify_one();
}

bool ThreadPool::try_pop_local(std::size_t worker_idx, std::function<void()>& task) {
    auto& q = queues_[worker_idx];
    std::lock_guard<std::mutex> lock(q->mtx);
    if (q->tasks.empty()) return false;
    task = std::move(q->tasks.front());
    q->tasks.pop_front();
    return true;
}

bool ThreadPool::try_steal(std::size_t worker_idx, std::function<void()>& task) {
    const std::size_t n = queues_.size();
    for (std::size_t offset = 1; offset < n; ++offset) {
        const std::size_t victim = (worker_idx + offset) % n;
        auto& q = queues_[victim];
        if (q->mtx.try_lock()) {
            std::lock_guard<std::mutex> lock(q->mtx, std::adopt_lock);
            if (!q->tasks.empty()) {
                task = std::move(q->tasks.back());
                q->tasks.pop_back();
                stolen_count_.fetch_add(1);
                return true;
            }
        }
    }
    return false;
}

void ThreadPool::worker_loop(std::size_t worker_idx) {
    while (!stop_.load()) {
        std::function<void()> task;
        if (try_pop_local(worker_idx, task) || try_steal(worker_idx, task)) {
            task();
            active_tasks_.fetch_sub(1);
        } else {
            std::unique_lock<std::mutex> lock(cv_mtx_);
            cv_.wait_for(lock, std::chrono::milliseconds(2), [this]() {
                return stop_.load() || active_tasks_.load() > 0;
            });
        }
    }
}

void ThreadPool::parallel_for(std::size_t count, const std::function<void(std::size_t)>& fn) {
    if (count == 0) return;
    std::vector<std::future<void>> futures;
    futures.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        futures.push_back(submit([&fn, i]() { fn(i); }));
    }
    for (auto& f : futures) {
        f.get();
    }
}

}  // namespace autodub::util
