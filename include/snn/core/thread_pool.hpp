#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace snn
{
    struct ThreadPoolConfig
    {
        std::size_t num_threads = 0;
    };

    class ThreadPool
    {
    public:
        std::size_t threads_;

        explicit ThreadPool(ThreadPoolConfig cfg)
        {
            const std::size_t hw = std::thread::hardware_concurrency();
            
            threads_ = (cfg.num_threads == 0) ? hw : std::min(cfg.num_threads, hw);

            
        }
    };
}