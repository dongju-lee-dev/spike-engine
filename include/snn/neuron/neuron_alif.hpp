#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include "snn/core/memory.hpp"
#include "snn/neuron/neuron.hpp"

namespace snn
{
    struct ALIFConfig
    {
        float v_threshold = 1.0f;
        float v_reset = 0.0f;
        float decay = 0.9f;
        float adapt_decay = 0.95f;
        float adapt_beta = 0.5f;
    };

    class ALIFNeuron : public Neuron
    {
    public:
        ALIFConfig cfg_;
        F32Buffer v_;
        F32Buffer a_;

        explicit ALIFNeuron(std::size_t size, ALIFConfig cfg = {})
            : cfg_(cfg),
              v_(size, cfg.v_reset),
              a_(size, 0.0f)
        {
        }

    private:
        [[nodiscard]] inline std::uint64_t step_tile(
            const std::size_t base_idx,
            const std::size_t count,
            const float *SNN_RESTRICT cur_ptr,
            float *SNN_RESTRICT v_ptr,
            float *SNN_RESTRICT a_ptr) const noexcept
        {
            std::uint64_t spike_word = 0ULL;
            const float v_th = cfg_.v_threshold;
            const float v_reset = cfg_.v_reset;
            const float decay = cfg_.decay;
            const float adapt_decay = cfg_.adapt_decay;
            const float adapt_beta = cfg_.adapt_beta;

#pragma omp simd aligned(v_ptr, a_ptr, cur_ptr : 64) reduction(| : spike_word)
            for (std::size_t b = 0; b < count; ++b)
            {
                const std::size_t idx = base_idx + b;
                const float v = decay * v_ptr[idx] + cur_ptr[idx];
                const float a = a_ptr[idx];
                const float th = v_th + adapt_beta * a;
                const bool f = (v >= th);

                spike_word |= (static_cast<std::uint64_t>(f) << b);
                v_ptr[idx] = f ? v_reset : v;
                a_ptr[idx] = adapt_decay * a + static_cast<float>(f);
            }

            return spike_word;
        }

    public:
        void step(const F32Buffer &current, BitBuffer &spike) override
        {
            float *SNN_RESTRICT v_ptr = SNN_ASSUME_ALIGNED(v_.data(), 64);
            float *SNN_RESTRICT a_ptr = SNN_ASSUME_ALIGNED(a_.data(), 64);
            const float *SNN_RESTRICT cur_ptr = SNN_ASSUME_ALIGNED(current.data(), 64);

            const std::size_t len = v_.size();
            const std::size_t full_word = len / 64;
            const std::size_t remainder = len % 64;

            for (std::size_t w = 0; w < full_word; ++w)
            {
                spike.set_word(w, step_tile(w * 64, 64, cur_ptr, v_ptr, a_ptr));
            }

            if (remainder > 0)
            {
                spike.set_word(full_word, step_tile(full_word * 64, remainder, cur_ptr, v_ptr, a_ptr));
            }
        }

        void reset() override
        {
            std::fill(v_.begin(), v_.end(), cfg_.v_reset);
            std::fill(a_.begin(), a_.end(), 0.0f);
        }

        [[nodiscard]] std::size_t size() const noexcept override
        {
            return v_.size();
        }
    };
}
