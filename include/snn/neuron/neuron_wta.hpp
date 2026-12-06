#pragma once

#include <algorithm>
#include <bit>
#include <concepts>
#include <cstddef>
#include <utility>

#include "snn/core/memory.hpp"
#include "snn/neuron/neuron.hpp"

namespace snn
{
    struct WTAConfig
    {
        float inhibition = 0.5f;
        std::size_t radius = 0;
    };

    template <typename T>
        requires std::derived_from<T, Neuron>
    class WTANeuron : public T
    {
    public:
        WTAConfig cfg_;

        template <typename... Args>
        explicit WTANeuron(WTAConfig wta_cfg, Args &&...args)
            : T(std::forward<Args>(args)...),
              cfg_(wta_cfg)
        {
        }

        void step(const F32Buffer &current, BitBuffer &spike) override
        {
            T::step(current, spike);

            const float inh = cfg_.inhibition;

            float *SNN_RESTRICT v_ptr = SNN_ASSUME_ALIGNED(this->v_.data(), 64);
            const std::size_t len = this->v_.size();

            if (cfg_.radius == 0)
            {
                std::size_t total_spikes = 0;
                for (std::size_t w = 0; w < spike.size_word(); ++w)
                {
                    total_spikes += static_cast<std::size_t>(std::popcount(spike.get_word(w)));
                }

                if (total_spikes == 0)
                {
                    return;
                }

                const float total_inh = static_cast<float>(total_spikes) * inh;

#pragma omp simd aligned(v_ptr : 64)
                for (std::size_t i = 0; i < len; ++i)
                {
                    v_ptr[i] -= total_inh;
                }

                spike.for_each_true([&](std::size_t idx)
                {
                    v_ptr[idx] += inh;
                });
            }
            else
            {
                const std::size_t r = cfg_.radius;
                spike.for_each_true([&](std::size_t idx)
                {
                    const std::size_t begin = (idx > r) ? (idx - r) : 0;
                    const std::size_t end = std::min(len, idx + r + 1);

                    for (std::size_t j = begin; j < idx; ++j)
                    {
                        v_ptr[j] -= inh;
                    }
                    for (std::size_t j = idx + 1; j < end; ++j)
                    {
                        v_ptr[j] -= inh;
                    }
                });
            }
        }
    };
}
