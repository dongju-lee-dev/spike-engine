#pragma once

#include <cstddef>
#include <memory>
#include <utility>

#include "snn/core/memory.hpp"

namespace snn
{
    class Synapse
    {
    public:
        virtual ~Synapse() = default;

        virtual void step(const BitBuffer &spike, F32Buffer &current) = 0;

        [[nodiscard]] virtual std::size_t pre_size() const noexcept = 0;
        [[nodiscard]] virtual std::size_t post_size() const noexcept = 0;

        [[nodiscard]] virtual F32Buffer &weights() noexcept = 0;
        [[nodiscard]] virtual const F32Buffer &weights() const noexcept = 0;
    };

    class SynapseContext
    {
    public:
        std::unique_ptr<Synapse> synapse;
        std::size_t pre_id;
        std::size_t post_id;

        explicit SynapseContext(std::unique_ptr<Synapse> syn, std::size_t pri, std::size_t poi)
            : synapse(std::move(syn)),
              pre_id(pri),
              post_id(poi)
        {
        }
    };
}