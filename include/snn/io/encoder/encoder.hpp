#pragma once

#include <algorithm>
#include <any>
#include <vector>

#include "snn/core/memory.hpp"

namespace snn
{
    class Encoder
    {
    public:
        virtual ~Encoder() = default;

        virtual std::vector<F32Buffer> encode(const std::any &raw_input) = 0;
    };

    inline float normalize_input(float val, float min_val, float max_val)
    {
        const float span = max_val - min_val;
        return std::clamp((val - min_val) / span, 0.0f, 1.0f);
    }

    template <typename T>
    concept HasData = requires(const T &t) {
        t.data;
    };
}
