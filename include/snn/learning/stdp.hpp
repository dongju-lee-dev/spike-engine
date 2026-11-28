#pragma once

#include <algorithm>

#include "snn/learning/learning.hpp"
#include "snn/neuron/neuron.hpp"
#include "snn/synapse/synapse.hpp"
#include "snn/synapse/synapse_utils.hpp"

namespace snn
{
    class STDP : LearningRule
    {

        
        void start(const std::any &)
        {
        }

        void step(const std::size_t tick)
        {
        }

        void end(const std::any &)
        {
        }

        void reset()
        {
        }
    };
}