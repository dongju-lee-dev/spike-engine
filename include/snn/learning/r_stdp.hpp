#pragma once

#include <any>
#include <functional>

#include "snn/core/compiler.hpp"
#include "snn/learning/learning.hpp"
#include "snn/neuron/neuron.hpp"
#include "snn/synapse/synapse.hpp"
#include "snn/synapse/synapse_utils.hpp"

namespace snn
{
    enum class R_STDPWeight
    {
        Add,
        Multiply,
    };

    enum class R_STDPMode
    {
        Asymmetric,
        Symmetric,
    };
    
    struct R_STDPConfig
    {
        float tau_plus = 0.0f;
        float tau_minus = 0.0f;
        float tau_e = 0.0f;
        float eta = 0.0f;

        float w_min = 0.0f;
        float w_max = 1.0f;
    };

    template <R_STDPWeight weight, R_STDPMode mode, typename SynapseT>
    class R_STDP : public LearningRule
    {
    public:
        using RewardFn = std::function<float(const std::any &, const std::any &)>;

        R_STDPConfig cfg_;
        NeuronContext *nc0_;
        NeuronContext *nc1_;
        SynapseContext *sc0_;
        RewardFn reward_fn_;
        const std::any *input_ = nullptr;

        F32Buffer nc0_t_;
        F32Buffer nc1_t_;
        F32Buffer sc0_e_;

        float a_plus_;
        float a_minus_;
        float a_e_;

        SynapseT *syn_;

        explicit R_STDP(
            NeuronContext &nc0, NeuronContext &nc1, SynapseContext &sc0, RewardFn reward_fn, R_STDPConfig cfg = {})
            : cfg_(cfg),
              nc0_(&nc0),
              nc1_(&nc1),
              sc0_(&sc0),
              reward_fn_(std::move(reward_fn)),
              nc0_t_(nc0_->neuron->size(), 0.0f),
              nc1_t_(nc1_->neuron->size(), 0.0f),
              sc0_e_(sc0_->synapse->weights().size(), 0.0f),
              a_plus_(cfg_.tau_plus > 0.0f ? std::exp(-1.0f / cfg_.tau_plus) : 0.0f),
              a_minus_(cfg_.tau_minus > 0.0f ? std::exp(-1.0f / cfg_.tau_minus) : 0.0f),
              a_e_(cfg_.tau_e > 0.0f ? std::exp(-1.0f / cfg_.tau_e) : 0.0f),
              syn_(static_cast<SynapseT *>(sc0_->synapse.get()))
        {
        }

        void start(const std::any &input) override
        {
            input_ = &input;
        }

        void step(const std::size_t) override
        {
            const std::size_t n0 = nc0_t_.size();
            const std::size_t n1 = nc1_t_.size();
            const std::size_t ne = sc0_e_.size();

            float *SNN_RESTRICT t0 = SNN_ASSUME_ALIGNED(nc0_t_.data(), 64);
            float *SNN_RESTRICT t1 = SNN_ASSUME_ALIGNED(nc1_t_.data(), 64);
            float *SNN_RESTRICT e = SNN_ASSUME_ALIGNED(sc0_e_.data(), 64);

            for (std::size_t i = 0; i < n0; ++i)
            {
                t0[i] *= a_plus_;
            }
            for (std::size_t i = 0; i < n1; ++i)
            {
                t1[i] *= a_minus_;
            }
            for (std::size_t i = 0; i < ne; ++i)
            {
                e[i] *= a_e_;
            }

            nc0_->spike.for_each_true([&](std::size_t pre)
                                      {
                    syn_->for_each_post(pre, [&](std::size_t post, std::size_t wid)
                    {
                        if constexpr (mode == R_STDPMode::Asymmetric)
                        {
                            e[wid] -= t1[post];
                        }
                        else
                        {
                            e[wid] += t1[post];
                        }
                    });
    
                    t0[pre] = 1.0f; });

            nc1_->spike.for_each_true([&](std::size_t post)
                                      {
                    syn_->for_each_pre(post, [&](std::size_t pre, std::size_t wid)
                    {
                        e[wid] += t0[pre];
                    });
    
                    t1[post] = 1.0f; });
        }

        void end(const std::any &output) override
        {
            const float r = reward_fn_(*input_, output);
            const float scale = cfg_.eta * r;
            const std::size_t nw = sc0_e_.size();

            F32Buffer &w_buf = sc0_->synapse->weights();
            float *SNN_RESTRICT w = SNN_ASSUME_ALIGNED(w_buf.data(), 64);
            const float *SNN_RESTRICT e = SNN_ASSUME_ALIGNED(sc0_e_.data(), 64);

            for (std::size_t i = 0; i < nw; ++i)
            {
                if constexpr (weight == R_STDPWeight::Add)
                {
                    w[i] = std::clamp(w[i] + scale * e[i], cfg_.w_min, cfg_.w_max);
                }
                else
                {
                    w[i] = std::clamp(w[i] * (1.0f + scale * e[i]), cfg_.w_min, cfg_.w_max);
                }
            }
        }

        void reset() override
        {
            std::fill(nc0_t_.begin(), nc0_t_.end(), 0.0f);
            std::fill(nc1_t_.begin(), nc1_t_.end(), 0.0f);
            std::fill(sc0_e_.begin(), sc0_e_.end(), 0.0f);
        }
    };
}