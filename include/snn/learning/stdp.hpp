#pragma once

#include "snn/learning/learning.hpp"
#include "snn/neuron/neuron.hpp"
#include "snn/synapse/synapse.hpp"
#include "snn/synapse/synapse_utils.hpp"

namespace snn
{
    enum class STDPKernel
    {
        Pair,
        Triplet,
    };

    enum class STDPWeight
    {
        Add,
        Multiply,
    };

    enum class STDPMode
    {
        Asymmetric,
        Symmetric,
    };

    struct STDPConfig
    {
        float tau_plus = 0.0f;
        float tau_minus = 0.0f;
        float tau_t_plus = 0.0f;
        float tau_t_minus = 0.0f;
        float eta_plus = 0.0f;
        float eta_minus = 0.0f;

        float w_min = 0.0f;
        float w_max = 1.0f;
    };

    template <STDPKernel kernel, STDPWeight weight, STDPMode mode, typename SynapseT>
    class STDP : public LearningRule
    {
    public:
        STDPConfig cfg_;
        NeuronContext *nc0_;
        NeuronContext *nc1_;
        SynapseContext *sc0_;

        F32Buffer nc0_t_;
        F32Buffer nc1_t_;
        F32Buffer nc0_tt_;
        F32Buffer nc1_tt_;

        float a_plus_;
        float a_minus_;
        float at_plus_;
        float at_minus_;

        SynapseT *syn_;

        explicit STDP(NeuronContext &nc0, NeuronContext &nc1, SynapseContext &sc0, STDPConfig cfg = {})
            : cfg_(cfg),
              nc0_(&nc0),
              nc1_(&nc1),
              sc0_(&sc0),
              nc0_t_(nc0_->neuron->size(), 0.0f),
              nc1_t_(nc1_->neuron->size(), 0.0f),
              nc0_tt_(kernel == STDPKernel::Triplet ? nc0_->neuron->size() : 0, 0.0f),
              nc1_tt_(kernel == STDPKernel::Triplet ? nc1_->neuron->size() : 0, 0.0f),
              a_plus_(cfg_.tau_plus > 0.0f ? std::exp(-1.0f / cfg_.tau_plus) : 0.0f),
              a_minus_(cfg_.tau_minus > 0.0f ? std::exp(-1.0f / cfg_.tau_minus) : 0.0f),
              at_plus_(cfg_.tau_t_plus > 0.0f ? std::exp(-1.0f / cfg_.tau_t_plus) : 0.0f),
              at_minus_(cfg_.tau_t_minus > 0.0f ? std::exp(-1.0f / cfg_.tau_t_minus) : 0.0f),
              syn_(static_cast<SynapseT *>(sc0_->synapse.get()))
        {
        }

        void start(const std::any &)
        {
        }

        void step(const std::size_t)
        {
            const std::size_t n0 = nc0_t_.size();
            const std::size_t n1 = nc1_t_.size();

            float *SNN_RESTRICT t0 = SNN_ASSUME_ALIGNED(nc0_t_.data(), 64);
            float *SNN_RESTRICT t1 = SNN_ASSUME_ALIGNED(nc1_t_.data(), 64);

            for (std::size_t i = 0; i < n0; ++i)
            {
                t0[i] *= a_plus_;
            }
            for (std::size_t i = 0; i < n1; ++i)
            {
                t1[i] *= a_minus_;
            }

            if constexpr (kernel == STDPKernel::Triplet)
            {
                float *SNN_RESTRICT tt0 = SNN_ASSUME_ALIGNED(nc0_tt_.data(), 64);
                float *SNN_RESTRICT tt1 = SNN_ASSUME_ALIGNED(nc1_tt_.data(), 64);

                for (std::size_t i = 0; i < n0; ++i)
                {
                    tt0[i] *= at_minus_;
                }
                for (std::size_t i = 0; i < n1; ++i)
                {
                    tt1[i] *= at_plus_;
                }
            }

            F32Buffer &w = sc0_->synapse->weights();

            auto ltp = [&](std::size_t wid, float dw)
            {
                if constexpr (weight == STDPWeight::Add)
                {
                    w[wid] = std::min(cfg_.w_max, w[wid] + dw);
                }
                else
                {
                    w[wid] = std::min(cfg_.w_max, w[wid] * (1.0f + dw));
                }
            };

            auto ltd = [&](std::size_t wid, float dw)
            {
                if constexpr (weight == STDPWeight::Add)
                {
                    w[wid] = std::max(cfg_.w_min, w[wid] - dw);
                }
                else
                {
                    w[wid] = std::max(cfg_.w_min, w[wid] * (1.0f - dw));
                }
            };

            nc0_->spike.for_each_true([&](std::size_t pre)
                                      {
                    syn_->for_each_post(pre, [&](std::size_t post, std::size_t wid)
                    {
                        float tr = t1[post];
                        if constexpr (kernel == STDPKernel::Triplet)
                        {
                            tr *= nc0_tt_[pre];
                        }
    
                        if constexpr (mode == STDPMode::Asymmetric)
                        {
                            ltd(wid, cfg_.eta_minus * tr);
                        }
                        else
                        {
                            ltp(wid, cfg_.eta_plus * tr);
                        }
                    });
    
                    t0[pre] = 1.0f;
                    if constexpr (kernel == STDPKernel::Triplet)
                    {
                        nc0_tt_[pre] = 1.0f;
                    } });

            nc1_->spike.for_each_true([&](std::size_t post)
                                      {
                    syn_->for_each_pre(post, [&](std::size_t pre, std::size_t wid)
                    {
                        float tr = t0[pre];
                        if constexpr (kernel == STDPKernel::Triplet)
                        {
                            tr *= nc1_tt_[post];
                        }

                        ltp(wid, cfg_.eta_plus * tr);
                    });

                    t1[post] = 1.0f;
                    if constexpr (kernel == STDPKernel::Triplet)
                    {
                        nc1_tt_[post] = 1.0f;
                    } });
        }

        void end(const std::any &)
        {
        }

        void reset()
        {
            std::fill(nc0_t_.begin(), nc0_t_.end(), 0.0f);
            std::fill(nc1_t_.begin(), nc1_t_.end(), 0.0f);

            if constexpr (kernel == STDPKernel::Triplet)
            {
                std::fill(nc0_tt_.begin(), nc0_tt_.end(), 0.0f);
                std::fill(nc1_tt_.begin(), nc1_tt_.end(), 0.0f);
            }
        }
    };
}