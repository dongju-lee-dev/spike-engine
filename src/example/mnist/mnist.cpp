/*
dataset source
https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz
https://storage.googleapis.com/cvdf-datasets/mnist/train-labels-idx1-ubyte.gz
https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte.gz
https://storage.googleapis.com/cvdf-datasets/mnist/t10k-labels-idx1-ubyte.gz
*/

#include <vector>

#include "snn/engine/engine.hpp"
#include "snn/engine/engine_monitor.hpp"
#include "snn/io/decoder/decoder_rate.hpp"
#include "snn/io/encoder/encoder_rate.hpp"
#include "snn/learning/learning.hpp"
#include "snn/learning/r_stdp.hpp"
#include "snn/network/network.hpp"
#include "snn/neuron/neuron_lif.hpp"
#include "snn/neuron/neuron_wta.hpp"
#include "snn/synapse/synapse_dense.hpp"
#include "snn/synapse/synapse_utils.hpp"

#include "example/mnist/mnist.hpp"

int main()
{
    auto loader_train = std::make_unique<MNISTLoader>("data/mnist/train-images-idx3-ubyte", "data/mnist/train-labels-idx1-ubyte");
    auto loader_test = std::make_unique<MNISTLoader>("data/mnist/t10k-images-idx3-ubyte", "data/mnist/t10k-labels-idx1-ubyte");

    auto encoder = std::make_unique<snn::RateEncoder<MNISTSample>>(50, 1.0f, 0.0f, 255.0f, 42);
    auto decoder = std::make_unique<snn::RateDecoder>();

    auto lif_cfg = snn::LIFConfig{
        .v_threshold = 1.0f,
        .v_reset = 0.0f,
        .decay = 1.0f,
    };

    auto network = std::make_unique<snn::Network>();

    auto nc_0 = std::make_unique<snn::NeuronContext>(std::make_unique<snn::LIFNeuron>(784, lif_cfg));
    auto nc_1 = std::make_unique<snn::NeuronContext>(std::make_unique<snn::LIFNeuron>(1000, lif_cfg));
    auto nc_2 = std::make_unique<snn::NeuronContext>(std::make_unique<snn::LIFNeuron>(500, lif_cfg));
    auto nc_3 = std::make_unique<snn::NeuronContext>(std::make_unique<snn::LIFNeuron>(10, lif_cfg));

    auto nid_0 = network->add_neuron(std::move(nc_0));
    auto nid_1 = network->add_neuron(std::move(nc_1));
    auto nid_2 = network->add_neuron(std::move(nc_2));
    auto nid_3 = network->add_neuron(std::move(nc_3));

    auto sc_0 = std::make_unique<snn::SynapseContext>(std::make_unique<snn::DenseSynapse>(784, 1000), nid_0, nid_1);
    auto sc_1 = std::make_unique<snn::SynapseContext>(std::make_unique<snn::DenseSynapse>(1000, 500), nid_1, nid_2);
    auto sc_2 = std::make_unique<snn::SynapseContext>(std::make_unique<snn::DenseSynapse>(500, 10), nid_2, nid_3);

    auto sid_0 = network->add_synapse(std::move(sc_0));
    auto sid_1 = network->add_synapse(std::move(sc_1));
    auto sid_2 = network->add_synapse(std::move(sc_2));

    auto lr = std::vector<std::unique_ptr<snn::LearningRule>>();

    auto rstdp_cfg = snn::R_STDPConfig{
        .tau_plus = 0.0f,
        .tau_minus = 0.0f,
        .tau_e = 0.0f,
        .eta = 0.0f,
        .w_min = 0.0f,
        .w_max = 1.0f,
    };

    auto rstdp_fn = [](const std::any &in, const std::any &out) -> float
    {
        const auto &sample = std::any_cast<const MNISTSample &>(in);
        const auto pred = std::any_cast<std::size_t>(out);
        return (pred == sample.label) ? 1.0f : -1.0f;
    };

    lr.push_back(std::make_unique<snn::R_STDP<snn::R_STDPWeight::Add, snn::R_STDPMode::Asymmetric, snn::DenseSynapse>>(network->get_neuron_context(nid_0), network->get_neuron_context(nid_1), network->get_synapse_context(sid_0), rstdp_fn, rstdp_cfg));
    lr.push_back(std::make_unique<snn::R_STDP<snn::R_STDPWeight::Add, snn::R_STDPMode::Asymmetric, snn::DenseSynapse>>(network->get_neuron_context(nid_1), network->get_neuron_context(nid_2), network->get_synapse_context(sid_1), rstdp_fn, rstdp_cfg));
    lr.push_back(std::make_unique<snn::R_STDP<snn::R_STDPWeight::Add, snn::R_STDPMode::Asymmetric, snn::DenseSynapse>>(network->get_neuron_context(nid_2), network->get_neuron_context(nid_3), network->get_synapse_context(sid_2), rstdp_fn, rstdp_cfg));

    auto monitor = snn::EngineMonitor();

    auto test_fn = [](const std::any &in, const std::any &out) -> float
    {
        const auto &sample = std::any_cast<const MNISTSample &>(in);
        const auto pred = std::any_cast<std::size_t>(out);
        return (pred == sample.label) ? 1.0f : 0.0f;
    };

    auto state_fn = [&monitor](const snn::EngineState state)
    {
        monitor.render(state);
    };

    auto engine_cfg = snn::EngineConfig{
        .epoch = 1,
        .max_tick = 150,
        .test_fn = test_fn,
        .state_fn = state_fn,
    };

    auto engine = snn::Engine(engine_cfg, std::move(loader_train), std::move(loader_test), std::move(encoder), std::move(decoder), std::move(network), std::move(lr));

    engine.train();
    engine.test();

    return 0;
}
