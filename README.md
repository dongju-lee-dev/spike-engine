# 🧠 spike-engine 🎉 (ver 1.0)
- Development engine for spiking neural network AI models.
- It operates entirely using only the CPU.
- It is developed in the C++ language.

## 📖 Manual
- C++20 standard or later is required.
- LLVM Clang++ is required.

### include/snn/
- core : This is the most essential part of the engine.
- engine : Ensures that various components work together seamlessly.
- io : Loaders, encoders, and decoders have been implemented.
- learning : Learning rules have been implemented.
- network : The connection and execution of neurons and synapses have been implemented.
- neuron : Neurons are implemented.
- synapse : Synapses are implemented.

### src/
- This is the section for writing code.

### src/example
- There are examples of how to use the engine.
- cmake --build build --target mnist
- cmake --build buidl --target cartpole

## 🗺️ Roadmap

### Technical Upgrade
- Model load & Save

### Example Upgrade
- MNIST
- CartPole