**_Overview and characteristics_**

Fermi Graphic Processing Units (GPUs) feature 3.0 billion transistors and a schematic is sketched in Fig. 1.

![Fig.*1. The Fermi architecture](https://github.com/OrangeOwlSolutions/General-CUDA-programming/blob/master/fermi_block_diagram.png)

Each Streaming Multiprocessor (SM) is composed by 32 CUDA cores (see Section 1.2). 
A GigaThread globlal scheduler distributes thread blocks to SM thread schedulers and manages the context switches between threads during execution (see Section 1.6). 
The host interface connects the GPU to the CPU via a PCI-Express v2 bus (peak transfer rate of 8GB/s).
