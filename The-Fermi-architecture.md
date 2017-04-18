**_1.1 Overview and characteristics_**

Fermi Graphic Processing Units (GPUs) feature 3.0 billion transistors and a schematic is sketched in Fig. 1.

![Fig.*1. The Fermi architecture](https://github.com/OrangeOwlSolutions/General-CUDA-programming/blob/master/fermi_block_diagram.png)

Each Streaming Multiprocessor (SM) is composed by 32 CUDA cores (see Section 1.2). 
A GigaThread globlal scheduler distributes thread blocks to SM thread schedulers and manages the context switches between threads during execution (see Section 1.6). 
The host interface connects the GPU to the CPU via a PCI-Express v2 bus (peak transfer rate of 8GB/s).

_DRAM_: supported up to 6GB of GDDR5 DRAM memory thanks to the 64-bit addressing capability (see Memory Architecture section). 

_Clock frequency_: 1.5GHz (not released by NVIDIA, but estimated by Insight 64).

_Peak performance_: the Tesla C2070 card has peak performance of 1030Gflops in single precision and 515Gflops in double precision arithmetics.

_Global memory clock_: 2GHz.

_DRAM bandwidth_: 192GB/s. 

**_1.2. Streaming Multiprocessor (SM)_**

Each SM (see Fig. 2) features 32 single-precision CUDA cores, 16 load/store units, four Special Function Units (SFUs), a 64KB block of high speed on-chip memory (see L1+Shared Memory subsection) and an interface to the L2 cache (see L2 Cache subsection).

![](https://www.google.it/search?q=fermi+streaming+multiprocessor+immagini&rlz=1C1AVNE_enIT696IT707&tbm=isch&imgil=yy_PFi3-sOCYJM%253A%253BPMWHxDss_jl_FM%253Bhttp%25253A%25252F%25252Fwww.geeks3d.com%25252F20100318%25252Ftips-what-is-a-texture-processor-cluster-or-tpc%25252F&source=iu&pf=m&fir=yy_PFi3-sOCYJM%253A%252CPMWHxDss_jl_FM%252C_&usg=__D3mfzbilHDZC-QztFjTjhCIBVTs%3D)