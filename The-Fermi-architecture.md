# 1. Overview and characteristics 

Fermi Graphic Processing Units (GPUs) feature ```3.0``` billion transistors and a schematic is sketched in Fig. ```1```.

![Fig.*1. The Fermi architecture](https://github.com/OrangeOwlSolutions/General-CUDA-programming/blob/master/fermi_block_diagram.png)

Each Streaming Multiprocessor (SM) is composed by ```32``` CUDA cores (see Section ```2```). 
A GigaThread globlal scheduler distributes thread blocks to SM thread schedulers and manages the context switches between threads during execution (see Section ```6```). 
The host interface connects the GPU to the CPU via a PCI-Express v2 bus (peak transfer rate of ```8GB/s```).

_DRAM_: supported up to ```6GB``` of GDDR5 DRAM memory thanks to the ```64-bit``` addressing capability (see Memory Architecture section). 

_Clock frequency_: ```1.5GHz``` (not released by NVIDIA, but estimated by Insight 64).

_Peak performance_: the Tesla C2070 card has peak performance of ```1030Gflops``` in single precision and ```515Gflops``` in double precision arithmetics.

_Global memory clock_: ```2GHz```.

_DRAM bandwidth_: ```192GB/s```. 

# 2. Streaming Multiprocessor (SM)

Each SM (see Fig. ```2```) features ```32``` single-precision CUDA cores, ```16``` load/store units, four Special Function Units (SFUs), a ```64KB``` block of high speed on-chip memory (see L1+Shared Memory subsection) and an interface to the L2 cache (see L2 Cache subsection).

![Fig.*2. The Fermi SM](http://www.geeks3d.com/public/jegx/201001/fermi_gt100_sm.jpg)

## 2.A. Load/Store Units

Allow source and destination addresses to be calculated for ```16``` threads per clock. Load and store the data from/to cache or DRAM. Data can be converted from one format to another (for example, from integer to floating point or vice-versa) as it passes between DRAM and the core registers at the full rate. These formatting and converting features are examples of optimizations unique to GPUs. They are not worthwhile to be implemented in general-purpose CPUs, but for GPUs they will be used sufficiently often to justify their inclusion.

## 2.B. Special Functions Units (SFUs)

Execute transcendental instructions such as ```sin```, ```cosine```, reciprocal, and square root. The device intrinsics (e.g., ```__log2f()```, ```__sinf()```, ```__cosf()```) expose in hardware the instructions implemented by the SFU. The hardware implementation is based on quadratic interpolation in ROM tables using fixed-point arithmetic, as described in [5].

If ```-ffast-math``` is passed to ```nvcc```, it will automatically use the intrinsic versions of the transcendentals, they have to be called explicitly.

Four of these operations can be issued per cycle in each SM. The SFU pipeline is decoupled from the dispatch unit, allowing the dispatch unit to issue to other execution units while the SFU is occupied. It should be noticed that CUDA intrinsics rarely map to a single SFU instruction, but usually map to sequences of multiple SFU and non-SFU instructions. Different GPU have different throughputs for the various operations involved, so if one needs to know the throughput of a particular intrinsic on a particular GPU it would be best to simply measure it. The performance of single-precision intrinsics can also vary with compilation mode, in particular ```-ftz={true|false}```.

# 3. CUDA core

A CUDA core handles integer and floating point operations (see Fig. ```3```).

![Fig.*3. The Fermi core.](http://images.anandtech.com/doci/7793/cudacore.jpg)

## 3.A. Integer Arithmetic Logic Unit (ALU)

Supports full ```32-bit``` precision for all usual mathematical and logical instructions, including multiplication, consistent with standard programming language requirements. It is also optimized to efficiently support ```64-bit``` and extended precision operations. 

## 3.B. Floating Point Unit (FPU)

Implements the new IEEE 754-2008 floating-point standard, providing the fused multiply-add (FMA) instruction (see Fused Multiply-Add subsection) for both single and double precision arithmetics. Up to ```16``` double precision fused multiply-add operations can be performed per SM, per clock.

# 4. # 1. Overview and characteristics 

Fermi Graphic Processing Units (GPUs) feature ```3.0``` billion transistors and a schematic is sketched in Fig. ```1```.

![Fig.*1. The Fermi architecture](https://github.com/OrangeOwlSolutions/General-CUDA-programming/blob/master/fermi_block_diagram.png)

Each Streaming Multiprocessor (SM) is composed by ```32``` CUDA cores (see Section ```2```). 
A GigaThread globlal scheduler distributes thread blocks to SM thread schedulers and manages the context switches between threads during execution (see Section ```6```). 
The host interface connects the GPU to the CPU via a PCI-Express v2 bus (peak transfer rate of ```8GB/s```).

_DRAM_: supported up to ```6GB``` of GDDR5 DRAM memory thanks to the ```64-bit``` addressing capability (see Memory Architecture section). 

_Clock frequency_: ```1.5GHz``` (not released by NVIDIA, but estimated by Insight 64).

_Peak performance_: the Tesla C2070 card has peak performance of ```1030Gflops``` in single precision and ```515Gflops``` in double precision arithmetics.

_Global memory clock_: ```2GHz```.

_DRAM bandwidth_: ```192GB/s```. 

# 2. Streaming Multiprocessor (SM)

Each SM (see Fig. ```2```) features ```32``` single-precision CUDA cores, ```16``` load/store units, four Special Function Units (SFUs), a ```64KB``` block of high speed on-chip memory (see L1+Shared Memory subsection) and an interface to the L2 cache (see L2 Cache subsection).

![Fig.*2. The Fermi SM](http://www.geeks3d.com/public/jegx/201001/fermi_gt100_sm.jpg)

## 2.A. Load/Store Units

Allow source and destination addresses to be calculated for ```16``` threads per clock. Load and store the data from/to cache or DRAM. Data can be converted from one format to another (for example, from integer to floating point or vice-versa) as it passes between DRAM and the core registers at the full rate. These formatting and converting features are examples of optimizations unique to GPUs. They are not worthwhile to be implemented in general-purpose CPUs, but for GPUs they will be used sufficiently often to justify their inclusion.

## 2.B. Special Functions Units (SFUs)

Execute transcendental instructions such as ```sin```, ```cosine```, reciprocal, and square root. The device intrinsics (e.g., ```__log2f()```, ```__sinf()```, ```__cosf()```) expose in hardware the instructions implemented by the SFU. The hardware implementation is based on quadratic interpolation in ROM tables using fixed-point arithmetic, as described in [5].

If ```-ffast-math``` is passed to ```nvcc```, it will automatically use the intrinsic versions of the transcendentals, they have to be called explicitly.

Four of these operations can be issued per cycle in each SM. The SFU pipeline is decoupled from the dispatch unit, allowing the dispatch unit to issue to other execution units while the SFU is occupied. It should be noticed that CUDA intrinsics rarely map to a single SFU instruction, but usually map to sequences of multiple SFU and non-SFU instructions. Different GPU have different throughputs for the various operations involved, so if one needs to know the throughput of a particular intrinsic on a particular GPU it would be best to simply measure it. The performance of single-precision intrinsics can also vary with compilation mode, in particular ```-ftz={true|false}```.

# 3. CUDA core

A CUDA core handles integer and floating point operations (see Fig. ```3```).

![Fig.*3. The Fermi core.](http://images.anandtech.com/doci/7793/cudacore.jpg)

## 3.A. Integer Arithmetic Logic Unit (ALU)

Supports full ```32-bit``` precision for all usual mathematical and logical instructions, including multiplication, consistent with standard programming language requirements. It is also optimized to efficiently support ```64-bit``` and extended precision operations. 

## 3.B. Floating Point Unit (FPU)

Implements the new IEEE 754-2008 floating-point standard, providing the fused multiply-add (FMA) instruction (see Fused Multiply-Add subsection) for both single and double precision arithmetics. Up to ```16``` double precision fused multiply-add operations can be performed per SM, per clock.

# 4. Fused Multiply-Add

Fused Multiply-Add (FMA) perform Multiply-Add (MAD) operations (i.e., ```A*B+C```) with a single final rounding step, with no loss of precision in the addition, for both ```32-bit``` single-precision and ```64-bit``` double-precision floating point numbers. FMA improves the accuracy upon MAD (see Fig. ```4```) by retaining full precision in the intermediate stage (see Fig. ```5```). In Fermi, this intermediate result carries a full ```106-bit``` mantissa; in fact, ```161 bits``` of precision are maintained during the add operation to handle worst-case denormalized numbers before the final double-precision result is computed.
Prior GPUs accelerated these calculations with the MAD instruction (multiplication with truncation, followed by an addition with round-to-nearest even) that allowed both operations to be performed in a single clock. 
A FMA counts as two operations when estimating performance, resulting in a peak performance rate of ```1024``` operations per clock (```32 cores x 16 SM x 2 operations```).

![Fig.*4. Multiply-Add (MAD) instruction.](http://www.appuntidigitali.it/site/wp-content/uploads/madd.jpg)

![http://www.orangeowlsolutions.com/5d45f44/oos/wp-content/uploads/2013/03/Fig5.png](Fig.*5. Fused Multiply-Add (FMA) instruction.)