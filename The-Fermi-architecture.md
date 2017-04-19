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

# 4. Fused Multiply-Add

Fused Multiply-Add (FMA) perform Multiply-Add (MAD) operations (i.e., ```A*B+C```) with a single final rounding step, with no loss of precision in the addition, for both ```32-bit``` single-precision and ```64-bit``` double-precision floating point numbers. FMA improves the accuracy upon MAD (see Fig. ```4```) by retaining full precision in the intermediate stage (see Fig. ```5```). In Fermi, this intermediate result carries a full ```106-bit``` mantissa; in fact, ```161 bits``` of precision are maintained during the add operation to handle worst-case denormalized numbers before the final double-precision result is computed.
Prior GPUs accelerated these calculations with the MAD instruction (multiplication with truncation, followed by an addition with round-to-nearest even) that allowed both operations to be performed in a single clock. 
A FMA counts as two operations when estimating performance, resulting in a peak performance rate of ```1024``` operations per clock (```32 cores x 16 SM x 2 operations```).

![Fig.*4. Multiply-Add (MAD) instruction.](http://www.orangeowlsolutions.com/5d45f44/oos/wp-content/uploads/2013/03/Fig4.png)

![Fig.*5. Fused Multiply-Add (FMA) instruction.](http://www.orangeowlsolutions.com/5d45f44/oos/wp-content/uploads/2013/03/Fig5.png)

# 5. Rounding and subnormal numbers

Subnormal numbers are small numbers that lie between zero and the smallest normalized number of a given floating point number system.
In the Fermi architecture, single precision floating point instructions support subnormal numbers by default in hardware, allowing values to gradually underflow to zero with no performance penalty, as well as all four ```IEEE 754-2008``` rounding modes (nearest, zero, positive infinity, and negative infinity). 

This is a relevant point since prior generation GPUs flushed subnormal operands and results to zero, incurring in losses of accuracy and CPUs typically perform subnormal calculations in exception-handling software, taking thousands of cycles. 

# 6. Warp scheduling 

The Fermi architecture uses a two-level, distributed thread scheduler. 

The GigaThread engine schedules thread blocks to various SMs, while at the SM level, each warp scheduler distributes warps of 32 threads to its execution units.

Each SM can issue instructions consuming any two of the four green execution columns shown in the schematic Fig. ```6```. For example, the SM can mix ```16``` operations from the ```16``` first column cores with ```16``` operations from the ```16``` second column cores, or ```16``` operations from the load/store units with four from SFUs, or any other combinations the program specifies. 

Note that ```64-bit``` floating point operations consume both the first two execution columns. This implies that an SM can issue up to ```32``` single-precision (```32-bit```) floating point operations or 16 double-precision (```64-bit```) floating point operations at a time. 

![Fig. 6. Relevant to warp scheduling.](https://upload.wikimedia.org/wikipedia/commons/1/1d/Fermi.svg)

## 6.A Dual Warp Scheduler

Threads are scheduled in groups of ```32``` threads called warps. Each SM features two warp schedulers (Fig. ```7```) and two instruction dispatch units, allowing two warps to be issued and executed concurrently. The dual warp scheduler selects two warps, and issues one instruction from each warp to a group of ```16``` cores, ```16``` load/store units, or ```4``` SFUs.

Most instructions can be dual issued; two integer instructions, two floating instructions, or a mix of integer, floating point, load, store, and SFU instructions can be issued concurrently.

Double precision instructions do not support dual dispatch with any other operation.

![Fig.*7. Illustrating the dual warp scheduler](https://www.dropbox.com/s/d7914b8jv3twvp8/Warp_scheduling_v1.png?dl=0)

In each cycle, a total of ```32``` instructions can be dispatched from one or two warps to these blocks. It takes two cycles for the ```32``` instructions in each warp to execute on the cores or load/store units. A warp of ```32``` special-function instructions is issued in a single cycle but takes eight cycles to complete on the four SFUs (see Fig. ```8```).