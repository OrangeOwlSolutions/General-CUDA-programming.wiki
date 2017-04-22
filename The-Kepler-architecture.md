# 1. Overview and characteristics

The Kepler architecture is the third to last NVIDIA architecture introduced in early ```2102```. It features ```7.1``` billion transistors and its principal design goals were improving, over Fermi, power efficiency, simplify parallel program design and increase the double precision performance. In particular, the important innovations of such an architecture have been:

* enhanced SMs;
* additional caching capabilities;
* more bandwidth at each level of the memory hierarchy;
* faster DRAM;
* Dynamic Parallelism;
* Hyper-Q.
 
As a result, the K20X is able to offer more than ```1 TFLOPS``` of peak double-precision computing power with ```3``` times the performance per Watt compared to Fermi designs.

In the sequel, its description is incremental against Fermi. Please, have a look at [The Fermi architecture](https://github.com/OrangeOwlSolutions/General-CUDA-programming/wiki/The-Fermi-architecture) article.

<div style="text-align:center">
<img align="right" src="http://library.creativecow.net/articles/kaufman_debra/NVIDIA-VGX/assets/NVIDIA-Kepler-GK110-Block-Diagram_l.jpg" width="100%" height="100%">
</div>

# 2. Power efficiency

Cores running at a high clock rate enable achieving a high throughput, but are demanding in terms of power. To improve the performance per Watt, Kepler uses a slower, and thus less power consuming, clock. The computational performance loss of a slower clock is compensated by a larger number of cores. The Kepler architecture introduces also a feature called “GPU Boost” that dynamically increases the clock speed to improve performance. 

# 3. Streaming Multiprocessor (SMX)

Each SM, addressed to as SMX in Kepler, features ```192``` single-precision CUDA cores, ```64``` double-precision units, ```32``` SFUs and ```32``` load/store units. Kepler supports the full ```IEEE 754‐2008``` compliant single‐ and double‐precision arithmetics as in Fermi, including FMA operation. A Kepler GPU features ```15``` (or ```13```, or ```14```, depending on the model) SMXs and six ```64‐bit``` memory controllers. In particular, the above figure illustrates the Kepler ```K20X``` chip block diagram, containing ```15``` streaming multiprocessors (SMs) and six ```64-bit``` memory controllers.

One of the design targets of Kepler was significantly increasing the double precision performance, since double precision arithmetics is crucial for many computational applications. 

Each SMX has ```8``` times the number of SFUs of the Fermi architecture. 

<div style="text-align:center">
<img align="right" src="http://www.altimesh.com/Content/Images/NVIDIA-Kepler-SMX.png" width="100%" height="100%">
</div>

# 4. Quad warp scheduler

As in Fermi, a warp consists of ```32``` parallel threads. 

Each SMX has four warp schedulers, each with dual instruction dispatch unit. Overall, eight instruction dispatch units allow four warps to be executed concurrently. The quad warp scheduler selects four warps, and two independent instructions per warp can be forwarded per cycle. Unlike Fermi, the Kepler architecture allows double precision instructions to be paired with other instructions. The Kepler ```K20X``` architecture (compute capability ```3.5```) can schedule ```64``` warps per SM for a total of ```2,048``` threads resident in a single SM at a time. Of those ```64``` warps, only ```4``` will run concurrently.
