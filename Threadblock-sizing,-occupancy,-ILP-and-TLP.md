# Latency, throughput and occupancy

**Latency**: _the time required to complete an operation_

Typical latencies are ```≈20``` cycles for arithmetic; ```400+``` cycles for memory

**Throughput**: _number of operations that complete per unit time_

**Occupancy**: _ratio of active warps to the maximum number of warps supported on a streaming multiprocessor_

Giving the hardware a proper amount of work to do by a careful choice of the threadblock size helps hiding the latency and improving the throughput. Typically it is required to maximize the occupancy.


