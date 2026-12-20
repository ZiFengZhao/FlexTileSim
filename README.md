# FlexTileSim

FlexTileSim is a system-level performance simulator for tiled DNN accelerators.

<p align="center">
  <img src="images/flextilesim.png" width="450" alt="FlexTileSim workload preparation and simulation workflow">
</p>

The front-end partitions DNN workloads, maps operations to tiles, and generates instructions for each tile. The back-end simulates how the tiles execute those instructions and access shared off-chip memory over the NoC.

## Key Features

### Multi-Fidelity Simulation

You can select the NoC and DRAM models independently to balance simulation speed and fidelity.

| Subsystem | Detailed mode | Analytical mode |
| --- | --- | --- |
| NoC | Cycle-accurate simulation with BookSim2 | Traffic-aware G/G/1 queueing model |
| DRAM | DRAMSim3 | Configurable latency and bandwidth |

All configurations use the same hybrid compute tile model. It simulates the four pipeline stages (fetch, decode, issue, and execute) cycle by cycle and estimates compute latency analytically. Each tile tracks instruction dependencies and models both a DMA engine and a compute engine.

### Traffic-Aware NoC Model

Network traffic can change as a DNN workload moves from one layer to the next. The traffic-aware model periodically samples network activity and updates the arrival and service parameters of its G/G/1 queues. This lets the simulator adapt its latency estimates to changing traffic during a run.

To enable this model, set `noc_mode = 1` in the configuration file.

## Quick Start

On Linux, install Bash, GNU Make, Flex, Bison, GCC, and a version of G++ that supports C++17. FlexTileSim has been tested with GCC 9.3.1. The example uses a precompiled workload and runs without Python.

Run the following commands from the repository root. In each new shell, run `source Env.cfg` to set the shared library path and create the log directory.

```bash
source Env.cfg
make build
make run
```

The build compiles FlexTileSim and BookSim2 and links the simulator against the bundled DRAMSim3 shared library. If that library is incompatible with your system, run `make -C external/DRAMsim3 -B libdramsim3.so` to rebuild it from source, then repeat the build.

`make run` simulates the third convolutional layer of AlexNet on two tiles using the [example configuration](config/alexnet_conv3_cfg.txt). The summary should include the following lines.

```text
Early termination: Yes
DDR Mode: Detailed
NoC Mode: Detailed
Maximum cycle limit: 1000000
Total cycles: 253493
Total instructions: 20882
```

For this example, `Early termination: Yes` means both tiles finished before the cycle limit. If you see `No`, check for timeout messages before interpreting the cycle count.

## Input and Output

### Simulation Input

Pass a configuration file to the simulator from the repository root. The following command runs the same example as `make run`.

```bash
./build/npu_sim config/alexnet_conv3_cfg.txt
```

### Simulation Output

The simulator prints a summary when the run ends.

| Metric | Meaning |
| --- | --- |
| `Total cycles` | Maximum cycle count across all simulated tiles |
| `Total instructions` | Sum of the instruction counts across all tiles |
| `Simulation time` | Wall-clock time spent in the simulation loop on the host |
| `IPS` | Simulated instructions per second of host time |

For a fixed tile frequency, use `Total cycles` to compare workload execution times on the simulated accelerator. Use `Simulation time` and `IPS` to compare simulator performance. Both depend on the host hardware and system load.

## Configuration

The [example configuration](config/alexnet_conv3_cfg.txt) has separate sections for the compute tiles, NoC, DRAM, and simulation settings. Several key parameters are listed as below:

| Setting | Purpose |
| --- | --- |
| `core_num`, `inst_file` | Select the tile count and a workload binary generated for that count. |
| `npu_freq`, `systolic_array_size` | Set the tile frequency in GHz and the side length of the systolic array. |
| `noc_mode` | Use BookSim2 (`0`) or the traffic-aware queueing model (`1`). |
| `ddr_mode` | Use DRAMSim3 (`0`) or the analytical DRAM model (`1`). |
| `max_sim_cycle` | Limit the number of simulated tile cycles. |
| `enable_log`, `log_dir`, `log_file` | Set `enable_log = 1` to write a log at the configured location. |

## License

FlexTileSim is licensed under the [MIT License](LICENSE).
