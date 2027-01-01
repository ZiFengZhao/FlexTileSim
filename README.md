FlexTileSim is a system-level performance simulator for tiled DNN accelerators. It lets you choose detailed or analytical models for the on-chip network and DRAM independently, so you can trade simulation speed for fidelity.

<p align="center">
  <img src="images/flextilesim.png" width="450" alt="FlexTileSim workload preparation and simulation workflow">
</p>

### Quick Start

On Linux, install Bash, GNU Make, Flex, Bison, GCC, and G++ with C++17 support. The example uses a precompiled workload and runs without Python.

From the repository root, build DRAMSim3 from source, build FlexTileSim, and run the example.

```bash
source Env.cfg
make -C external/DRAMsim3 -B libdramsim3.so
make build
make run
```

Run `source Env.cfg` in each new shell to set the shared library path.

Pass a configuration file to the simulator from the repository root. The following command runs the same example as `make run`.

```bash
./build/npu_sim config/alexnet_conv3_cfg.txt
```

The simulator prints a summary when the run ends.

| Metric | Meaning |
| --- | --- |
| `Total cycles` | Maximum cycle count across all simulated tiles |
| `Total instructions` | Sum of the instruction counts across all tiles |
| `Simulation time` | Wall-clock time spent in the simulation loop on the host |
| `IPS` | Simulated instructions per second of host time |

### Citation

If you use FlexTileSim in your research, please cite the following paper.

Z. Zhao, J. Zheng, X. Bao, Q. Wu, and G. Chen, “FlexTileSim: A Hybrid Performance Simulation Framework for Tiled DNN Accelerators,” *IEEE Transactions on Very Large Scale Integration (VLSI) Systems*, doi: 10.1109/TVLSI.2026.3765516.

### License

FlexTileSim is licensed under the [MIT License](LICENSE).
