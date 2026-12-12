# Scalar width and policy qualification

With the graphics workspace and an independently built candidate DSO, run the following from this directory. The DSO directory must include its `libcudart.so.11.0` symlink.

```sh
python3 run.py --workspace "$GRAPHICS_WORKSPACE" --sim-root "$SIM_SOURCE" --dso "$SIM_DSO" --output "$NEW_DIRECTORY"
```

The probe uses 32 lanes, 32 cold sectors, a 16-hit/16-miss operation and a dependent read of the same addresses. It checks all 64 bits from every active lane and observes real cache acceptance and destination release. Scalar default cache policy enters grouped service only on its final hot operation. Streaming, noncoherent, L2 bypass and a vector load with the same total width are excluded. Two separate scalar stores preserve both independent vector results for the host oracle.
