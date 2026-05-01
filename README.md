# ν = 5/2 FQHE topological-qubit fragility simulator

This is a phenomenological C project, not a first-principles many-body solver. It explores how a hypothetical topological quantum computer built from non-Abelian quasiholes in the ν = 5/2 fractional quantum Hall state becomes fragile as the noise level and the number of encoded topological qubits increase.

## Model summary

Each logical qubit is represented by four quasiholes arranged on a square plaquette. The simulator combines several literature-motivated ingredients:

1. Finite-separation topological splitting

   `δ_split(d) = δ0 exp(-d / ξ_E)`

2. Finite-separation braiding correction

   `ε_braid(d) = ε0 exp(-d / ξ_U)`

3. 5/2 plateau fragility through a global filling-factor drift term

   `P(δν) = exp[-(δν^2)/(2 w_ν^2)]`

4. Disorder broadening and crowding

   `Δ_q = Δ_clean P - α_dis η_q - α_c c_q`

5. Activated instability model

   `B_q = Δ_q - δ_split,q - ε_braid,q`

   `p_q = 1 - exp[-Γ0 τ_gate exp(-B_q / T_eff)]`

The device-level instability is then

`p_device = 1 - Π_q (1 - p_q)`.

## What the project is for

Useful for:

- phase-diagram sweeps over noise amplitude and qubit count
- comparing fixed-area scaling against area-scaled layouts
- finding weak qubits through a local barrier map
- testing qualitative design ideas before attempting microscopic ED or DMRG work

Not suitable for:

- predicting the true gap of a specific experimental sample
- deciding between Pfaffian, anti-Pfaffian, and PH-Pfaffian from first principles
- replacing exact diagonalization, DMRG, or experimental calibration

## Build

```bash
make
```

## Run

```bash
./fqhe52_sim
```

This writes:

- `phase_diagram.csv` — one row per `(num_qubits, noise_sigma)` point
- `landscape.csv` — average local protection metrics for one selected layout

Bundled example outputs are included under `examples/`:

- `examples/default_phase_diagram.csv`
- `examples/default_landscape.csv`
- `examples/plots/summary_visualization.png`

## Visualization

An optional plotting helper is included at `tools/plot_csvs.py`. It reads simulator CSV outputs and writes PNG figures under a chosen output directory. This helper requires Python 3 plus `numpy` and `matplotlib`, but it does not affect the C build.

Example:

```bash
python3 tools/plot_csvs.py \
  --phase examples/default_phase_diagram.csv \
  --landscape examples/default_landscape.csv \
  --outdir examples/plots \
  --mode fixed-area
```

This produces:

- `examples/plots/phase_diagram_device_fail.png`
- `examples/plots/landscape_barrier_map.png`
- `examples/plots/landscape_fail_map.png`
- `examples/plots/summary_visualization.png`

The bundled sample visualization in `examples/plots/summary_visualization.png` combines the phase sweep, representative noise slices, the local barrier landscape, and the local failure-probability landscape.

## Important command-line options

```bash
./fqhe52_sim \
  --samples 1000 \
  --qmin 1 --qmax 256 --qmult 2 \
  --noise-min 0.00 --noise-max 0.30 --noise-steps 16 \
  --mode fixed-area \
  --device-side 64.0 \
  --plateau-width 0.010 \
  --landscape-qubits 64 \
  --landscape-noise 0.18
```

### Scaling modes

- `--mode fixed-area`

  Total device area is held fixed. Adding qubits shrinks the per-qubit cell size, which rapidly increases splitting and crowding.

- `--mode scaled-area`

  The cell size stays fixed while the total device grows with the number of qubits. This isolates the effect of error accumulation from geometric crowding.

## CSV columns

### `phase_diagram.csv`

- `num_qubits`
- `noise_sigma`
- `mode`
- `device_side_lB`
- `cell_side_lB`
- `internal_spacing_lB`
- `clean_gap`
- `avg_plateau`
- `avg_global_fill_shift`
- `avg_mean_gap`
- `avg_min_gap`
- `avg_mean_split`
- `avg_mean_braid`
- `avg_mean_local_noise`
- `avg_mean_barrier`
- `avg_min_barrier`
- `avg_per_qubit_fail`
- `avg_device_fail`
- `meltdown_fraction`

### `landscape.csv`

One row per qubit in the selected layout, with its position, clean splitting terms, mean local noise, mean barrier, and mean failure probability.

## Suggested next extensions

- Replace the clean-gap model with a lookup table calibrated from ED or DMRG as a function of `κ`, well width, and disorder.
- Add separate neutral-mode and charge-mode noise channels.
- Encode specific braiding schedules and count how many anyons are moved near edges.
- Add a candidate-order switch for Pfaffian, anti-Pfaffian, and PH-Pfaffian coefficient sets.
