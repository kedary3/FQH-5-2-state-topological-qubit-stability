#!/usr/bin/env python3
"""Render visual summaries from fqhe52_sim CSV outputs.

This helper reads the phase sweep CSV and the landscape CSV and writes:
- a phase-diagram heatmap of average device failure probability,
- a local protection-barrier map,
- a local failure-probability map,
- and a combined summary figure.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--phase',
        default='examples/default_phase_diagram.csv',
        help='Path to phase_diagram.csv (default: examples/default_phase_diagram.csv)',
    )
    parser.add_argument(
        '--landscape',
        default='examples/default_landscape.csv',
        help='Path to landscape.csv (default: examples/default_landscape.csv)',
    )
    parser.add_argument(
        '--out',
        default=None,
        help='Summary figure output path. If omitted, the script defaults to examples/default_visualization.png unless --outdir is used.',
    )
    parser.add_argument(
        '--outdir',
        default=None,
        help='Optional directory for component PNG outputs (phase map, barrier map, fail map, and summary figure).',
    )
    parser.add_argument(
        '--mode',
        default=None,
        help='Optional mode filter when the phase CSV contains multiple modes.',
    )
    return parser.parse_args()


def read_phase_csv(path: Path, requested_mode: str | None = None) -> dict[str, np.ndarray | str]:
    rows: list[dict[str, float | int | str]] = []
    with path.open(newline='') as handle:
        reader = csv.DictReader(handle)
        for raw in reader:
            rows.append(
                {
                    'num_qubits': int(raw['num_qubits']),
                    'noise_sigma': float(raw['noise_sigma']),
                    'mode': raw.get('mode', ''),
                    'avg_device_fail': float(raw['avg_device_fail']),
                    'avg_mean_barrier': float(raw['avg_mean_barrier']),
                    'meltdown_fraction': float(raw['meltdown_fraction']),
                }
            )

    if not rows:
        raise SystemExit(f'No rows found in {path}')

    modes = sorted({str(row['mode']) for row in rows if str(row['mode'])})
    selected_mode = requested_mode
    if selected_mode is None and len(modes) > 1:
        selected_mode = modes[0]
        print(
            f'Multiple modes found in {path}; using mode={selected_mode!r}. '
            'Pass --mode to choose another.',
            file=sys.stderr,
        )
    if selected_mode is not None:
        filtered = [row for row in rows if row['mode'] == selected_mode]
        if not filtered:
            raise SystemExit(f'No phase rows matched --mode {selected_mode!r} in {path}')
        rows = filtered
    elif modes:
        selected_mode = modes[0]

    qubits = sorted({int(row['num_qubits']) for row in rows})
    noise_values = sorted({float(row['noise_sigma']) for row in rows})
    q_index = {value: idx for idx, value in enumerate(qubits)}
    n_index = {value: idx for idx, value in enumerate(noise_values)}

    device_fail = np.full((len(noise_values), len(qubits)), np.nan)
    mean_barrier = np.full((len(noise_values), len(qubits)), np.nan)
    meltdown = np.full((len(noise_values), len(qubits)), np.nan)

    accum: dict[tuple[float, int], dict[str, list[float]]] = {}
    for row in rows:
        key = (float(row['noise_sigma']), int(row['num_qubits']))
        entry = accum.setdefault(key, {'device': [], 'barrier': [], 'melt': []})
        entry['device'].append(float(row['avg_device_fail']))
        entry['barrier'].append(float(row['avg_mean_barrier']))
        entry['melt'].append(float(row['meltdown_fraction']))

    for (noise, qubit), entry in accum.items():
        i = n_index[noise]
        j = q_index[qubit]
        device_fail[i, j] = float(np.mean(entry['device']))
        mean_barrier[i, j] = float(np.mean(entry['barrier']))
        meltdown[i, j] = float(np.mean(entry['melt']))

    return {
        'qubits': np.array(qubits, dtype=float),
        'noise': np.array(noise_values, dtype=float),
        'device_fail': device_fail,
        'mean_barrier': mean_barrier,
        'meltdown': meltdown,
        'mode': selected_mode or '',
    }


def read_landscape_csv(path: Path) -> dict[str, np.ndarray | tuple[int, int]]:
    rows: list[dict[str, float | int]] = []
    with path.open(newline='') as handle:
        reader = csv.DictReader(handle)
        for raw in reader:
            rows.append(
                {
                    'qubit': int(raw['qubit']),
                    'row': int(raw['row']),
                    'col': int(raw['col']),
                    'avg_barrier': float(raw['avg_barrier']),
                    'avg_fail_prob': float(raw['avg_fail_prob']),
                }
            )

    if not rows:
        raise SystemExit(f'No rows found in {path}')

    n_rows = max(int(row['row']) for row in rows) + 1
    n_cols = max(int(row['col']) for row in rows) + 1
    barrier = np.full((n_rows, n_cols), np.nan)
    fail_prob = np.full((n_rows, n_cols), np.nan)
    labels = np.full((n_rows, n_cols), -1, dtype=int)

    for row in rows:
        r = int(row['row'])
        c = int(row['col'])
        barrier[r, c] = float(row['avg_barrier'])
        fail_prob[r, c] = float(row['avg_fail_prob'])
        labels[r, c] = int(row['qubit'])

    return {
        'barrier': barrier,
        'fail_prob': fail_prob,
        'labels': labels,
        'shape': (n_rows, n_cols),
    }


def nearest_noise_indices(noise_values: np.ndarray) -> list[int]:
    if len(noise_values) <= 4:
        return list(range(len(noise_values)))
    targets = [float(noise_values[0]), 0.10, 0.20, float(noise_values[-1])]
    picked: list[int] = []
    for target in targets:
        idx = int(np.argmin(np.abs(noise_values - target)))
        if idx not in picked:
            picked.append(idx)
    return picked


def annotate_heatmap(ax: plt.Axes, values: np.ndarray, value_format: str, labels: np.ndarray | None = None) -> None:
    data = np.asarray(values, dtype=float)
    valid = data[np.isfinite(data)]
    midpoint = float(valid.min() + valid.max()) / 2.0 if valid.size else 0.0

    for row in range(data.shape[0]):
        for col in range(data.shape[1]):
            if not math.isfinite(data[row, col]):
                continue
            text_color = 'white' if data[row, col] < midpoint else 'black'
            text = value_format.format(data[row, col])
            if labels is not None and labels[row, col] >= 0:
                text = f'Q{labels[row, col]}\n{text}'
            ax.text(col, row, text, ha='center', va='center', fontsize=9, color=text_color)


def add_threshold_line(ax: plt.Axes, fail_matrix: np.ndarray, threshold: float) -> None:
    x_points: list[float] = []
    y_points: list[float] = []
    for row in range(fail_matrix.shape[0]):
        cols = np.where(fail_matrix[row, :] >= threshold)[0]
        if cols.size == 0:
            continue
        x_points.append(float(cols[0]))
        y_points.append(float(row))
    if x_points:
        ax.plot(x_points, y_points, linestyle='--', marker='o', linewidth=1.6, label=f'p={threshold:.2f}')
        ax.legend(loc='upper left', frameon=True)


def save_phase_heatmap(phase: dict[str, np.ndarray | str], out_path: Path) -> None:
    qubits = np.asarray(phase['qubits'], dtype=float)
    noise_values = np.asarray(phase['noise'], dtype=float)
    fail_matrix = np.asarray(phase['device_fail'], dtype=float)
    log_fail = np.log10(np.clip(fail_matrix, 1.0e-8, 1.0))

    fig, ax = plt.subplots(figsize=(9.2, 5.8), constrained_layout=True)
    heat = ax.imshow(log_fail, origin='lower', aspect='auto')
    ax.set_title('Device instability phase map')
    ax.set_xlabel('topological qubit count')
    ax.set_ylabel('noise sigma')
    ax.set_xticks(range(len(qubits)))
    ax.set_xticklabels([str(int(q)) for q in qubits])
    ax.set_yticks(range(len(noise_values)))
    ax.set_yticklabels([f'{n:.2f}' for n in noise_values])
    add_threshold_line(ax, fail_matrix, 0.10)
    cbar = fig.colorbar(heat, ax=ax)
    cbar.set_label('log10(avg device fail per gate)')

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def save_landscape_map(out_path: Path, matrix: np.ndarray, labels: np.ndarray, title: str, colorbar: str, fmt: str, scale: float = 1.0) -> None:
    fig, ax = plt.subplots(figsize=(6.6, 5.8), constrained_layout=True)
    image = ax.imshow(matrix * scale, origin='lower', aspect='equal')
    ax.set_title(title)
    ax.set_xlabel('layout column')
    ax.set_ylabel('layout row')
    ax.set_xticks(range(matrix.shape[1]))
    ax.set_yticks(range(matrix.shape[0]))
    annotate_heatmap(ax, matrix * scale, fmt, labels=labels)
    cbar = fig.colorbar(image, ax=ax)
    cbar.set_label(colorbar)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def save_summary_figure(phase: dict[str, np.ndarray | str], landscape: dict[str, np.ndarray | tuple[int, int]], out_path: Path) -> None:
    qubits = np.asarray(phase['qubits'], dtype=float)
    noise_values = np.asarray(phase['noise'], dtype=float)
    fail_matrix = np.asarray(phase['device_fail'], dtype=float)
    log_fail = np.log10(np.clip(fail_matrix, 1.0e-8, 1.0))

    barrier = np.asarray(landscape['barrier'], dtype=float)
    fail_prob = np.asarray(landscape['fail_prob'], dtype=float)
    labels = np.asarray(landscape['labels'], dtype=int)
    shape = tuple(int(v) for v in landscape['shape'])

    fig = plt.figure(figsize=(14.0, 10.0), constrained_layout=True)
    grid = fig.add_gridspec(2, 2)

    ax0 = fig.add_subplot(grid[0, 0])
    heat = ax0.imshow(log_fail, origin='lower', aspect='auto')
    ax0.set_title('Device instability phase map')
    ax0.set_xlabel('topological qubit count')
    ax0.set_ylabel('noise sigma')
    ax0.set_xticks(range(len(qubits)))
    ax0.set_xticklabels([str(int(q)) for q in qubits])
    ax0.set_yticks(range(len(noise_values)))
    ax0.set_yticklabels([f'{n:.2f}' for n in noise_values])
    add_threshold_line(ax0, fail_matrix, 0.10)
    cbar0 = fig.colorbar(heat, ax=ax0)
    cbar0.set_label('log10(avg device fail per gate)')

    ax1 = fig.add_subplot(grid[0, 1])
    for idx in nearest_noise_indices(noise_values):
        ax1.plot(qubits, np.clip(fail_matrix[idx], 1.0e-8, 1.0), marker='o', label=f'sigma={noise_values[idx]:.2f}')
    ax1.set_xscale('log', base=2)
    ax1.set_yscale('log')
    ax1.set_ylim(1.0e-8, 1.0)
    ax1.set_xticks(qubits)
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_xlabel('topological qubit count')
    ax1.set_ylabel('avg device fail per gate')
    ax1.set_title('Instability growth at representative noise levels')
    ax1.grid(True, which='both', alpha=0.25)
    ax1.legend(loc='lower right', frameon=True)

    ax2 = fig.add_subplot(grid[1, 0])
    barrier_img = ax2.imshow(barrier, origin='lower', aspect='equal')
    ax2.set_title('Local protection barrier landscape')
    ax2.set_xlabel('layout column')
    ax2.set_ylabel('layout row')
    ax2.set_xticks(range(shape[1]))
    ax2.set_yticks(range(shape[0]))
    annotate_heatmap(ax2, barrier, '{:.3f}', labels=labels)
    cbar2 = fig.colorbar(barrier_img, ax=ax2)
    cbar2.set_label('avg barrier')

    ax3 = fig.add_subplot(grid[1, 1])
    fail_permille = fail_prob * 1.0e3
    fail_img = ax3.imshow(fail_permille, origin='lower', aspect='equal')
    ax3.set_title('Local fail probability landscape')
    ax3.set_xlabel('layout column')
    ax3.set_ylabel('layout row')
    ax3.set_xticks(range(shape[1]))
    ax3.set_yticks(range(shape[0]))
    annotate_heatmap(ax3, fail_permille, '{:.2f}', labels=labels)
    cbar3 = fig.colorbar(fail_img, ax=ax3)
    cbar3.set_label('avg fail prob × 10^-3')

    title = 'nu = 5/2 topological-qubit fragility summary from CSV outputs'
    mode = str(phase['mode'])
    if mode:
        title += f' ({mode})'
    fig.suptitle(title, fontsize=16)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def main() -> int:
    args = parse_args()
    phase = read_phase_csv(Path(args.phase), requested_mode=args.mode)
    landscape = read_landscape_csv(Path(args.landscape))

    summary_out = Path(args.out) if args.out else None
    if summary_out is None and args.outdir is None:
        summary_out = Path('examples/default_visualization.png')

    if summary_out is not None:
        save_summary_figure(phase, landscape, summary_out)
        print(summary_out)

    if args.outdir is not None:
        outdir = Path(args.outdir)
        outdir.mkdir(parents=True, exist_ok=True)

        save_phase_heatmap(phase, outdir / 'phase_diagram_device_fail.png')
        save_landscape_map(
            outdir / 'landscape_barrier_map.png',
            np.asarray(landscape['barrier'], dtype=float),
            np.asarray(landscape['labels'], dtype=int),
            'Local protection barrier landscape',
            'avg barrier',
            '{:.3f}',
        )
        save_landscape_map(
            outdir / 'landscape_fail_map.png',
            np.asarray(landscape['fail_prob'], dtype=float),
            np.asarray(landscape['labels'], dtype=int),
            'Local fail probability landscape',
            'avg fail probability',
            '{:.2e}',
        )
        save_summary_figure(phase, landscape, outdir / 'summary_visualization.png')

        for name in (
            'phase_diagram_device_fail.png',
            'landscape_barrier_map.png',
            'landscape_fail_map.png',
            'summary_visualization.png',
        ):
            print(outdir / name)

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
