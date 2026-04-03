import re
import os
import argparse
import glob
import matplotlib.pyplot as plt
import numpy as np


def parse_log(filepath):
    results = {}
    method = None

    with open(filepath) as f:
        for line in f:
            m = re.search(r'ADAPTATION:\s+(\w+)', line)
            if m:
                method = m.group(1).lower()

            m = re.search(r'error %\s+\[([a-z_]+)(\d)\]:\s+([\d.]+)%', line)
            if m:
                corruption = m.group(1)
                severity = int(m.group(2))
                error = float(m.group(3))
                results[(corruption, severity)] = error

    return method, results


def infer_method_from_filename(filepath):
    name = os.path.basename(filepath).lower()
    for m in ['tent_original', 'source', 'norm', 'tent']:
        if m in name:
            return m
    return os.path.splitext(os.path.basename(filepath))[0]


def load_all_logs(log_dir=None, files=None):
    data = {}

    if files:
        paths = files
    else:
        log_dir = log_dir or './output'
        paths = sorted(glob.glob(os.path.join(log_dir, '*.txt')))

    if not paths:
        raise FileNotFoundError("No .txt log files found.")

    for path in paths:
        method, results = parse_log(path)

        if not results:
            print(f"[skip] {path}")
            continue

        method = infer_method_from_filename(path)
        data[method] = results
        print(f"[loaded] {path} → {method}")

    return data


def get_corruptions_and_severities(data):
    all_keys = set()
    for results in data.values():
        all_keys.update(results.keys())

    corruptions = sorted(set(k[0] for k in all_keys))
    severities = sorted(set(k[1] for k in all_keys))

    return corruptions, severities


METHOD_COLORS = {
    'source': '#888780',
    'norm':   '#378ADD',
    'tent':   '#1D9E75',
    'tent_original': '#D85A30',
}

DEFAULT_COLORS = ['#7F77DD', '#D4537E', '#BA7517']


def method_color(method, idx=0):
    return METHOD_COLORS.get(method, DEFAULT_COLORS[idx % len(DEFAULT_COLORS)])


def plot_severity5_bar(data, corruptions, save_path):
    severity = 5
    methods = sorted(data.keys())

    x = np.arange(len(corruptions))
    width = 0.8 / len(methods)

    fig, ax = plt.subplots(figsize=(16, 6))

    for i, method in enumerate(methods):
        vals = [data[method].get((c, severity), float('nan')) for c in corruptions]
        offset = (i - len(methods)/2 + 0.5) * width
        ax.bar(x + offset, vals, width * 0.9,
               label=method, color=method_color(method, i))

    ax.set_xticks(x)
    ax.set_xticklabels(corruptions, rotation=40, ha='right')
    ax.set_ylabel('Error %')
    ax.set_title(f'Severity {severity}')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def plot_severity_trend(data, corruptions, save_path):
    methods = sorted(data.keys())
    _, severities = get_corruptions_and_severities(data)

    fig, ax = plt.subplots(figsize=(8, 5))

    for i, method in enumerate(methods):
        means = []
        for s in severities:
            vals = [data[method].get((c, s), float('nan')) for c in corruptions]
            vals = [v for v in vals if not np.isnan(v)]
            means.append(np.mean(vals))
        ax.plot(severities, means, marker='o',
                label=method, color=method_color(method, i))

    ax.set_xlabel('Severity')
    ax.set_ylabel('Mean Error %')
    ax.set_title('Error vs Severity')
    ax.legend()
    ax.grid()

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def plot_heatmap(data, corruptions, severities, save_path):
    methods = sorted(data.keys())
    n = len(methods)

    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5), sharey=True)
    if n == 1:
        axes = [axes]

    for ax, method in zip(axes, methods):
        mat = np.array([[data[method].get((c, s), float('nan'))
                         for s in severities] for c in corruptions])

        im = ax.imshow(mat, aspect='auto', cmap='RdYlGn_r', vmin=0, vmax=80)

        ax.set_xticks(range(len(severities)))
        ax.set_xticklabels(severities)
        ax.set_yticks(range(len(corruptions)))
        ax.set_yticklabels(corruptions)
        ax.set_title(method)

        plt.colorbar(im, ax=ax)

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def plot_mean_summary(data, corruptions, severities, save_path):
    methods = sorted(data.keys())
    rows = []

    for method in methods:
        row = []
        for s in severities:
            vals = [data[method].get((c, s), float('nan')) for c in corruptions]
            vals = [v for v in vals if not np.isnan(v)]
            row.append(np.mean(vals))
        rows.append(row)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.axis('off')

    table = ax.table(
        cellText=[[f"{v:.1f}" for v in r] for r in rows],
        rowLabels=methods,
        colLabels=[f"sev {s}" for s in severities],
        loc='center'
    )

    table.scale(1.2, 1.5)

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--log_dir', default='./output')
    parser.add_argument('--files', nargs='+')
    parser.add_argument('--out_dir', default='./output/plots')

    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    data = load_all_logs(log_dir=args.log_dir, files=args.files)

    if not data:
        return

    corruptions, severities = get_corruptions_and_severities(data)

    plot_severity5_bar(
        data, corruptions,
        os.path.join(args.out_dir, '1_severity5_bar.png')
    )

    plot_severity_trend(
        data, corruptions,
        os.path.join(args.out_dir, '2_severity_trend.png')
    )

    plot_heatmap(
        data, corruptions, severities,
        os.path.join(args.out_dir, '3_heatmap.png')
    )

    plot_mean_summary(
        data, corruptions, severities,
        os.path.join(args.out_dir, '4_summary_table.png')
    )


if __name__ == '__main__':
    main()