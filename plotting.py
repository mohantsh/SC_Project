"""Small dependency-free SVG charts for reproducible project figures."""

from html import escape


def _svg_start(width, height, title):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}">',
            '<rect width="100%" height="100%" fill="white"/>',
            f'<text x="{width/2}" y="28" text-anchor="middle" font-family="Arial" '
            f'font-size="18" font-weight="bold">{escape(title)}</text>']


def line_chart(path, series, title, y_label, y_min=0.0, y_max=1.0, x_label="Generation"):
    width, height = 760, 440
    left, right, top, bottom = 72, 24, 56, 72
    plot_w, plot_h = width - left - right, height - top - bottom
    out = _svg_start(width, height, title)
    for i in range(6):
        value = y_min + (y_max - y_min) * i / 5
        y = top + plot_h - plot_h * i / 5
        out.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="#ddd"/>')
        out.append(f'<text x="{left-10}" y="{y+4:.1f}" text-anchor="end" font-family="Arial" font-size="12">{value:.2f}</text>')
    n = max((len(values) for _, values, _ in series), default=1)
    for idx, (label, values, color) in enumerate(series):
        points = []
        for i, value in enumerate(values):
            x = left + (plot_w * i / max(n - 1, 1))
            y = top + plot_h - plot_h * (value - y_min) / (y_max - y_min or 1)
            points.append(f'{x:.1f},{y:.1f}')
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="{color}"/>')
        out.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="2.5"/>')
        lx = left + idx * 190
        out.append(f'<line x1="{lx}" y1="{height-25}" x2="{lx+24}" y2="{height-25}" stroke="{color}" stroke-width="3"/>')
        out.append(f'<text x="{lx+30}" y="{height-21}" font-family="Arial" font-size="12">{escape(label)}</text>')
    out += [f'<text x="18" y="{top+plot_h/2}" transform="rotate(-90 18 {top+plot_h/2})" '
            f'text-anchor="middle" font-family="Arial" font-size="13">{escape(y_label)}</text>',
            f'<text x="{left+plot_w/2}" y="{height-5}" text-anchor="middle" font-family="Arial" font-size="13">{escape(x_label)}</text>',
            '</svg>']
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(out))


def architecture_diagram(path):
    width, height = 980, 540
    out = _svg_start(width, height, "Hybrid Neural Network and Genetic Algorithm")

    def box(x, y, w, h, title, lines, fill):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{fill}" stroke="#345" stroke-width="1.4"/>')
        out.append(f'<text x="{x+w/2}" y="{y+25}" text-anchor="middle" font-family="Arial" font-size="15" font-weight="bold">{escape(title)}</text>')
        for i, line in enumerate(lines):
            out.append(f'<text x="{x+w/2}" y="{y+50+i*19}" text-anchor="middle" font-family="Arial" font-size="12">{escape(line)}</text>')

    def arrow(x1, y1, x2, y2, label=""):
        out.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#475569" stroke-width="2" marker-end="url(#arrow)"/>')
        if label:
            out.append(f'<text x="{(x1+x2)/2}" y="{(y1+y2)/2-7}" text-anchor="middle" font-family="Arial" font-size="11">{escape(label)}</text>')

    out.insert(1, '<defs><marker id="arrow" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto"><path d="M0,0 L0,6 L9,3 z" fill="#475569"/></marker></defs>')
    box(30, 100, 210, 110, "Heart data", ["13 original features", "binary disease label"], "#eef4fa")
    box(300, 100, 250, 110, "Preprocessing", ["impute and scale", "one-hot encode", "train / validation / test"], "#e8f5e9")
    box(645, 55, 285, 125, "Genetic Algorithm", ["search NN settings", "select original features", "validation accuracy = fitness"], "#fff3e0")
    box(645, 270, 285, 125, "Neural network", ["build from chromosome", "train on training split", "score on validation split"], "#e3f2fd")
    box(300, 300, 250, 95, "Best candidate", ["retrain selected network", "evaluate once on test split"], "#f3e5f5")
    box(30, 320, 210, 80, "Final results", ["test metrics", "feature subset"], "#fce4ec")
    arrow(240, 155, 300, 155)
    arrow(550, 155, 645, 117, "prepared splits")
    arrow(550, 180, 645, 310, "training data")
    arrow(785, 180, 785, 270, "candidate configuration")
    arrow(645, 335, 550, 348, "best settings")
    arrow(300, 348, 240, 360, "test metrics")
    # The validation score returns from the NN evaluation to the GA fitness loop.
    out.append('<path d="M 645 365 C 590 470, 960 475, 920 170" fill="none" stroke="#b45309" stroke-width="2" stroke-dasharray="6 4" marker-end="url(#arrow)"/>')
    out.append('<text x="770" y="465" text-anchor="middle" font-family="Arial" font-size="12" fill="#7c2d12">fitness feedback drives selection, crossover, and mutation</text>')
    out.append('</svg>')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(out))


def grouped_bar_chart(path, labels, series_a, series_b, title):
    width, height = 760, 440
    left, right, top, bottom = 72, 24, 58, 78
    plot_w, plot_h = width-left-right, height-top-bottom
    out = _svg_start(width, height, title)
    for i in range(6):
        value = i / 5
        y = top + plot_h - plot_h * value
        out += [f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="#ddd"/>',
                f'<text x="{left-10}" y="{y+4:.1f}" text-anchor="end" font-family="Arial" font-size="12">{value:.1f}</text>']
    group_w = plot_w / max(len(labels), 1)
    bar_w = min(38, group_w * .3)
    for i, label in enumerate(labels):
        center = left + group_w * (i + .5)
        for value, dx, color in ((series_a[i], -bar_w/2, '#4c78a8'), (series_b[i], bar_w/2, '#f58518')):
            bh = plot_h * value
            out.append(f'<rect x="{center+dx-bar_w/2:.1f}" y="{top+plot_h-bh:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" fill="{color}"/>')
            out.append(f'<text x="{center+dx:.1f}" y="{top+plot_h-bh-5:.1f}" text-anchor="middle" font-family="Arial" font-size="11">{value:.2f}</text>')
        out.append(f'<text x="{center:.1f}" y="{height-bottom+22}" text-anchor="middle" font-family="Arial" font-size="12">{escape(label)}</text>')
    out += [f'<rect x="{width-270}" y="{height-28}" width="12" height="12" fill="#4c78a8"/>',
            f'<text x="{width-252}" y="{height-18}" font-family="Arial" font-size="12">Plain NN</text>',
            f'<rect x="{width-170}" y="{height-28}" width="12" height="12" fill="#f58518"/>',
            f'<text x="{width-152}" y="{height-18}" font-family="Arial" font-size="12">GA-tuned NN</text>', '</svg>']
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(out))


def horizontal_bar_chart(path, labels, values, max_value, title, x_label):
    width, height = 760, max(300, 100 + 30 * len(labels))
    left, right, top, bottom = 150, 35, 52, 42
    plot_w = width-left-right
    out = _svg_start(width, height, title)
    for i, (label, value) in enumerate(zip(labels, values)):
        y = top + i * 30
        out += [f'<text x="{left-10}" y="{y+16}" text-anchor="end" font-family="Arial" font-size="12">{escape(label)}</text>',
                f'<rect x="{left}" y="{y}" width="{plot_w*value/max(max_value,1):.1f}" height="20" fill="#386cb0"/>',
                f'<text x="{left+plot_w*value/max(max_value,1)+6:.1f}" y="{y+15}" font-family="Arial" font-size="12">{value}</text>']
    out.append(f'<text x="{left+plot_w/2}" y="{height-8}" text-anchor="middle" font-family="Arial" font-size="13">{escape(x_label)}</text>')
    out.append('</svg>')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(out))
