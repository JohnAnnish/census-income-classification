"""Render the README benchmark from measured out-of-fold scores."""

from html import escape


def benchmark(scores):
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 840 302" role="img" aria-labelledby="title">',
        '<title id="title">Average precision across five training folds</title>',
        '<rect width="840" height="302" rx="16" fill="#102338"/>',
        '<g font-family="Segoe UI, sans-serif" fill="#f1f6fb">',
        '<text x="32" y="42" font-size="24" font-weight="600">How well does each model rank higher incomes?</text>',
        '<text x="32" y="72" font-size="16" fill="#b5c8da">Average precision   /   Five-fold out-of-fold predictions   /   Higher is better</text>',
    ]
    best = max(v["ap"] for v in scores.values())
    for i, (name, metrics) in enumerate(scores.items()):
        y = 111 + 46 * i
        value = metrics["ap"]
        color = "#58e0bd" if value == best else "#91b9e5"
        parts.extend(
            [
                f'<text x="32" y="{y + 6}" font-size="17">{escape(name)}</text>',
                f'<rect x="224" y="{y - 8}" width="482" height="16" rx="5" fill="#28405a"/>',
                f'<rect x="224" y="{y - 8}" width="{482 * value:.2f}" height="16" rx="5" fill="{color}"/>',
                f'<text x="798" y="{y + 6}" text-anchor="end" font-size="19" fill="{color}">{value:.3f}</text>',
            ]
        )
    return "\n".join(parts + ["</g></svg>", ""])
