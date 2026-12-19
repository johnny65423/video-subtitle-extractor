"""
比较两份 SRT：以 baseline 为准，统计对应句数、漏句、多出的句子与时间误差

用法：python scripts/compare_srt.py <baseline.srt> <candidate.srt>
"""
import difflib
import re
import statistics
import sys

MATCH_SIMILARITY = 0.6


def parse(path):
    cues = []
    with open(path, encoding='utf-8') as f:
        blocks = re.split(r'\n\s*\n', f.read().strip())
    for block in blocks:
        lines = block.strip().splitlines()
        if len(lines) < 3:
            continue
        m = re.match(r'(\d+):(\d+):(\d+),(\d+) --> (\d+):(\d+):(\d+),(\d+)', lines[1])
        if not m:
            continue
        v = [int(x) for x in m.groups()]
        s = v[0] * 3600 + v[1] * 60 + v[2] + v[3] / 1000
        e = v[4] * 3600 + v[5] * 60 + v[6] + v[7] / 1000
        cues.append((s, e, ''.join(lines[2:])))
    return cues


def norm(text):
    return re.sub(r'[\s\W_]+', '', text)


def similarity(a, b):
    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()


def main():
    base, cand = parse(sys.argv[1]), parse(sys.argv[2])
    used = set()
    matched, missed = [], []
    for s, e, text in base:
        best, best_score = None, 0
        for j, (cs, ce, ctext) in enumerate(cand):
            if j in used or ce < s - 1 or cs > e + 1:
                continue
            score = similarity(text, ctext)
            if score > best_score:
                best, best_score = j, score
        if best is not None and best_score >= MATCH_SIMILARITY:
            used.add(best)
            matched.append((s, e, text, cand[best], best_score))
        else:
            missed.append((s, e, text))
    extra = [c for j, c in enumerate(cand) if j not in used]
    ds = [abs(c[0] - s) for s, e, t, c, _ in matched]
    de = [abs(c[1] - e) for s, e, t, c, _ in matched]
    exact = sum(1 for *_, sc in matched if sc == 1.0)
    print(f'baseline {len(base)} 句, candidate {len(cand)} 句')
    print(f'对应 {len(matched)} 句 (召回 {len(matched) / max(len(base), 1):.0%})，其中文字完全相同 {exact} 句')
    print(f'漏句 {len(missed)}，多出 {len(extra)}')
    if ds:
        p90 = lambda xs: sorted(xs)[int(len(xs) * 0.9) - 1] if len(xs) >= 10 else max(xs)
        print(f'开始时间误差 中位数 {statistics.median(ds) * 1000:.0f} ms / P90 {p90(ds) * 1000:.0f} ms；'
              f'结束时间误差 中位数 {statistics.median(de) * 1000:.0f} ms / P90 {p90(de) * 1000:.0f} ms')
    print('--- 漏句 ---')
    for s, e, t in missed:
        print(f'  {s:7.2f}-{e:7.2f} {t}')
    print('--- 多出 ---')
    for s, e, t in extra:
        print(f'  {s:7.2f}-{e:7.2f} {t}')
    print('--- 文字不同 ---')
    for s, e, t, c, sc in matched:
        if sc < 1.0:
            print(f'  {s:7.2f} [{t}] vs [{c[2]}]')


if __name__ == '__main__':
    main()
