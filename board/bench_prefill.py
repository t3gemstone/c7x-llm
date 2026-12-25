"""Run as root on a board with a loaded Qwen decoder and experimental commands 11 through 14."""
import argparse
import json
import statistics
import sys
import time

sys.path.insert(0, '/usr/lib/c7x-llm')
import c7x_llm as cli


def measure(eng, ids, cmd, split):
    eng.reset()
    cycles = groups = shared = 0
    start = time.monotonic_ns()
    for i in range(0, len(ids), split):
        chunk = ids[i:i + split]
        reply = eng.call(cmd, [len(chunk)] + chunk)
        if reply[0] != len(chunk) or reply[-2] != i + len(chunk):
            raise RuntimeError((cmd, i, hex(reply[0]), reply[-2]))
        if cmd == 13:
            groups += reply[1]
        if cmd == 14:
            shared += reply[1]
        cycles += reply[-1]
    ms = (time.monotonic_ns() - start) / 1e6
    result = eng.generate(8, 151645)
    if not result:
        raise RuntimeError('empty response')
    return dict(cmd=cmd, ms=round(ms, 3), kcycles=cycles, groups16=groups, shared_rows=shared, ids=result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('lengths', nargs='+', type=int)
    p.add_argument('--core', type=int, choices=[0, 1], default=0)
    p.add_argument('--repeat', type=int, default=1)
    p.add_argument('--split', type=int, choices=range(1, 101), default=100)
    p.add_argument('--tokenizer')
    modes = p.add_mutually_exclusive_group()
    modes.add_argument('--attention', action='store_true', help='compare 16 rows with and without shared attention')
    modes.add_argument('--pair', action='store_true', help='only compare 8 and 16 rows')
    args = p.parse_args()
    order = [12, 13] if args.pair else [1, 11, 12, 13]
    if args.attention:
        order = [13, 14]
    tokens = (cli.bpe.Tokenizer(args.tokenizer).encode(
        'Türkiye’nin başkenti Ankara. Write Python code to add two integers. ' * 80)
        if args.tokenizer else list(range(1000, 2024)))
    lock = cli.lock_core(args.core)
    if lock is None:
        raise RuntimeError('core busy')
    try:
        eng = cli.Engine(args.core, cli.engine_devs()[args.core])
        try:
            for n in args.lengths:
                if not 0 < n <= len(tokens):
                    raise ValueError(n)
                reference = None
                times = {cmd: [] for cmd in order}
                for i in range(args.repeat):
                    start = i % len(order)
                    for cmd in order[start:] + order[:start]:
                        data = measure(eng, tokens[:n], cmd, args.split)
                        print(json.dumps(dict(core=args.core, n=n, **data)), flush=True)
                        if reference is None:
                            reference = data['ids']
                        if reference != data['ids']:
                            raise RuntimeError('different token IDs')
                        times[cmd].append(data['ms'])
                ms = {cmd: statistics.median(v) for cmd, v in times.items()}
                summary = dict(n=n, median_ms=ms)
                if args.attention:
                    summary['vs16'] = round(ms[13]/ms[14], 3)
                else:
                    summary['vs8'] = round(ms[12]/ms[13], 3)
                print(json.dumps(summary), flush=True)
        finally:
            eng.close()
    finally:
        cli.unlock(lock)


if __name__ == '__main__':
    main()
