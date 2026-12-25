"""Check output IDs and time Qwen2.5 chat turns on a Gemstone O1 with a loaded model."""
import argparse
import concurrent.futures
import json
import sys
import threading
import time
from types import SimpleNamespace

sys.path.insert(0, '/usr/lib/c7x-llm')
import c7x_llm as cli


def questions():
    words = 'tree house water cloud light moon earth flower sun seed'.split()
    for j, word in enumerate(words):
        yield f'What is {j+5} times {j+3}? Reply only with the number.'
        yield f'{20+j} ile {10-j} toplami kac?'
        yield f'Translate to Turkish: {word}'
        yield f'Write Python to print {j}.'
        yield f'Return JSON for sensor ID {j}.'
        yield f'Soil moisture is {20+j}%. Pump on below 25%. ON or OFF?'
        yield f'Complete: {j}, {j+2}, {j+4},'
        yield f'Is {j+3} even? Yes or no.'
        yield f'Extract the code from: batch RX{j}Z is ready.'
        yield f'Name a city starting with {"ABCDEFGHIJ"[j]}.'


def padded(tok, system, size):
    chat = cli.Chat(None, tok, system, 1024, 128, [])
    question = 'Explain how a greenhouse controller works in detail.'
    count = len(tok.encode(chat.text([], question)))
    for extra in range(-2, 3):
        prompt = ' data' * (size - count + extra) + ' ' + question
        if len(tok.encode(chat.text([], prompt))) == size:
            return prompt
    raise ValueError('cannot construct the requested prompt length')


class TimedEngine(cli.Engine):
    def feed(self, ids, *args):
        self.length = len(ids)
        super().feed(ids, *args)
        self.ready = time.monotonic()


def measure(core, dev, mode, model, question, limit, barrier):
    tok, _, system, eos = model
    eng = TimedEngine(core, dev, mode)
    try:
        # Disable early termination only for fixed-length generation trials.
        chat = cli.Chat(eng, tok, system, 1024, limit, [0xffffffff] if limit == 128 else eos)
        chunks = []
        if barrier:
            barrier.wait(timeout=10)
        start = time.monotonic()
        ids, decode = chat.ask(question, lambda text: chunks.append(time.monotonic()) if text else None,
                               SimpleNamespace(hit=False))
        end = time.monotonic()
        if limit == 128 and len(ids) != limit:
            raise RuntimeError('incomplete fixed-length response')
        return dict(core=core, mode=mode, inputs=eng.length, ids=ids, total=end-start,
                    pref=eng.ready-start, first=chunks[0]-start if chunks else None, decode=decode)
    finally:
        eng.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('size', choices=['0.5', '1.5'])
    args = parser.parse_args()
    blob = './qwen2.5-%sb-instruct_c7x.bin' % args.size
    modes = [1, 8, 16, 'shared'] if args.size == '0.5' else [1, 8]
    opts = SimpleNamespace(type=None, system=None, tokenizer=None)
    info = cli.local_model(opts, blob)
    devs = cli.engine_devs()
    locks = []
    try:
        for core in (0, 1):
            lock = cli.lock_core(core)
            if lock is None:
                raise RuntimeError('core busy')
            locks.append(lock)
        if cli.loaded_model({blob: info['blob']}) != blob:
            raise RuntimeError('load ' + blob + ' first')
        if any(cli.trace_info(k)[0] != 1024 for k in (0, 1)):
            raise RuntimeError('expected 1024 tokens of context')
        model = cli.finish_model(opts, info)
        long_prompt = padded(model[0], model[2], 100)

        def compare(tag, prompt, limit, offset, pool=None):
            ref = None
            offset %= len(modes)
            for mode in modes[offset:] + modes[:offset]:
                if pool:
                    barrier = threading.Barrier(2)
                    jobs = [pool.submit(measure, k, devs[k], mode, model, prompt, limit, barrier)
                            for k in (0, 1)]
                    results = [job.result() for job in jobs]
                else:
                    results = [measure(1, devs[1], mode, model, prompt, limit, None)]
                for row in results:
                    print(json.dumps(dict(tag=tag, **row)), flush=True)
                    if ref is None:
                        ref = row['ids']
                    if row['ids'] != ref:
                        raise RuntimeError('different token IDs in ' + tag)

        for i in range(3):
            compare('long%d' % i, long_prompt, 128, i)
        for i, prompt in enumerate(questions()):
            compare('short%02d' % i, prompt, 8, i if len(modes) == 4 else i + i // 10)
        compare('limit', padded(model[0], model[2], 895), 128, 1)
        compare('recovery', 'Reply with OK.', 8, 0)
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            for i in range(3):
                compare('dual%d' % i, long_prompt, 128, i, pool)
    finally:
        for lock in locks:
            cli.unlock(lock)


if __name__ == '__main__':
    main()
