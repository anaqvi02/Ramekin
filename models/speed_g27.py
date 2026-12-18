import sys, time, statistics, torch
from gate_g27 import build, tokens, speed
if __name__ == '__main__':
    for j, name in enumerate(['7172', '7174', '7167', '7169']):
        try:
            text = open(f'/work/ah2naqvi/caldera/arena_8k_g27/logs/g27gate-{name}.out').read()
            print(name, open(f'/work/ah2naqvi/caldera/arena_8k_g27/logs/g27gate-{name}.err').read()[-300:] if 'ms' not in text else text[-400:])
        except FileNotFoundError:
            pass
    torch.manual_seed(1409)
    speed(build(torch.randn(8192), 'cuda'))
