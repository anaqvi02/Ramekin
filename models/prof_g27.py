import faulthandler, sys, time, torch
from g27 import build
faulthandler.dump_traceback_later(150, exit=True)
if __name__ == '__main__':
    torch.manual_seed(1409)
    m = build(torch.randn(8192), 'cuda')
    print(torch.cuda.get_device_name(), flush=True)
    for b in map(int, sys.argv[1:]):
        x = torch.randint(1, 8192, (b, 256), device='cuda')
        m.eager = False
        torch.cuda.synchronize(); m.logits(x) if b > 1 else m.logits(x); torch.cuda.synchronize()
        torch.cuda.synchronize(); t = time.perf_counter(); m.zero_grad(); m(x, x)[0].backward(); torch.cuda.synchronize()
        print('B', b, 'fwd+bwd s', round(time.perf_counter()-t, 2), 'peak GiB', round(torch.cuda.max_memory_allocated()/2**30, 2), flush=True)
