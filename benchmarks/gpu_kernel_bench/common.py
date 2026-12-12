"""Shared correctness, timing and statistics. No framework-specific kernel code here."""
import math, statistics, time
def median(xs): return statistics.median(xs)
def mad(xs):
    m=median(xs); return median([abs(float(x)-m) for x in xs])
def percentile(xs,p):
    a=sorted(float(x) for x in xs); rank=(len(a)-1)*p/100
    lo,hi=math.floor(rank),math.ceil(rank)
    return a[lo] if lo==hi else a[lo]+(a[hi]-a[lo])*(rank-lo)
def summarize(ms):
    return {"median_ms":median(ms),"mad_ms":mad(ms),"p50_ms":percentile(ms,50),
            "p95_ms":percentile(ms,95),"min_ms":min(ms),"max_ms":max(ms)}
def effective_bandwidth_gbs(m,n,latency_ms,bytes_per_element=2):
    if latency_ms<=0: raise ValueError("latency must be positive")
    return m*n*bytes_per_element*2/(latency_ms*1e-3)/1e9
def correctness(torch,fn,x,out,atol,rtol):
    t0=time.perf_counter(); y=fn(x,out); torch.cuda.synchronize()
    first_call_ms=(time.perf_counter()-t0)*1000
    if y is None: y=out
    ref=torch.softmax(x.float(),dim=-1).to(torch.bfloat16)
    if y.shape!=x.shape or y.dtype!=torch.bfloat16: raise AssertionError("output shape/dtype mismatch")
    if not torch.isfinite(y.float()).all().item(): raise AssertionError("NaN/Inf in output")
    torch.testing.assert_close(y,ref,atol=atol,rtol=rtol)
    return {"passed":True,"first_call_sync_ms":first_call_ms,
            "max_abs_error":(y.float()-ref.float()).abs().max().item(),
            "max_row_sum_error":(y.float().sum(-1)-1).abs().max().item()}
def measure(torch,fn,x,out,cfg):
    for _ in range(cfg["warmup"]): fn(x,out)
    torch.cuda.synchronize()
    if cfg.get("cuda_graph",True):
        try:
            graph=torch.cuda.CUDAGraph()
            stream=torch.cuda.Stream(); stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3): fn(x,out)
            torch.cuda.current_stream().wait_stream(stream); torch.cuda.synchronize()
            with torch.cuda.graph(graph):
                for _ in range(cfg["graph_repeats"]): fn(x,out)
            for _ in range(2): graph.replay()
            torch.cuda.synchronize()
            vals=[]
            for _ in range(cfg["samples"]):
                a=torch.cuda.Event(enable_timing=True); b=torch.cuda.Event(enable_timing=True)
                a.record(); graph.replay(); b.record(); b.synchronize()
                vals.append(a.elapsed_time(b)/cfg["graph_repeats"])
            return vals,"cuda_graph+event"
        except Exception as exc:
            print("CUDA Graph capture unavailable; falling back to event loop:",repr(exc))
    vals=[]
    for _ in range(cfg["samples"]):
        a=torch.cuda.Event(enable_timing=True); b=torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(cfg["graph_repeats"]): fn(x,out)
        b.record(); b.synchronize()
        vals.append(a.elapsed_time(b)/cfg["graph_repeats"])
    return vals,"event_loop"
