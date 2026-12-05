"""Benchmark registry: name -> module with load()/check()."""

from . import gsm8k, math500

BENCHMARKS = {
    "math500": math500,
    "gsm8k": gsm8k,
}


def get_benchmark(name: str):
    try:
        return BENCHMARKS[name]
    except KeyError:
        raise ValueError(f"unknown benchmark {name!r}; choices: {sorted(BENCHMARKS)}")
