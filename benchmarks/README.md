# Benchmark

图片 Benchmark 默认保存在：

```text
outputs/images/<图片名_扩展名>/benchmark.json
```

示例：

```bash
python ocr.py data/images/手写01.png --warmup 1 --rounds 3
```

需要额外复制时：

```bash
python ocr.py data/images/手写01.png --benchmark-json benchmarks/cpu/手写01.json
```
