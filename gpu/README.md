# GPU 子项目

依据目标 CUDA 版本安装：

```bash
python gpu/setup_env.py --cuda cu118
# 或
python gpu/setup_env.py --cuda cu126
```

安装后验证：

```bash
python ocr.py verify --device gpu
```

GPU 失败时不会自动回退 CPU。
