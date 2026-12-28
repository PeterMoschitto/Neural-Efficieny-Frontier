# Neural Efficiency Frontier web review

A small Vite React app that presents the published Fashion-MNIST measurements: the version-1 frontier choice, the one-layer tolerance table, the NumPy versus PyTorch runtime checks, the patch transformer frontier, the one-site transformer sensitivity table, the dual-kernel check of those sensitivity labels, and the 800-step recovery of the block-0 head miss, and the dual-kernel check of those recovery rows, the mixed cut of a block-0 head drop with a block-1 FFN prune, the dual-kernel check of those mixed-site rows, the same-block cut of a block-1 head drop with a block-1 FFN prune, the dual-kernel check of those same-block rows, and the same-block cut of a block-0 head drop with a block-0 FFN prune, and the dual-kernel check of those block-0 same-block rows, and the mixed cut of a block-1 head drop with a block-0 FFN prune, and the dual-kernel check of those remaining mixed-site rows, and the 800-step recovery of the two combination misses, and the dual-kernel check of those 800-step rows, and the transformer GPU protocol status on this host, and INT8 of the transformer floor choice, and the dual-kernel check of those INT8-of-choice rows, and low-rank of the transformer floor choice, and the dual-kernel check of those low-rank-of-choice rows, and a second recovery after those factors, and the dual-kernel check of those recovery rows, and an 800-step recovery of those factored nets, and the dual-kernel check of those 800-step rows, and INT8 of the other recovered head-and-FFN combinations that already clear the floor, and the dual-kernel check of those INT8 combination rows, and INT8 of the recovered single-site rows that already clear the floor, and the dual-kernel check of those INT8 single-site rows, and INT8 of the recovered factored rows that already clear the floor, and the dual-kernel check of those INT8 factored rows, and the synthesis that names the transformer choice, the repeat timing of those synthesis rows, and the synthesis GPU protocol status on this host.

```bash
cd web
npm install
npm run dev
```

The page serves at `http://127.0.0.1:4317`. Numbers are baked from the reports in `docs/report/`.
