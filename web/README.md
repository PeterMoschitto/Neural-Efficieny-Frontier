# Neural Efficiency Frontier web review

A Vite React app for the published Fashion-MNIST measurements. The opening section shows the MLP choice and the repeated transformer result. The tabs hold the version-1 frontier, layer sensitivity, the NumPy and PyTorch checks, the transformer grids, and the GPU status notes.

```bash
cd web
npm install
npm run dev
```

The page serves at `http://127.0.0.1:4317`. The numbers are taken from the notes in `docs/report/`.

The public copy is at https://petermoschitto.github.io/Neural-Efficieny-Frontier/. `.github/workflows/pages.yml` rebuilds it when a change under `web/` reaches `main`.
