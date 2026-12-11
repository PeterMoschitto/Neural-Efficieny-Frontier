# Data

`python -m nef.train` downloads the official Fashion-MNIST idx files into this directory. The gzip files are gitignored. The loader scales pixels to `[0, 1]` and returns the official 60,000/10,000 split. The 5,000-image validation holdout is applied during training, not during loading.
