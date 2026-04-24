# Data Layout

Expected dataset layout:

```text
data/
├── mnist/
├── usps/
├── svhn/
├── office31/
│   ├── amazon/
│   ├── webcam/
│   └── dslr/
├── officehome/
│   ├── Art/
│   ├── Clipart/
│   ├── Product/
│   └── Real_World/
└── pacs/
    ├── art_painting/
    ├── cartoon/
    ├── photo/
    └── sketch/
```

`scripts/download_datasets.py` auto-downloads MNIST, USPS, and SVHN. The remaining datasets must be prepared locally in the layout above.
