# results

## Overview

What segmenting an image gives, before and after decoding. A model returns a raw result, which is the same for every task; `postprocessing/` decodes it into the result of one task, which callers get.

## Components

| Component | Description |
| --------- | ----------- |
| [raw/](./raw/README.md) | Scores and masks as a model of any backend predicts them. |
| [decoded/](./decoded/README.md) | Semantic, instance and panoptic results, at the size of the image. |
