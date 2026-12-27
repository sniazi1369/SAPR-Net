# SAPR-Net pretrained model

**Copyright © 2026 Saeed Mohammadnejad Niazi and Mahdi Hasanlou.**
All rights reserved except as granted by the [research license](../LICENSE).

The epoch-46 checkpoint contains 72 Float32 tensors and 1,960,273 parameters.
Only inference tensors and descriptive metadata are provided. The training
program, optimizer state and full training data are excluded.

The inputs are standardized VV and VH intensity, IDW elevation, observation
mask and normalized distance. A correction scaled by 300 m is attenuated
within 90 m of an observation. See the [verification record](../docs/verification.md).

Use for noncommercial research and teaching is permitted with attribution.
Obtain prior written permission for commercial use or independent redistribution
of these weights, including converted or fine-tuned versions that incorporate
the supplied parameters. The authors reserve their rights in the model to the
extent those rights exist. See [source credits](../NOTICE.md).

This model was evaluated on withheld SRTM elevations in mountainous areas of
Iran. Its 10 m grid spacing alone cannot establish effective terrain resolution.
Validate results against independent measurements before operational use.
