# Regional depth comparison on KITTI

The figure uses four examples selected from the existing 20-frame random pool in `figures/qualitative_7models_random20`. The selection illustrates improvements in specific regions. The figure shows matching crops for ProDepth, Depth Anything V2 (ViT-L), Metric3D V2, Ours (ViT-L), and Ours (ViT-B).

`regional_depth.csv` records the frame identities, crop and score boxes in native coordinates, valid KITTI LiDAR sample counts, median depths, and regional AbsRel. Each model is scored at the same valid LiDAR pixels within each box. ProDepth and Depth Anything V2 use a per-image inverse-depth affine fit on LiDAR samples outside the score box and its 10-pixel margin. Metric3D V2 and the two adapted models use their direct metric output. The `affine_absrel_percent` column also records the comparison with the same outside-box fit for every model.

Each RGB crop marks the scored region with a cyan box. The depth panels share a logarithmic 3–80 m color scale. The figure uses the original RGB and archived, fingerprint-verified predictions. The manuscript PDF is at `paper_extracted/imgs/qualitative_depth_regions.pdf`.

From the repository root, run the renderer in the `manydepth` environment.

```sh
OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/manydepth_matplotlib python figures/qualitative_depth_regions/render.py
```
