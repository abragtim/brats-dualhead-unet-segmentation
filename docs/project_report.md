# Comparing 2.5D UNet Variants for BRaTS 2023 Adult Glioma Segmentation

**Author:** Timur Abragimovich
**Supervisor:** [Denis Baručić](https://orcid.org/0000-0003-0428-3354)

---

## Abstract

The BRaTS 2023 Adult Glioma task requires predicting three nested regions - whole tumor (WT), tumor core (TC), and enhancing tumor (ET) - with ET being particularly challenging due to its small and heterogeneous appearance. This project compares two neural network architectures, both 2.5D UNet variants, to assess whether adding an explicit hierarchical prior improves segmentation quality. One of these models is the baseline.

Both models use a 2.5D representation built from consecutive axial slices and the four structural MRI modalities, and produce multi-label predictions for WT/TC/ET on the center slice. The baseline model predicts all regions directly. The comparison model uses a dual-head design: it predicts WT and TC first, then predicts ET conditioned on the TC prediction, reflecting the expected anatomical constraint (ET ⊂ TC ⊂ WT). Training and inference settings are kept consistent across the two models to enable a focused comparison.

As a result the baseline achieved better overall Dice scores, and the dual-head conditioning has beed failed. The findings suggest the ET head can collapse to empty predictions when TC is unreliable early in training, so more stable conditioning (e.g., training with ground-truth TC) is likely needed.

**Keywords:** brain tumor segmentation, BRaTS 2023, adult glioma, 2.5D UNet, multi-head, MONAI

## Introduction and dataset

Accurate brain tumor segmentation from multi-modal MRI is the foundation of modern glioma research. The BRaTS 2023 Adult Glioma challenge provides a standardized benchmark with expert annotations and a common evaluation protocol, enabling controlled comparisons between approaches to automatic segmentation (Sage Bionetworks, n.d.).

The BRaTS 2023 Adult Glioma challenge addresses these issues by providing a standardized benchmark. It requires models to segment three specific regions:
- **Whole Tumor (WT):** The entire tumor area.
- **Tumor Core (TC):** The bulk of the tumor which is typically resected.
- **Enhancing Tumor (ET):** The active, contrast-enhancing portion of the growth.
(Sage Bionetworks, n.d.).

Among these, the ET is notoriously difficult to capture. Because it is often small and sparse, it is highly sensitive to how data is normalized and how the model is trained.

The goal of this project is to compare architectural decisions for the BRaTS 2023 Adult Glioma challenge within a consistent 2.5D segmentation pipeline. We evaluate a baseline 2.5D UNet against a dual-head model with separate linear classifier for the ET. Throughout the report, we emphasize how these design choices affect ET segmentation, while still reporting WT and TC for completeness.

### Dataset (BRaTS 2023 Adult Glioma, GLI)
Each BRaTS 2023 GLI subject provides a multi-parametric MRI (mpMRI), including a native T1-weighted scan (T1), a post-contrast T1-weighted scan (T1Gd/T1ce), a T2-weighted scan (T2), and a T2 fluid-attenuated inversion recovery scan (T2-FLAIR). The data were acquired with different clinical protocols and scanners across multiple contributing institutions (Sage Bionetworks, n.d.).

All imaging datasets were annotated manually by experienced neuroradiologists. The annotations include three tumor subregions: necrotic tumor core (NCR, label 1), peritumoral edematous/invaded tissue (ED, label 2), and gadolinium-enhancing tumor (ET, label 3). The ground-truth labels are provided after pre-processing, including co-registration, resampling to 1 mm³ resolution, and skull stripping (Sage Bionetworks, n.d.). WT/TC/ET evaluation regions are derived from these subregion labels.

In our experiments, we use 1000 subjects for training and 125 for validation, and keep 126 additional subjects for inference-only evaluation.
  <p align="center">
  <img alt="Example" src="assets/example_modalities_gt.png" width="75%" />
  </p>
<p align="center"><em style="font-size: 0.7em;">Figure 1. Example axial slice from BraTS-GLI-01662-000 with T1, T1ce, T2, and T2-FLAIR modalities overlaid by ground-truth labels: NCR (orange), ED (blue), and ET (green).</em></p>

<div style="page-break-after: always"></div>

## Methods
We compare two UNet architectures within the same pipeline to study how architectural decisions affect BRaTS regions learning, with the goal to improve the ET target. The 2.5D experimental setup was designed and built the data preprocessing, training and inference infrastructure using MONAI for the UNet backbone and medical imaging transforms, PyTorch Lightning for the training process (Lightning AI, n.d.; MONAI Consortium, n.d.). The pipeline is configured with Hydra + OmegaConf for easy expansion, and uses NiBabel and NumPy for NIfTI I/O and array operations (Hydra Team, n.d.; NiBabel Developers, n.d.; NumPy Developers, n.d.; Yadan, n.d.). This setup makes it straightforward to compare other architectures on BraTS by adding a Lightning module and a matching config while keeping data and evaluation unchanged. Both models operate on 2.5D slice stacks and predict multi-label masks for WT/TC/ET on the center slice under the same preprocessing, loss, and optimization settings. The baseline predicts all three regions directly, whereas the dual-head variant introduces an explicit hierarchical dependency by conditioning ET on the predicted TC map (ET ⊂ TC ⊂ WT).

### 2.5D input representation
Each training sample is constructed as a small 2.5D stack of consecutive axial slices. Concretely, we concatenate the four BRaTS modalities (T1, T1ce, T2, FLAIR) from the center slice and its two neighbors (±1), resulting in 12 input channels (4 modalities × 3 slices). The network predicts WT/TC/ET masks only for the center slice. We also tried a pure 2D variant (single-slice input), but the 2.5D configuration consistently outperformed it. Therefore, all reported baseline and dual-head results use three contextual slices.

### Baseline: 2.5D UNet
The baseline model is a standard MONAI 2D UNet encoder–decoder with skip connections (MONAI Consortium, n.d.). In our configuration, we use a 5-level UNet with feature channels (32, 64, 128, 256, 320) and stride-2 downsampling (four scales). LeakyReLU is used as an activation function throughout the network. Given the 12-channel 2.5D input, the network outputs three logit maps corresponding to the BRaTS evaluation regions (WT, TC, ET). Because these regions intersect (ET ⊂ TC ⊂ WT), the task is treated as multi-label segmentation with independent sigmoid applied per channel.

### Dual-head: hierarchical conditioning for ET
The dual-head model shares the same UNet backbone but factorizes the prediction into two stages. The first head predicts WT and TC. The second head predicts ET, conditioned on the predicted TC logits after ReLU (detached and concatenated to the shared feature map). The nonlinearity is essential here: if the first head is linear and the second head is linear, then the composition is still just a linear classifier on the same features, which is effectively identical to the baseline UNet output layer. ReLU (or another nonlinearity) is the minimal way to add capacity so the ET head can use TC as a meaningful prior instead of a redundant linear map. Intuitively, the TC prediction acts as a soft prior that ET should lie inside the core, which is expected to simplify optimization under class imbalance by directing the ET head to plausible locations and preventing false positives outside the TC.

<p align="center">
  <img alt="Baseline 2.5D U-Net architecture diagram." src="assets/U-Net_baseline.png" width="75%" />
</p>
<p align="center">
  <em style="font-size: 0.7em;">(a)</em>
</p>
<p align="center">
  <img alt="Dual-head 2.5D U-Net architecture diagram." src="assets/U-Net_dualhead.png" width="75%" />
</p>
<p align="center">
  <em style="font-size: 0.7em;">(b)</em>
</p>
<p align="center"><em style="font-size: 0.7em;">Figure 2: Architecture diagrams for (a) the baseline 2.5D U-Net and (b) the dual-head variant. Note: Diagram layouts were adapted from draw.io templates (Leung, n.d.).</em></p>
### Loss function and optimization
The models are trained with a combined Dice + Cross-Entropy loss (`DiceCELoss`) with sigmoid outputs applied to the Dice part of the loss (multi-label WT/TC/ET). Dice and CE contributions are weighted equally. To ensure a fair comparison, we keep the training hyperparameters fixed across models (Table 1).

<table align="center">
  <thead>
    <tr>
      <th align="left">Setting</th>
      <th align="left">Value</th>
    </tr>
  </thead>
  <tbody>
    <tr><td align="left">Input size</td><td align="left">240×240</td></tr>
    <tr><td align="left">2.5D context</td><td align="left">3 slices (4 MRI modalities → 12 channels)</td></tr>
    <tr><td align="left">Seed</td><td align="left">42</td></tr>
    <tr><td align="left">Batch size</td><td align="left">8</td></tr>
    <tr><td align="left">Epochs</td><td align="left">300</td></tr>
    <tr><td align="left">Optimizer</td><td align="left">AdamW (learning rate=1e-3, weight decay=1e-4)</td></tr>
    <tr><td align="left">LR schedule</td><td align="left">5-epoch linear warmup (start factor 0.1) + cosine decay (min <code>3e-5</code>)</td></tr>
    <tr><td align="left">Precision / device</td><td align="left">bf16 mixed precision on Apple MPS</td></tr>
    <tr><td align="left">Augmentations</td><td align="left">flip with 15% probability, rotate (from 0.15 to 0.35) with 15% probability, gaussian noise with 0 mean and 0.05 std with 15% probability, MRI slices with a tumor are selected x2.5 more often than slices without a brain tumor during training</td></tr>
  </tbody>
</table>
<p align="center"><em style="font-size: 0.7em;">Table 1: Training and evaluation settings.</em></p>

### Statistical evaluation
To compare the baseline and dual-head UNet models on the same subjects, we used paired, nonparametric significance testing. For each BRaTS region (WT, TC, ET), per-subject Dice scores from the two models were compared using a two-sided Wilcoxon signed-rank test, and statistical significance was reported at *p* < 0.05.

<div style="page-break-after: always"></div>

## Results

The baseline U-Net consistently outperformed the dual-head model across all segmentation tasks (*p < 0.001*), as shown in the Dice score distributions in Figure 4. The baseline achieved higher median Dice scores for WT (0.909, IQR 0.124 vs. 0.000, IQR 0.000), TC (0.920, IQR 0.133 vs. 0.000, IQR 0.000), and ET (0.883, IQR 0.128 vs. 0.000, IQR 0.000). This trend extended to cases with relatively weak segmentation overall: the proportion of cases with Dice < 0.7 was lower for the baseline model (10%, 16%, 17% for WT/TC/ET) than for the dual-head model (100%, 100%, 96%).

<p align="center">
  <img alt="Boxplots of per-subject Dice for baseline and dual-head models across WT, TC, and ET." src="assets/dice_compare_boxcharts.png" width="75%" />
</p>
<p align="center"><em style="font-size: 0.7em;">Figure 4: Per-subject Dice distributions (baseline vs dual-head) shown as boxplots for WT, TC, and ET.</em></p>

Training and validation learning curves are provided in Appendix A (Figure A1). We also tried to use sigmoid instead of ReLU for nonlinearity in TC logits, but the results were similar based on learning curves.

### Qualitative results

<p align="center">
  <img alt="Boxplots of per-subject Dice for baseline and dual-head models across WT, TC, and ET." src="assets/best_worst_et_baseline.png" width="75%" />
</p>
<p align="center"><em style="font-size: 0.7em;">Figure 5: Baseline UNet 3 best (first row) and 3 worst (second row) validation cases. Green outline indicates the ground-truth mask provided by neuroradiologists as part of the BraTS dataset, the red outline corresponds to the model prediction.</em></p>
<p align="center">
  <img alt="Boxplots of per-subject Dice for baseline and dual-head models across WT, TC, and ET." src="assets/best_worst_dualhead.png" width="75%" />
</p>
<p align="center"><em style="font-size: 0.7em;">Figure 6: Dual-head UNet 3 best (first row) and 3 worst (second row) validation cases. Green outline indicates the ground-truth mask provided by neuroradiologists as part of the BraTS dataset, the red outline corresponds to the model prediction.</em></p>


## Discussion

The qualitative results and the Dice scores indicate that the dual-head model often stops predicting tumor. In many cases the output masks are empty or almost empty, which looks good on slices without tumor but misses real lesions.

The most likely cause is the training signal for the second head. We condition ET on the TC prediction, but early in training those TC predictions are mostly wrong. That means the ET head is trained by a noisy signal, and the model can reduce loss by predicting background everywhere. In short, the conditioning is unreliable when the model needs it most, so it learns a degenerate solution.

A simple way to test this is to train the second head using ground-truth TC labels instead of predicted from the first head, and then validate with the actual TC predictions. This keeps training stable while still evaluating the real inference pipeline. If tumor predictions return under this setup, it would confirm that the collapse is driven by noisy TC conditioning rather than the overall idea.

It is also worth trying a stronger architectural change. Instead of two final linear heads on the same decoder features, use a shared encoder with two separate decoders. One decoder predicts WT and TC. The second decoder predicts ET and also receives the decoded TC features. This would not only change the decision layer, but also allow the ET path to learn features specialized for ET, rather than relying on the same representation.

## Conclusion

This project compared a baseline 2.5D MONAI UNet to a dual-head variant for BRaTS 2023 adult glioma segmentation, predicting WT/TC/ET from four structural MRI modalities. On the validation set, the baseline outperformed the dual-head model: median Dice was 0.909/0.920/0.883 (WT/TC/ET) for the baseline versus 0.000/0.000/0.000 for the dual-head variant, with all paired differences statistically significant (Wilcoxon signed-rank, *p* < 0.001). The dual-head approach also increased the fraction of low-scoring cases (Dice < 0.7) from 10/16/17% to 100/100/96% for WT/TC/ET. These findings suggest that conditioning ET on a TC probability map computed from the same decoder features can collapse to empty predictions when TC is unreliable early in training, adding little useful information beyond a linear coupling. Future work should test more stable conditioning (e.g., training the ET head with ground-truth TC). Overall, a well-tuned 2.5D baseline remains a strong reference, and improving ET likely requires additional capacity or context beyond the current dual-head formulation.

## References
- Hydra Team. (n.d.). *Hydra* [Computer software]. Retrieved December 18, 2025, from https://github.com/facebookresearch/hydra
- Leung, K. (n.d.). *Neural Network Architecture Diagrams* [Draw.io templates]. Retrieved January 5, 2025, from https://github.com/kennethleungty/Neural-Network-Architecture-Diagrams
- Lightning AI. (n.d.). *PyTorch Lightning* [Computer software]. Retrieved December 18, 2025, from https://lightning.ai/docs/pytorch/stable/
- MONAI Consortium. (n.d.). *MONAI: Medical Open Network for AI* [Computer software]. Retrieved December 18, 2025, from https://github.com/Project-MONAI/MONAI
- NiBabel Developers. (n.d.). *NiBabel* [Computer software]. Retrieved December 18, 2025, from https://nipy.org/nibabel/
- NumPy Developers. (n.d.). *NumPy* [Computer software]. Retrieved December 18, 2025, from https://numpy.org/
- Sage Bionetworks. (n.d.). *BraTS 2023 Challenge* [Data set]. Synapse. Retrieved December 17, 2025, from https://www.synapse.org/Synapse:syn51156910/wiki/622351
- Yadan, O. (n.d.). *OmegaConf* [Computer software]. Retrieved December 18, 2025, from https://github.com/omry/omegaconf
<div style="page-break-after: always"></div>

## Appendix A: Learning curves

<table align="center" width="100%">
  <tr>
    <td width="50%"><img alt="Training loss learning curve" src="assets/Training%20Loss%20Learning%20Curve.png" width="100%" /></td>
    <td width="50%"><img alt="Validation loss learning curve" src="assets/Validation%20Loss%20Learning%20Curve.png" width="100%" /></td>
  </tr>
  <tr>
    <td width="50%"><img alt="Training Dice (WT) learning curve" src="assets/Training%20Dice%20Whole%20Tumor%20Learning%20Curve.png" width="100%" /></td>
    <td width="50%"><img alt="Validation Dice (WT) learning curve" src="assets/Validation%20Dice%20Whole%20Tumor%20Learning%20Curve.png" width="100%" /></td>
  </tr>
  <tr>
    <td width="50%"><img alt="Training Dice (TC) learning curve" src="assets/Training%20Dice%20Tumor%20Core%20Learning%20Curve.png" width="100%" /></td>
    <td width="50%"><img alt="Validation Dice (TC) learning curve" src="assets/Validation%20Dice%20Tumor%20Core%20Learning%20Curve.png" width="100%" /></td>
  </tr>
  <tr>
    <td width="50%"><img alt="Training Dice (ET) learning curve" src="assets/Training%20Dice%20Enhancing%20Tumor%20Learning%20Curve.png" width="100%" /></td>
    <td width="50%"><img alt="Validation Dice (ET) learning curve" src="assets/Validation%20Dice%20Enhancing%20Tumor%20Learning%20Curve.png" width="100%" /></td>
  </tr>
</table>
<p align="center"><em style="font-size: 0.7em;">Figure A1: Training/validation learning curves (loss and per-region Dice).</em></p>
