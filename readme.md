# DMNet

This repository provides the PyTorch implementation of the paper\
"A Lightweight Image Steganalysis Network Based on Dynamic Modulation Depthwise Separable Convolutions" (Signal, Image and Video Processing, 2026).



DMNet is a lightweight image steganalysis network designed for detecting weak and content-dependent steganographic perturbations under a constrained parameter budget. It combines fixed Spatial Rich Model (SRM) preprocessing with a Dynamic Modulation Depthwise Separable Block (DMDB), which performs input-dependent residual-response calibration using channel-wise scale and bias. Triplet Attention is further incorporated to model cross-dimensional feature dependencies, while maintaining a compact model size of 0.17M parameters.



The model is evaluated on BOSSBase 1.01 and BOSSBase+BOWS2 using common spatial-domain steganographic algorithms, including WOW, S-UNIWARD, and MiPOD, under multiple payload settings (0.1–0.4 bpp). On BOSSBase 1.01 at 0.4 bpp, DMNet achieves 92.43%, 91.63%, and 86.51% accuracy for WOW, S-UNIWARD, and MiPOD, respectively, with only 0.17M parameters. The implementation includes training and testing scripts for reproducibility.



To run the code, please install the required dependencies (e.g., Python, PyTorch) and execute:

- `python train.py` for training

The dataset is not included in this repository and should be obtained from the corresponding official sources.



If you find this work useful, please cite:



@article{xie2026dmnet,\
title={A Lightweight Image Steganalysis Network Based on Dynamic Modulation Depthwise Separable Convolutions},\
author={Xie, Wei and Dai, Jingyi and Huang, Zhipeng and Li, Haojun and Zou, Weiping},\
journal={Signal, Image and Video Processing},\
year={2026}\
}



For questions, please contact:\
1494467983@qq.com
