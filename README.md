# Testing a graph encoder for EMG activity recognition

Can a graph neural network generalize across people when the input is a window of muscle activity? This experimental extension of DIVERSIFY combines a graph encoder, curriculum learning, automatic cluster selection and SHAP.

**Finding.** The original experiment notes report approximately 15–19% accuracy with unstable losses. The run did not establish an improvement. A useful next experiment would compare the graph encoder against a temporal CNN on identical subject splits and seeds, varying only the graph construction.

## What to inspect

[Training script](train.py) · [SHAP companion project](https://github.com/rishabharizona/extddivesify)

- `--automated_k` selects a cluster count for latent domains.
- `--curriculum` controls staged training. `--CL_PHASE_EPOCHS` sets the phase length.
- `--use_gnn` enables the experimental graph encoder. Check graph batching and tensor shapes before long runs.
- The script includes code to save `best_model.pth`, training curves and a confusion matrix. Output availability depends on run completion.

## Run an EMG experiment

Start from the repository root in an isolated Python environment with CUDA-enabled PyTorch. The scripts call CUDA directly. Install dependencies compatible with your CUDA build. These are research scripts and the commands below are historical configurations.

```bash
python -m pip install numpy scipy scikit-learn pandas matplotlib seaborn shap plotly tqdm torchvision torch-geometric tensorflow fastdtw
```

Extract the [EMG archive](https://wjdcloud.blob.core.windows.net/dataset/diversity_emg.zip) so that the working directory contains `data/emg/`. Start with environment 0.

```bash
python train.py --data_dir ./data/ \
  --task cross_people --test_envs 0 --dataset emg \
  --algorithm diversify --alpha1 1.0 --alpha 1.0 --lam 0.0 \
  --local_epoch 3 --max_epoch 3 --lr 0.0001 \
  --output ./train_output --batch_size 64 --weight_decay 1e-3 --dropout 0.5 --label_smoothing 0.1 \
  --automated_k --curriculum --CL_PHASE_EPOCHS 2 --enable_shap \
  --use_gnn --gnn_hidden_dim 128 --gnn_output_dim 256 --gnn_pretrain_epochs 2
```

<details>
<summary>Additional configurations for environments 1–3</summary>

```bash
python train.py --data_dir ./data/ --task cross_people --test_envs 1 --dataset emg --algorithm diversify --alpha1 0.1 --alpha 10.0 --lam 0.0 --local_epoch 2 --max_epoch 5 --lr 0.01 --output ./data/train_output1 --batch_size 64 --weight_decay 1e-3 --dropout 0.5 --label_smoothing 0.1 --automated_k --curriculum --CL_PHASE_EPOCHS 3 --enable_shap --use_gnn --gnn_hidden_dim 128 --gnn_output_dim 256 --gnn_pretrain_epochs 3

python train.py --data_dir ./data/ --task cross_people --test_envs 2 --dataset emg --algorithm diversify --alpha1 0.5 --alpha 21.5 --lam 0.0 --local_epoch 4 --max_epoch 7 --lr 0.01 --output ./data/train_output2 --batch_size 64 --weight_decay 1e-3 --dropout 0.5 --label_smoothing 0.3 --automated_k --curriculum --CL_PHASE_EPOCHS 4 --enable_shap --use_gnn --gnn_hidden_dim 128 --gnn_output_dim 256 --gnn_pretrain_epochs 4

python train.py --data_dir ./data/ --task cross_people --test_envs 3 --dataset emg --algorithm diversify --alpha1 5.0 --alpha 0.1 --lam 0.0 --local_epoch 3 --max_epoch 9 --lr 0.01 --output ./data/train_output3 --batch_size 64 --weight_decay 1e-3 --dropout 0.5 --label_smoothing 0.1 --automated_k --curriculum --CL_PHASE_EPOCHS 5 --enable_shap --use_gnn --gnn_hidden_dim 128 --gnn_output_dim 256 --gnn_pretrain_epochs 5
```

</details>

The configurations change multiple hyperparameters. Use fixed settings and separate validation subjects for controlled comparisons.

Based on [DIVERSIFY](https://github.com/microsoft/robustlearn) from *Out-of-Distribution Representation Learning for Time Series Classification* (ICLR 2023).

## License

This project is free for academic and commercial use with attribution.

            @misc{extdd2025,
              title={GNNIntegrated: EMG-Based Activity Recognition with GNNs, Curriculum Learning, SHAP & Auto-K},
              author={Rishabh Gupta et al.},
              year={2025},
              note={https://github.com/rishabharizona/gnnintegrated}
            }

## Contact

E-mail- rishabhgupta8218@gmail.com
