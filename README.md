# Local Attention for 4D Gaussian Splatting

Ahmad Asfour | Columbia University

## Run the pretrained Hand demo

Open [Viewer.ipynb](notebooks/Viewer.ipynb) to explore the reconstructed hand from different viewpoints and at different moments. The trained model is included. Use a Colab GPU to render without retraining.

### 1. Open the viewer in Colab

Choose one way to load the project.

- **From GitHub** — Open [Google Colab](https://colab.research.google.com/), select **GitHub**, paste the public repository URL and open `notebooks/Viewer.ipynb`. In the first code cell, set `REPO_URL` to the repository’s HTTPS clone URL from **Code → HTTPS** on GitHub.
- **From the ZIP** — Extract the outer ZIP and upload the entire `4dgs-local-attention` folder to **My Drive**. Check that `MyDrive/4dgs-local-attention/pretrained/hand-weights.zip` exists. Leave that inner ZIP compressed. Open `notebooks/Viewer.ipynb` in Colab and leave `REPO_URL` blank.

### 2. Render the first frame

1. Select **Runtime → Change runtime type**, choose a GPU and save.
2. Leave `CHECKPOINT` and `BUNDLE` blank to use the included Hand model.
3. Select **Runtime → Run all**. If you’re using Drive, approve the mount when prompted.
4. Wait for the first image and sliders to appear under **Explore**. The first run builds the CUDA renderer. If the camera poses aren’t cached, the viewer downloads the 1.72 GB HyperNeRF Hand archive to extract them.

### 3. Explore the scene

1. Uncheck **Match time**. Leave **View** fixed and drag **Time** to see the fingers move. Release the slider to render each frame.
2. Leave **Time** fixed and move **View** to see the same instant from different recorded camera positions. Try small adjustments to **Yaw**, **Pitch** and **Zoom** for a new angle.
3. Click **Save PNG** to download the current frame. Click **Original view** to restore the selected camera’s recorded pose and timestamp.


## Project overview

I wanted to see whether nearby Gaussians could help each other learn motion. In the original TimeFormer (T), each Gaussian attends to itself across sampled timestamps. My version (T+L) adds a second attention step over its 16 nearest neighbors in canonical space.

The local block uses four attention heads and a learned bias based on relative position. It adds the result to the temporal features before the model predicts an auxiliary query offset. Both T and T+L use the same base deformation network and Gaussian renderer at inference.

### Included model and camera poses

Keep `pretrained/hand-weights.zip` intact. It contains the 224,809 canonical Gaussians and the trained deformation network supplied for Hand. Inference uses the base branch. The T+L label comes from the run description. The files alone cannot establish the training variant or step.

The viewer reads 433 poses from `pretrained/hand-cameras.json`. If missing, it creates that file using the mounted Hand data cache or the official HyperNeRF Hand release (1.72 GB). Run once in Drive mode and include the generated JSON in your checkout to skip the dataset download in fresh runtimes. GitHub mode saves the cache in the temporary clone. No training images or optimizer state are included.

## Train and evaluate T and T+L

To train both models, start with [NeRF_DS.ipynb](notebooks/NeRF_DS.ipynb).

1. Extract the ZIP and upload the whole `4dgs-local-attention` folder to the top level of My Drive. Alternatively, set `REPO_URL` in the first cell to your public GitHub clone URL.
2. Open either training notebook in Colab or VS Code with a Colab GPU kernel. Run all cells and mount Drive. Colab copies the Python files to the runtime or clones the repo. Rerun the setup cells after editing Drive files. A Git checkout is reused until the runtime resets.
3. Both notebooks default to 200 steps per model on the first scene. For a full Plate comparison, change the following settings in the NeRF-DS notebook.

```python
SCENES = ["plate"]
RUN_FULL = True
```

A full run trains each model for 40,000 steps. Results go to `MyDrive/4DGS-results/4DGS-Local-v2/`. The report includes PSNR, SSIM, LPIPS and side-by-side videos. If Colab disconnects, rerun with the same settings to resume from the last saved checkpoint.

## Experiments

- [NeRF-DS](notebooks/NeRF_DS.ipynb) compares T and T+L on held-out camera views.
- [HyperNeRF](notebooks/HyperNeRF.ipynb) compares T and T+L on interleaved frames from five sequences.

Both training notebooks call `run.py`. They share the same model, trainer and evaluator. The new output folder keeps older notebook checkpoints separate.

## Code

- [extensions/local_attention.py](extensions/local_attention.py) builds the neighborhoods and computes attention.
- [extensions/context_timeformer.py](extensions/context_timeformer.py) adds the local block to TimeFormer.
- [scripts](scripts) contains both dataset loaders, training loop and evaluation code.

For a quick CPU check with Python 3.11, run the following from the project root. This uses synthetic features to test the local block and its gradients.

```bash
python -m pip install torch==2.5.1 numpy==1.26.4 scipy==1.14.1
python demo.py
```

To run your own edits to the main Python files on a Linux machine with an NVIDIA GPU, use the command line. Add `--full` for the 40k comparison.

```bash
bash scripts/setup_colab.sh
python3 run.py plate --storage "$HOME/4dgs-backup"
python3 run.py slice-banana --storage "$HOME/4dgs-backup"
```

## Credits

Built on [TimeFormer](https://github.com/PatrickDDj/TimeFormer-Code/tree/d085f21c0d00af98dd7b9693b22541f73956f0ca) and [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting). [SplatFormer](https://sergeyprokudin.github.io/splatformer/) inspired the local block. Data comes from [NeRF-DS](https://github.com/JokerYan/NeRF-DS) and [HyperNeRF](https://github.com/google/hypernerf).
