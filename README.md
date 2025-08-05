## Environment Setup
1.Manually install Python 3.8 and the corresponding CUDA-compatible version of PyTorch.

2.Run the command pip install -r requirements.txt. If it fails, install the dependencies individually.

3.Run python setup.py build develop.

4.If there are still missing packages during runtime, install them as needed.

## Dataset
Download the data from our Google driver for runing the code on your end: `https://drive.google.com/drive/folders/1fjPDY-6DubeHfzQjARmRkrZyKjhrgMM3?usp=drive_link`

## Running the Code
### Training
1.Modify the `_C.data.dataset_root` variable in `experiments/all_bones.noise-raw.ours/config.py` to the path of dataset downloaded from our Google driver.

2.cd to `experiments/all_bones.noise-raw.ours`

3.Run the command `python trainval.py`

The model checkpoints after each training epoch are saved in `output/all_bones.noise-raw.ours/snapshots`.
The file `output/all_bones.noise-raw.ours/snapshots/snapshot.pth.tar` contains the model parameters from the final epoch.


### Testing

1.cd to `experiments/all_bones.noise-raw.ours`

2.python test.py --snapshot=[the_path_of_the model checkpoints] 




