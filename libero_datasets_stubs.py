import os, re, h5py, argparse
from pathlib import Path
import ast

DEMO_RE = re.compile(r"^demo_\d+$")
"""
Since loading dataset requires a HDF5 file per episode and LIBERO dataset stores HDF5 per task and demos is the following
Group: data
  Group: demo_0
    Dataset: actions (Shape: (71, 7), Dtype: float64)
    Dataset: dones (Shape: (71,), Dtype: uint8)
    Group: obs
      Dataset: agentview_rgb (Shape: (71, 128, 128, 3), Dtype: uint8)
      Dataset: ee_ori (Shape: (71, 3), Dtype: float64)
      Dataset: ee_pos (Shape: (71, 3), Dtype: float64)
      Dataset: ee_states (Shape: (71, 6), Dtype: float64)
      Dataset: eye_in_hand_rgb (Shape: (71, 128, 128, 3), Dtype: uint8)
      Dataset: gripper_states (Shape: (71, 2), Dtype: float64)
      Dataset: joint_states (Shape: (71, 7), Dtype: float64)
    Dataset: rewards (Shape: (71,), Dtype: uint8)
    Dataset: robot_states (Shape: (71, 9), Dtype: float64)
    Dataset: states (Shape: (71, 77), Dtype: float64)
  Group: demo_1
    ...
  Group: demo_2
    ...
  ...

To efficiently separate the per task HDF5 into per episode, I used ExternalLink method by h5py that allows external file references to create stubs for the actual datasets

And relevant info (episode_length and language_instruction) are stored as attribute of group "/data"


Arguments:
  --in_root (str): Path to Original LIBERO dataset dir
  --out_root (str): Path to save per-demo stubs .hdf5 dir

python libero_datasets_stubs.py --in_root "/scratch/pioneer/users/sgl57/libero_dataset/libero_90" --out_root "/scratch/pioneer/users/sgl57/libero_dataset/libero_90_stubs"

"""
def make_stub(src_file: Path, demo_key: str, dst_file: Path, relative_to: Path, language_instruction: str, num_samples):
    dst_file.parent.mkdir(parents=True, exist_ok=True)
    rel_target = os.path.relpath(src_file, start=dst_file.parent)  # use relative path
    with h5py.File(dst_file, "w") as dst:
        # store mapping to real data
        dst.attrs["source_file"] = rel_target
        dst.attrs["demo_key"] = demo_key
        dst.attrs["language_instruction"] = language_instruction
        dst.attrs["sim"] = True
        dst.attrs["compress"] = False
        # create /data and link /data/<demo_key> -> external group in source file
        dst.attrs["episode_length"] = num_samples
        dst['data'] = h5py.ExternalLink(rel_target, f"/data/{demo_key}")

def explode_libero_to_stubs(in_root: Path, out_root: Path):
    for src_path in in_root.rglob("*.hdf5"):
        task_dir = src_path.parent.relative_to(in_root)  # preserves task/scene folders
        with h5py.File(src_path, "r") as hf:
            if "data" not in hf: 
                continue
            language_instruction = ast.literal_eval(hf["/data"].attrs["problem_info"])["language_instruction"]
            for demo_key in hf["data"].keys():
                num_samples = hf[f"/data/{demo_key}"].attrs["num_samples"]
                if not DEMO_RE.match(demo_key):
                    continue
                base = src_path.stem  # file name without .hdf5
                dst_name = f"{base}__{demo_key}.hdf5"
                dst_path = out_root / task_dir / dst_name
                make_stub(src_path, demo_key, dst_path, out_root, language_instruction, num_samples)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_root", required=True, help="Path to original LIBERO root")
    parser.add_argument("--out_root", required=True, help="Where to place per-demo stubs")
    args = parser.parse_args()
    explode_libero_to_stubs(Path(args.in_root), Path(args.out_root))