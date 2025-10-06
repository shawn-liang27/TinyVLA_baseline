import h5py

"""
Group: data
  Dataset: actions (Shape: (197, 7), Dtype: float64)
  Dataset: dones (Shape: (197,), Dtype: uint8)
  Group: obs
    Dataset: agentview_rgb (Shape: (197, 128, 128, 3), Dtype: uint8)
    Dataset: ee_ori (Shape: (197, 3), Dtype: float64)
    Dataset: ee_pos (Shape: (197, 3), Dtype: float64)
    Dataset: ee_states (Shape: (197, 6), Dtype: float64)
    Dataset: eye_in_hand_rgb (Shape: (197, 128, 128, 3), Dtype: uint8)
    Dataset: gripper_states (Shape: (197, 2), Dtype: float64)
    Dataset: joint_states (Shape: (197, 7), Dtype: float64)
  Dataset: rewards (Shape: (197,), Dtype: uint8)
  Dataset: robot_states (Shape: (197, 9), Dtype: float64)
  Dataset: states (Shape: (197, 77), Dtype: float64)
<KeysViewHDF5 ['data']>
ItemsViewHDF5(<Attributes of HDF5 object at 140008916744560>)
  compress: False
  demo_key: demo_0
  episode_length: 197
  language_instruction: close the top drawer of the cabinet and put the black bowl on top of it
  sim: True
"""
def print_group_contents(group, indent=''):
    for key in group.keys():
        item = group[key]
        if isinstance(item, h5py.Group):
            print(f"{indent}Group: {key}")
            print_group_contents(item, indent + '  ')
        elif isinstance(item, h5py.Dataset):
            print(f"{indent}Dataset: {key} (Shape: {item.shape}, Dtype: {item.dtype})")
            # Optionally print attributes
            if item.attrs:
                for attr_key, attr_value in item.attrs.items():
                    print(f"{indent}  Attribute: {attr_key} = {attr_value}")

with h5py.File('/scratch/pioneer/users/sgl57/libero_dataset/libero_90_stubs/KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet_and_put_the_black_bowl_on_top_of_it_demo__demo_0.hdf5', 'r') as root:
    print_group_contents(root)
    
    print(root.keys())
    print(root["data"].attrs.items())

    for attr_name, attr_value in root.attrs.items():
        print(f"  {attr_name}: {attr_value}")
