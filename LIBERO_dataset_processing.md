# [LIBERO Dataset](https://libero-project.github.io/datasets)

- RGB images from workspace and wrist cameras
- Proprioception
- Language task specifications
- PDDL scene descriptions

Used to train TinyVLA and HexVLA.  

Completely simulated datasets, is usefull for setting up a baseline that is appropriate with our research direction since we'll be evaluating our results all in simulated environment.  
Training a model on a real dataset then evaluate with simulated leads to **Domain Shift**, with visual differences, physics discrepencies, and sensor differences.  

Evaluating model on sim data like LIBERO would result a better and more relevant baseline.

The LIBERO (Lifelong Robot Learning) benchmark is used to test and evaluate the ability of robots to transfer knowledge and learn new tasks over time.  

It focuses on evaluating the following capabilities: 
Knowledge transfer: A robot's ability to use knowledge from previously learned tasks to perform new tasks more efficiently. The benchmark includes multiple task suites with controlled variations to test different types of knowledge transfer, such as spatial or object-based knowledge.

Multitask and lifelong learning: A robot's proficiency in learning multiple tasks and accumulating knowledge throughout its operational lifespan. The benchmark provides a large and diverse set of tasks to evaluate this.

Declarative and procedural knowledge: Testing is done on both "what" a robot knows (e.g., facts about objects) and "how" it performs actions (e.g., motion patterns). 


- LIBERO-Spatial: Requires a robot to transfer knowledge about spatial relationships.
- LIBERO-Object: Requires a robot to transfer knowledge about objects.
- LIBERO-Goal: Requires a robot to transfer knowledge about high-level goals.
- LIBERO-100: Consists of 100 complex manipulation tasks that require the transfer of intertwined knowledge.

# Dataset structure and statistics

LIBERO .hdf5 structure per episode
* Dataset: actions (Shape: (127, 7), Dtype: float64) 
* Dataset: dones (Shape: (127,), Dtype: uint8)
    * Group: obs
        * Dataset: agentview_rgb (Shape: (127, 128, 128, 3), Dtype: uint8)
        * Dataset: ee_ori (Shape: (127, 3), Dtype: float64)
        * Dataset: ee_pos (Shape: (127, 3), Dtype: float64)
        * Dataset: ee_states (Shape: (127, 6), Dtype: float64)
        * Dataset: eye_in_hand_rgb (Shape: (127, 128, 128, 3), Dtype: uint8)
        * Dataset: gripper_states (Shape: (127, 2), Dtype: float64)
        * Dataset: joint_states (Shape: (127, 7), Dtype: float64)
    * Dataset: rewards (Shape: (127,), Dtype: uint8)
    * Dataset: robot_states (Shape: (127, 9), Dtype: float64)
    * Dataset: states (Shape: (127, 58), Dtype: float64)

LIBERO .hdf5 structure per task demonstration
* Group: data
    * Group: demo_0
        * Dataset: actions (Shape: (71, 7), Dtype: float64)
        * Dataset: dones (Shape: (71,), Dtype: uint8)
            * ...
    * Group: demo_1
        * ...
    * ...

Trains on LIBERO 90 and Evaluate on LIBERO 10  

### LIBERO 90
* 90 distinct tasks
* 50 demonstrations (episodes) per task
* Total of 4500 episodes on 90 distinct tasks

### LIBERO 10
* 10 distinct tasks
* 50 demonstrations (episodes) per task
* Total of 500 episodes on 10 distinct tasks for evaluation

qvel is not needed for training, action can be extracted from either attributes from the original .hdf5 or from the file name (original might be better)


export MUJOCO_GL=glfw  # For rendering with a window system.  
export MUJOCO_GL=osmesa # For headless software rendering.  
export MUJOCO_GL=egl    # For headless hardware-accelerated rendering (the option you want to avoid).  