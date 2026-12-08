import os
import torch
from manopth.manolayer import ManoLayer
from manopth import demo

batch_size = 10
# Select number of principal components for pose space
ncomps = 6

model_path = os.environ.get("MANO_MODEL_DIR")
if not model_path:
    raise SystemExit("Set MANO_MODEL_DIR to your licensed MANO model directory outside the checkout.")
# Initialize MANO layer
mano_layer = ManoLayer(mano_root=model_path, use_pca=True, ncomps=ncomps)

# Generate random shape parameters
random_shape = torch.rand(batch_size, 10)
# Generate random pose parameters, including 3 values for global axis-angle rotation
random_pose = torch.rand(batch_size, ncomps + 3)

# Forward pass through MANO layer
hand_verts, hand_joints = mano_layer(random_pose, random_shape)
demo.display_hand({'verts': hand_verts, 'joints': hand_joints}, mano_faces=mano_layer.th_faces)