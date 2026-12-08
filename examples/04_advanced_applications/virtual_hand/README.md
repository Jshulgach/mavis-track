# MANO experiments

These historical examples explore a MANO model with manual sliders
(`hand_gui.py`) or random poses (`test_hand.py`). They require optional
PyTorch, `manopth`, and, for the slider GUI, PyQt5.

Obtain MANO model assets under their applicable license and keep them outside
Git. Set `MANO_MODEL_DIR` to the directory expected by `ManoLayer`, containing
the licensed model files. For example, in PowerShell:

```powershell
$env:MANO_MODEL_DIR = 'C:\path\outside-checkout\mano\models'
python hand_gui.py
```

These scripts do not connect live tracking to the model. For the calibrated
MyoHand/MyoArm workflow, use [the streaming bridge](../../03_streaming/README.md).
