"""Import-order shims so ImageBind runs on torch 2.5.1+cu121 / torchvision 0.20.

Import this module BEFORE `imagebind`. Two upstream incompatibilities, both benign:

1. `pytorchvideo` (needed by ImageBind's data transforms) imports
   `torchvision.transforms.functional_tensor`, which torchvision removed in 0.17. The functions
   ImageBind actually reaches live in `torchvision.transforms.functional`, so we alias the old
   module name to the new one rather than pinning torchvision back — pinning back would drop us off
   cu121, and cu121 is forced by this machine's 12.2 driver.

2. `pkg_resources` was removed in setuptools 81; the venv pins `setuptools<81` instead, so nothing
   is needed here for that. Recorded so the next person does not re-derive it.
"""

import sys


def install() -> None:
    import torchvision.transforms.functional as _F

    if "torchvision.transforms.functional_tensor" not in sys.modules:
        sys.modules["torchvision.transforms.functional_tensor"] = _F


install()
