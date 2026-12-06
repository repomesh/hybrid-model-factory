# Copyright 2025 the LlamaFactory team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

r"""Efficient fine-tuning of large language models.

Level:
  api > chat, eval, train > data, model > hparams > extras

Disable version checking: DISABLE_VERSION_CHECK=1
Enable VRAM recording: RECORD_VRAM=1
Force using torchrun: FORCE_TORCHRUN=1
Set logging verbosity: HMF_VERBOSITY=WARN
Use modelscope: USE_MODELSCOPE_HUB=1
Use openmind: USE_OPENMIND_HUB=1
Use kernels from the Hugging Face Hub: USE_HUB_KERNELS=YES
"""

import os

from .extras.env import VERSION


# Transformers 5.26 kernelizes every model that from_pretrained loads when the kernels package is installed, which
# swaps layers such as GELU and RMSNorm for kernels downloaded from the Hugging Face Hub. That changes outputs slightly
# and needs network access, so HMF keeps the PyTorch layers unless USE_HUB_KERNELS says otherwise
os.environ.setdefault("USE_HUB_KERNELS", "NO")


__version__ = VERSION
