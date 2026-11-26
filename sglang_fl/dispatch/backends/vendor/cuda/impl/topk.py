# Copyright 2026 FlagOS Contributors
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

# CUDA TopK operator implementation: delegate to SGLang's own forward_cuda.

from __future__ import annotations

from typing import Optional

import torch


def topk_cuda(
    obj,
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    *,
    num_token_non_padded: Optional[torch.Tensor] = None,
    expert_location_dispatch_info=None,
    dynamic_expert_bias: Optional[torch.Tensor] = None,
    router_logits_partials: Optional[torch.Tensor] = None,
):
    """
    TopK routing through SGLang's ``TopK.forward_cuda``.

    Since SGLang 0.5.23 ``forward_cuda`` resolves the layer_id / is_draft routing
    inputs (a draft layer drops the EPLB dispatch info), picks the output format
    from the MoE runner backend, applies waterfill and forwards
    ``dynamic_expert_bias``. Calling ``select_experts`` directly skipped all of
    that. Calling ``obj.forward_cuda`` here does not recurse into the dispatcher:
    the OOT bridge replaces how the forward method is *resolved*, not the
    ``forward_cuda`` method itself.

    Args:
        obj: The TopK instance
        hidden_states: Input tensor
        router_logits: Router logits for expert selection
        num_token_non_padded: Optional number of non-padded tokens
        expert_location_dispatch_info: Optional expert location dispatch info
        dynamic_expert_bias: Optional per-token expert bias (sigmoid routing)
        router_logits_partials: Optional ROCm split-K router partials

    Returns:
        TopKOutput in the format SGLang selects for the owning MoE runner
    """
    return obj.forward_cuda(
        hidden_states,
        router_logits,
        num_token_non_padded=num_token_non_padded,
        expert_location_dispatch_info=expert_location_dispatch_info,
        dynamic_expert_bias=dynamic_expert_bias,
        router_logits_partials=router_logits_partials,
    )
