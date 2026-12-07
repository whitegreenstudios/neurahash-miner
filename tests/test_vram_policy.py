"""One VRAM rule for the all-in-one node planner (tools/vram_policy.py). Both card classes. CPU only.

PUBLIC 3.10.0 ADAPTATION of the private tests/test_vram_policy.py: the private file also checks the S1 attester's
--device cuda cap and the GPU agreement gate (glm_s1_attester.apply_device_cap, glm_s1_gpu_agreement.gpu_gate). The
public attester is light-only and the agreement tool is not shipped, so only the node / vram_policy half is ported;
its assertions are unchanged."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

import neura_node as NN  # noqa: E402
import vram_policy as VP  # noqa: E402


def test_one_rule_shared_by_the_node():
    assert NN.SMALL_CARD_CAP_GIB is VP.SMALL_CARD_CAP_GIB and NN.OWNER_VRAM_GIB is VP.OWNER_VRAM_GIB
    small = NN.Profile(ram_total_gib=32.0, ram_avail_gib=16.0, cores=8, cpu_vendor="amd",
                       gpu_name="NVIDIA GeForce RTX 4060", gpu_total_gib=8.0)
    big = NN.Profile(ram_total_gib=64.0, ram_avail_gib=40.0, cores=24, cpu_vendor="intel",
                     gpu_name="NVIDIA GeForce RTX 5090", gpu_total_gib=31.84)
    assert NN.gpu_budget(small) == (True, 6.5) and NN.gpu_budget(big) == (False, 23.24)
    assert NN.gpu_budget(NN.Profile(ram_total_gib=8.0, ram_avail_gib=4.0, cores=4, cpu_vendor="amd")) == (False, 0.0)
    assert VP.card_budget_gib(8.0) == 6.5 and VP.card_budget_gib(31.84) == round(31.84 - 8.0 - 0.6, 2)
    assert VP.is_small_card(8.0) and not VP.is_small_card(9.0) and not VP.is_small_card(0)
