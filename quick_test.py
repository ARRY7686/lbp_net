# quick_test.py  — run from lbp_net/
import torch
from models.bsm import BeliefStateMemory, belief_consistency_loss
from models.baa import BeliefAwareAttention

B, S, H, N_e = 2, 32, 3072, 3

# BSM test
bsm  = BeliefStateMemory(hidden_size=H, max_entities=N_e)
hs   = torch.randn(B, S, H)
pm   = torch.randint(0, 2, (B, N_e, S)).float()
bel  = bsm(hs, pm)
print("BSM output:", bel.shape)           # expect [2, 3, 3072]

loss = belief_consistency_loss(bel, pm)
print("BC loss:", loss.item())            # expect a small float

# BAA test
baa = BeliefAwareAttention(hidden_size=H, num_heads=32, num_kv_heads=32)
out = baa(hs, bel)
print("BAA output:", out.shape)           # expect [2, 32, 3072]

print("Phase 1 smoke test PASSED")