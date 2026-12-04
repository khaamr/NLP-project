# Execution record

The initial process saved the seed 42 adapter and was stopped during seed 43 on December 4, 2026 after the user reported severe workstation lag. The seed 42 adapter, training record and frozen registration were copied to the main checkout and verified by SHA-256 before the separate worktree was removed.

The resumed run uses a separate Python process for each training seed and each inference model. GPU memory is released when each process exits. The launcher caps the PyTorch CUDA allocator at 65% of device memory and checks the registered environment, snapshot, ordered samples and analysis code. Training and generation completed for all three seeds. The outputs were scored using the frozen analysis code. [Stage launcher](../../../scripts/continue_sft_replication.py) · [Registration](registration.json)
